#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mrc_tile_stitcher.py

An interactive Napari GUI application and plugin to load, inspect, manually align,
auto-refine, and fuse/stitch multi-tile MRC and TIFF datasets with or without XML stage metadata.

Features:
- Precise Multi-Tile & Single-Tile Selection & Dragging:
  - Click any tile on the canvas to select ONLY that tile and drag it independently with your cursor.
  - Shift-click multiple tiles on the canvas (or Ctrl/Shift select in the tile list) to group them, then drag the selected subset together!
  - Unselected tiles stay completely fixed in place.
- Synchronized Napari Layers & Bounding Boxes: Real-time visual feedback of tile boundaries.
- Group Nudge D-Pad Controls: Shift selected tile group together by customizable pixel steps.
- Uniform Grid Shift Alignment:
  - Input custom grid dimensions (cols x rows, e.g. 2x2, 2x3, 5x5, 5x3).
  - Record and save horizontal step shift (same row, next col, e.g. Tile 1 -> 2) and vertical step shift (same col, next row, e.g. Tile 1 -> 6 for 5x5).
  - Apply shifts uniformly across the entire grid anchored to Tile 1 or any chosen tile.
  - Supports multiple scan patterns: Row-by-Row (Raster), Column-by-Column, and Snake / Meander.
- Tile Pair Shift Transfer:
  - Select two tiles and record the relative coordinate shift (dy, dx) between them.
  - Apply that exact shift to position another tile pair (e.g. destination target placed relative to reference tile).
  - Flexible tools to invert shift direction (±Δ) or nudge selected tiles by the recorded shift vector.
- Phase Cross-Correlation Auto-Refinement: Automatically aligns tile overlap boundaries.
- Fusion & Stitching: Max, Average, or Linear Feathering composite generation.
- Aligned Coordinates Import & Export:
  - Upload/Load aligned tile coordinates (.json) to automatically restore and position tiles.
  - Save aligned tile coordinates (.json) and fused composite images (.mrc/.tif).
- Multi-format Support: Loads MRC, TIFF, and other image tiles with or without FEI/ThermoFisher XML metadata.
- Smart Subdirectory Navigation: Detects and presents tile folders if a parent directory is selected.

Usage:
    python mrc_tile_stitcher.py [/path/to/tile_directory] [--coords /path/to/aligned_tile_offsets.json]
    python mrc_tile_stitcher.py [/path/to/aligned_tile_offsets.json]
"""

import os
import sys
import glob
import re
import json
import argparse
import xml.etree.ElementTree as ET
import numpy as np
import contextlib

# If NVIDIA driver / library version mismatch is present, fall back to Mesa software OpenGL
try:
    import subprocess
    _nv = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=1)
    if "Driver/library version mismatch" in _nv.stderr or "Driver/library version mismatch" in _nv.stdout:
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
        os.environ.setdefault("__GLX_VENDOR_LIBRARY_NAME", "mesa")
        os.environ.setdefault("MESA_LOADER_DRIVER_OVERRIDE", "llvmpipe")
        os.environ.setdefault("QT_XCB_GL_INTEGRATION", "xcb_glx")
except Exception:
    pass

# Ensure required libraries are available
try:
    import mrcfile
    import tifffile as tif
    import napari
except ImportError as exc:
    raise ImportError(
        "Missing required dependencies (napari, mrcfile, tifffile). "
        "Activate your napari conda environment or install them via pip/conda."
    ) from exc

# Apply VisPy picking & FBO safety patches to prevent IndexError on mouse press
try:
    from vispy.gloo.glir import GlirFrameBuffer
    from vispy.scene.canvas import SceneCanvas
    import vispy.gloo.gl as _gl

    _orig_deactivate = GlirFrameBuffer.deactivate

    def _safe_deactivate(self):
        stack = self._parser.env.setdefault('fb_stack', [self._parser.env.get('fbo', 0)])
        while self._handle in stack:
            stack.remove(self._handle)
        target_fbo = stack[-1] if stack else 0
        _gl.glBindFramebuffer(_gl.GL_FRAMEBUFFER, target_fbo)

    GlirFrameBuffer.deactivate = _safe_deactivate

    _orig_visual_at = SceneCanvas.visual_at

    def _safe_visual_at(self, pos):
        try:
            return _orig_visual_at(self, pos)
        except Exception:
            return None

    SceneCanvas.visual_at = _safe_visual_at
except Exception:
    pass

from scipy.ndimage import distance_transform_edt
from skimage.registration import phase_cross_correlation

from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QSpinBox, QDoubleSpinBox, QComboBox, QGroupBox, QFileDialog,
    QCheckBox, QMessageBox, QListWidget, QListWidgetItem, QTabWidget,
    QAbstractItemView, QInputDialog, QScrollArea
)
from qtpy.QtCore import Qt


class TileMetadata:
    """Class to parse and store tile image data and stage coordinate metadata."""
    def __init__(self, xml_path=None, image_path=None):
        self.xml_path = xml_path
        self.image_path = image_path

        if self.xml_path and not self.image_path:
            self.image_path = self._find_matching_image(self.xml_path)
        if self.image_path and not self.xml_path:
            self.xml_path = self._find_matching_xml(self.image_path)

        # For backward compatibility
        self.mrc_path = self.image_path

        self.filename = os.path.basename(self.image_path or self.xml_path or "tile")
        self.tile_name = os.path.splitext(self.filename)[0]
        if self.tile_name.lower().endswith(('.mrc', '.tif', '.tiff', '.jpg', '.png')):
            self.tile_name = os.path.splitext(self.tile_name)[0]

        # Extract numeric tile ID if available
        base_clean = os.path.splitext(self.filename)[0]
        parts = base_clean.split('_')
        if len(parts) >= 4 and parts[2].isdigit():
            self.tile_id = int(parts[2])
        elif len(parts) >= 3 and parts[-1].isdigit():
            self.tile_id = int(parts[-1])
        else:
            try:
                self.tile_id = int(parts[-1])
            except ValueError:
                match = re.search(r'\d+', base_clean)
                self.tile_id = int(match.group(0)) if match else 0

        self.stage_x = 0.0
        self.stage_y = 0.0
        self.stage_z = 0.0
        self.pixel_size_x = 1.0  # in meters
        self.pixel_size_y = 1.0
        self.image_data = None
        self.height = 0
        self.width = 0
        self.has_stage_metadata = False

        # Offsets in pixels (y, x)
        self.offset_y = 0.0
        self.offset_x = 0.0

        if self.xml_path and os.path.exists(self.xml_path):
            self.parse_xml()

    @staticmethod
    def _find_matching_image(xml_path):
        """Finds companion image file for a given XML file."""
        base_without_ext = os.path.splitext(xml_path)[0]
        ext_candidates = [
            '.mrc', '.MRC', '.tiff', '.TIFF', '.tif', '.TIF',
            '.mrcs', '.MRCS', '.st', '.ST', '.rec', '.REC',
            '.jpg', '.jpeg', '.JPG', '.JPEG', '.png', '.PNG'
        ]
        for ext in ext_candidates:
            cand = base_without_ext + ext
            if os.path.exists(cand):
                return cand
        if os.path.exists(base_without_ext):
            return base_without_ext
        return None

    @staticmethod
    def _find_matching_xml(image_path):
        """Finds companion XML file for a given image file."""
        base_without_ext = os.path.splitext(image_path)[0]
        candidates = [
            base_without_ext + '.xml', base_without_ext + '.XML',
            image_path + '.xml', image_path + '.XML'
        ]
        for cand in candidates:
            if os.path.exists(cand):
                return cand
        return None

    def parse_xml(self):
        """Parses stage coordinates and pixel size from FEI/ThermoFisher XML metadata."""
        try:
            tree = ET.parse(self.xml_path)
            root = tree.getroot()

            # Stage coordinates
            sx_node = root.find('.//{*}stage/{*}Position/{*}X')
            sy_node = root.find('.//{*}stage/{*}Position/{*}Y')
            sz_node = root.find('.//{*}stage/{*}Position/{*}Z')

            if sx_node is not None and sx_node.text:
                self.stage_x = float(sx_node.text)
            if sy_node is not None and sy_node.text:
                self.stage_y = float(sy_node.text)
            if sz_node is not None and sz_node.text:
                self.stage_z = float(sz_node.text)

            # Pixel sizes
            px_node = root.find('.//{*}pixelSize/{*}x/{*}numericValue')
            py_node = root.find('.//{*}pixelSize/{*}y/{*}numericValue')

            if px_node is not None and px_node.text:
                self.pixel_size_x = float(px_node.text)
            if py_node is not None and py_node.text:
                self.pixel_size_y = float(py_node.text)

            if sx_node is not None and sy_node is not None and self.pixel_size_x > 0:
                self.has_stage_metadata = True
        except Exception as e:
            print(f"Error parsing XML metadata for {self.xml_path}: {e}")
            self.has_stage_metadata = False

    def load_image(self):
        """Lazy loads image array from MRC, TIFF, or other file formats."""
        if self.image_data is None and self.image_path and os.path.exists(self.image_path):
            ext = os.path.splitext(self.image_path)[1].lower()
            try:
                if ext in ['.mrc', '.mrcs', '.st', '.rec']:
                    with mrcfile.open(self.image_path, permissive=True) as mrc:
                        self.image_data = np.asarray(mrc.data, dtype=np.float32)
                elif ext in ['.tif', '.tiff']:
                    self.image_data = tif.imread(self.image_path).astype(np.float32)
                else:
                    try:
                        import imageio.v3 as iio
                        self.image_data = iio.imread(self.image_path).astype(np.float32)
                    except Exception:
                        self.image_data = tif.imread(self.image_path).astype(np.float32)

                # Standardize 2D image dimensions
                if self.image_data.ndim == 3 and self.image_data.shape[0] == 1:
                    self.image_data = self.image_data[0]
                elif self.image_data.ndim == 3 and self.image_data.shape[-1] in [3, 4]:
                    self.image_data = np.mean(self.image_data[..., :3], axis=-1)

                if np.isnan(self.image_data).any() or np.isinf(self.image_data).any():
                    self.image_data = np.nan_to_num(self.image_data, nan=0.0, posinf=0.0, neginf=0.0)

                self.height, self.width = self.image_data.shape[-2:]
            except Exception as e:
                print(f"Error reading image {self.image_path}: {e}")
                self.image_data = None

        return self.image_data

    def contains_point(self, py, px):
        """Checks if a point (py, px) lies within this tile's current bounds."""
        return (self.offset_y <= py <= self.offset_y + self.height and
                self.offset_x <= px <= self.offset_x + self.width)


class TileStitcherWidget(QWidget):
    """Napari Dock Widget for interactive tile alignment, editing, and stitching."""

    def __init__(self, napari_viewer, data_dir=None, coords_file=None):
        super().__init__()
        self.viewer = napari_viewer
        self.data_dir = data_dir
        self.coords_file = coords_file
        self.tiles = []  # List of TileMetadata objects
        self.selected_tile_names = set()  # Explicit set of selected tile names
        self.selected_tile_order = []  # Preserved selection order of tile names
        self.recorded_shift = None  # (dy, dx) tuple of recorded relative shift
        self.recorded_source_pair = None  # (ref_name, target_name) tuple
        self.is_updating = False

        self.init_ui()
        self.setup_canvas_mouse_callbacks()

        if self.data_dir and os.path.exists(self.data_dir):
            self.load_directory(self.data_dir)

        if self.coords_file and os.path.exists(self.coords_file):
            self.load_aligned_coordinates(self.coords_file)

    def init_ui(self):
        """Constructs the Qt widget UI layout."""
        layout = QVBoxLayout()
        self.setLayout(layout)

        tabs = QTabWidget()
        layout.addWidget(tabs)

        # --- Tab 1: Dataset & Tiles ---
        tab_load = QWidget()
        layout_load = QVBoxLayout(tab_load)

        h_dir_btns = QHBoxLayout()
        btn_browse = QPushButton("📁 Open Tile Directory...")
        btn_browse.clicked.connect(self.on_browse_directory)
        h_dir_btns.addWidget(btn_browse)

        btn_load_coords = QPushButton("📂 Load Coordinates (.json)...")
        btn_load_coords.setToolTip("Upload / load a saved aligned tile coordinates JSON file")
        btn_load_coords.clicked.connect(lambda: self.load_aligned_coordinates())
        h_dir_btns.addWidget(btn_load_coords)
        layout_load.addLayout(h_dir_btns)

        self.lbl_info = QLabel("No directory loaded.")
        self.lbl_info.setWordWrap(True)
        layout_load.addWidget(self.lbl_info)

        # Orientation controls
        grp_orient = QGroupBox("Coordinate Orientation")
        layout_orient = QVBoxLayout(grp_orient)

        self.chk_invert_y = QCheckBox("Invert Y-Axis (Default: Checked)")
        self.chk_invert_y.setChecked(True)
        self.chk_invert_y.stateChanged.connect(self.recalculate_initial_offsets)
        layout_orient.addWidget(self.chk_invert_y)

        self.chk_invert_x = QCheckBox("Invert X-Axis")
        self.chk_invert_x.setChecked(False)
        self.chk_invert_x.stateChanged.connect(self.recalculate_initial_offsets)
        layout_orient.addWidget(self.chk_invert_x)

        layout_load.addWidget(grp_orient)

        # Multi-Selection Tile List
        lbl_list = QLabel("Loaded Tiles (Hold Ctrl/Shift for Multi-Select):")
        layout_load.addWidget(lbl_list)

        self.list_tiles = QListWidget()
        self.list_tiles.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_tiles.itemSelectionChanged.connect(self.on_tile_list_selection)
        layout_load.addWidget(self.list_tiles)

        tabs.addTab(tab_load, "Dataset")

        # --- Tab 2: Alignment & Nudge Controls ---
        scroll_align = QScrollArea()
        scroll_align.setWidgetResizable(True)
        tab_align = QWidget()
        layout_align = QVBoxLayout(tab_align)

        # Selection Status Summary
        self.lbl_selected = QLabel("Selected: 0 tiles")
        self.lbl_selected.setStyleSheet("font-weight: bold; color: #4caf50;")
        layout_align.addWidget(self.lbl_selected)

        # Selected Tile Coordinates
        grp_coords = QGroupBox("Active Tile Offset (Pixels)")
        layout_coords = QVBoxLayout(grp_coords)

        h_y = QHBoxLayout()
        h_y.addWidget(QLabel("Y Offset:"))
        self.spin_y = QDoubleSpinBox()
        self.spin_y.setRange(-50000.0, 50000.0)
        self.spin_y.setSingleStep(1.0)
        self.spin_y.valueChanged.connect(self.on_spin_offset_changed)
        h_y.addWidget(self.spin_y)
        layout_coords.addLayout(h_y)

        h_x = QHBoxLayout()
        h_x.addWidget(QLabel("X Offset:"))
        self.spin_x = QDoubleSpinBox()
        self.spin_x.setRange(-50000.0, 50000.0)
        self.spin_x.setSingleStep(1.0)
        self.spin_x.valueChanged.connect(self.on_spin_offset_changed)
        h_x.addWidget(self.spin_x)
        layout_coords.addLayout(h_x)

        layout_align.addWidget(grp_coords)

        # Manual Group Nudge D-Pad Controls
        grp_nudge = QGroupBox("Nudge Controls (Selected Tiles Only)")
        layout_nudge = QVBoxLayout(grp_nudge)

        h_step = QHBoxLayout()
        h_step.addWidget(QLabel("Step (px):"))
        self.combo_step = QComboBox()
        self.combo_step.addItems(["1", "5", "10", "25", "50", "100"])
        self.combo_step.setCurrentText("10")
        h_step.addWidget(self.combo_step)
        layout_nudge.addLayout(h_step)

        grid_dpad = QVBoxLayout()

        btn_up = QPushButton("▲ Up")
        btn_up.clicked.connect(lambda: self.nudge_selected_tiles(dy=-self.get_step_size(), dx=0))

        h_mid = QHBoxLayout()
        btn_left = QPushButton("◄ Left")
        btn_left.clicked.connect(lambda: self.nudge_selected_tiles(dy=0, dx=-self.get_step_size()))
        btn_right = QPushButton("Right ►")
        btn_right.clicked.connect(lambda: self.nudge_selected_tiles(dy=0, dx=self.get_step_size()))
        h_mid.addWidget(btn_left)
        h_mid.addWidget(btn_right)

        btn_down = QPushButton("▼ Down")
        btn_down.clicked.connect(lambda: self.nudge_selected_tiles(dy=self.get_step_size(), dx=0))

        grid_dpad.addWidget(btn_up, alignment=Qt.AlignCenter)
        grid_dpad.addLayout(h_mid)
        grid_dpad.addWidget(btn_down, alignment=Qt.AlignCenter)

        layout_nudge.addLayout(grid_dpad)
        layout_align.addWidget(grp_nudge)

        # --- Uniform Grid Shift Alignment Controls ---
        grp_grid = QGroupBox("Uniform Grid Shift Alignment")
        layout_grid = QVBoxLayout(grp_grid)

        # 1. Grid Dimensions (Cols x Rows) and Scan Order
        h_dim = QHBoxLayout()
        h_dim.addWidget(QLabel("Cols (X):"))
        self.spin_grid_cols = QSpinBox()
        self.spin_grid_cols.setRange(1, 100)
        self.spin_grid_cols.setValue(5)
        self.spin_grid_cols.valueChanged.connect(self.on_grid_dims_changed)
        h_dim.addWidget(self.spin_grid_cols)

        h_dim.addWidget(QLabel("Rows (Y):"))
        self.spin_grid_rows = QSpinBox()
        self.spin_grid_rows.setRange(1, 100)
        self.spin_grid_rows.setValue(5)
        self.spin_grid_rows.valueChanged.connect(self.on_grid_dims_changed)
        h_dim.addWidget(self.spin_grid_rows)
        layout_grid.addLayout(h_dim)

        h_order = QHBoxLayout()
        h_order.addWidget(QLabel("Scan Order:"))
        self.combo_scan_order = QComboBox()
        self.combo_scan_order.addItems([
            "Row-by-Row (Raster)",
            "Column-by-Column (Raster)",
            "Snake / Meander by Row",
            "Snake / Meander by Column"
        ])
        self.combo_scan_order.currentIndexChanged.connect(self.on_grid_dims_changed)
        h_order.addWidget(self.combo_scan_order)
        layout_grid.addLayout(h_order)

        self.lbl_grid_info = QLabel("Grid: 5 cols x 5 rows = 25 tiles")
        self.lbl_grid_info.setStyleSheet("color: #555; font-size: 11px;")
        layout_grid.addWidget(self.lbl_grid_info)

        # 2. Horizontal / Column Shift (Same row, next col)
        grp_col_shift = QGroupBox("Column Step (Same Row, Next Col)")
        layout_col_shift = QVBoxLayout(grp_col_shift)

        h_col_spins = QHBoxLayout()
        h_col_spins.addWidget(QLabel("ΔX (px):"))
        self.spin_col_dx = QDoubleSpinBox()
        self.spin_col_dx.setRange(-100000.0, 100000.0)
        self.spin_col_dx.setSingleStep(1.0)
        self.spin_col_dx.setDecimals(2)
        h_col_spins.addWidget(self.spin_col_dx)

        h_col_spins.addWidget(QLabel("ΔY (px):"))
        self.spin_col_dy = QDoubleSpinBox()
        self.spin_col_dy.setRange(-100000.0, 100000.0)
        self.spin_col_dy.setSingleStep(1.0)
        self.spin_col_dy.setDecimals(2)
        h_col_spins.addWidget(self.spin_col_dy)
        layout_col_shift.addLayout(h_col_spins)

        self.btn_record_col_shift = QPushButton("📏 Record Col Shift (Tile 1 → Tile 2)")
        self.btn_record_col_shift.setToolTip("Record relative shift (dx, dy) from Tile 1 to Tile 2 (or from currently selected 2 tiles)")
        self.btn_record_col_shift.clicked.connect(self.record_col_shift)
        layout_col_shift.addWidget(self.btn_record_col_shift)

        layout_grid.addWidget(grp_col_shift)

        # 3. Vertical / Row Shift (Same col, next row)
        grp_row_shift = QGroupBox("Row Step (Same Col, Next Row)")
        layout_row_shift = QVBoxLayout(grp_row_shift)

        h_row_spins = QHBoxLayout()
        h_row_spins.addWidget(QLabel("ΔX (px):"))
        self.spin_row_dx = QDoubleSpinBox()
        self.spin_row_dx.setRange(-100000.0, 100000.0)
        self.spin_row_dx.setSingleStep(1.0)
        self.spin_row_dx.setDecimals(2)
        h_row_spins.addWidget(self.spin_row_dx)

        h_row_spins.addWidget(QLabel("ΔY (px):"))
        self.spin_row_dy = QDoubleSpinBox()
        self.spin_row_dy.setRange(-100000.0, 100000.0)
        self.spin_row_dy.setSingleStep(1.0)
        self.spin_row_dy.setDecimals(2)
        h_row_spins.addWidget(self.spin_row_dy)
        layout_row_shift.addLayout(h_row_spins)

        self.btn_record_row_shift = QPushButton("📏 Record Row Shift (Tile 1 → Tile 6)")
        self.btn_record_row_shift.setToolTip("Record relative shift (dx, dy) from Tile 1 to next row tile (or from currently selected 2 tiles)")
        self.btn_record_row_shift.clicked.connect(self.record_row_shift)
        layout_row_shift.addWidget(self.btn_record_row_shift)

        layout_grid.addWidget(grp_row_shift)

        # Quick auto-record button
        btn_record_both = QPushButton("📏 Auto-Record Both Shifts from Grid Tiles")
        btn_record_both.setToolTip("Record both Column and Row step shifts automatically from Tile 1, Tile 2, and Next Row tile")
        btn_record_both.clicked.connect(self.record_both_grid_shifts)
        layout_grid.addWidget(btn_record_both)

        # 4. Anchor & Apply
        h_anchor = QHBoxLayout()
        h_anchor.addWidget(QLabel("Anchor Tile:"))
        self.combo_grid_anchor = QComboBox()
        h_anchor.addWidget(self.combo_grid_anchor)
        layout_grid.addLayout(h_anchor)

        btn_apply_grid = QPushButton("📐 Apply Uniform Grid Shifts to All Tiles")
        btn_apply_grid.setStyleSheet("font-weight: bold; background-color: #2e7d32; color: white; padding: 7px;")
        btn_apply_grid.setToolTip("Position all tiles uniformly using the column and row shifts relative to the anchor tile")
        btn_apply_grid.clicked.connect(self.apply_uniform_grid_shift)
        layout_grid.addWidget(btn_apply_grid)

        layout_align.addWidget(grp_grid)

        # --- Pairwise Shift Transfer Controls ---
        grp_pair_shift = QGroupBox("Tile Pair Shift Transfer")
        layout_pair = QVBoxLayout(grp_pair_shift)

        lbl_record_hdr = QLabel("<b>1. Record Shift from Source Pair:</b>")
        layout_pair.addWidget(lbl_record_hdr)

        h_src = QHBoxLayout()
        h_src.addWidget(QLabel("Ref:"))
        self.combo_source_ref = QComboBox()
        h_src.addWidget(self.combo_source_ref)
        h_src.addWidget(QLabel("Target:"))
        self.combo_source_target = QComboBox()
        h_src.addWidget(self.combo_source_target)
        layout_pair.addLayout(h_src)

        btn_record_shift = QPushButton("📏 Record Shift (Target - Ref)")
        btn_record_shift.setStyleSheet("font-weight: bold; background-color: #1976d2; color: white; padding: 5px;")
        btn_record_shift.setToolTip("Record relative shift vector (dy, dx) between the two selected tiles or chosen source tiles")
        btn_record_shift.clicked.connect(self.record_shift_from_selection)
        layout_pair.addWidget(btn_record_shift)

        self.lbl_recorded_shift = QLabel("No shift recorded.")
        self.lbl_recorded_shift.setWordWrap(True)
        self.lbl_recorded_shift.setStyleSheet(
            "padding: 5px; background-color: #f5f5f5; border: 1px solid #ddd; border-radius: 4px;"
        )
        layout_pair.addWidget(self.lbl_recorded_shift)

        h_shift_tools = QHBoxLayout()
        btn_invert_shift = QPushButton("± Invert (±Δ)")
        btn_invert_shift.setToolTip("Invert recorded shift direction (dy = -dy, dx = -dx)")
        btn_invert_shift.clicked.connect(self.invert_recorded_shift)
        h_shift_tools.addWidget(btn_invert_shift)

        btn_nudge_shift = QPushButton("➕ Nudge Selected (+Δ)")
        btn_nudge_shift.setToolTip("Nudge currently selected tile(s) by (+ΔY, +ΔX)")
        btn_nudge_shift.clicked.connect(self.nudge_by_recorded_shift)
        h_shift_tools.addWidget(btn_nudge_shift)
        layout_pair.addLayout(h_shift_tools)

        lbl_apply_hdr = QLabel("<b>2. Apply Shift to Destination Pair:</b>")
        layout_pair.addWidget(lbl_apply_hdr)

        h_dest = QHBoxLayout()
        h_dest.addWidget(QLabel("Ref:"))
        self.combo_dest_ref = QComboBox()
        h_dest.addWidget(self.combo_dest_ref)
        h_dest.addWidget(QLabel("Move:"))
        self.combo_dest_target = QComboBox()
        h_dest.addWidget(self.combo_dest_target)
        layout_pair.addLayout(h_dest)

        h_dest_btns = QHBoxLayout()
        btn_swap_dest = QPushButton("⇄ Swap Ref/Move")
        btn_swap_dest.setToolTip("Swap destination reference and move tiles")
        btn_swap_dest.clicked.connect(self.swap_dest_pair)
        h_dest_btns.addWidget(btn_swap_dest)

        btn_apply_shift = QPushButton("📐 Apply Shift (Move = Ref + Δ)")
        btn_apply_shift.setStyleSheet("font-weight: bold; background-color: #388e3c; color: white; padding: 5px;")
        btn_apply_shift.setToolTip("Position destination target tile at (Dest Ref Offset + Recorded Shift)")
        btn_apply_shift.clicked.connect(self.apply_shift_to_pair)
        h_dest_btns.addWidget(btn_apply_shift)
        layout_pair.addLayout(h_dest_btns)

        layout_align.addWidget(grp_pair_shift)

        # Auto-Alignment (Phase Cross-Correlation)
        grp_auto = QGroupBox("Auto-Alignment")
        layout_auto = QVBoxLayout(grp_auto)

        btn_auto_tile = QPushButton("⚡ Auto-Refine Active Tile")
        btn_auto_tile.clicked.connect(self.auto_align_active_tile)
        layout_auto.addWidget(btn_auto_tile)

        btn_auto_all = QPushButton("⚡ Auto-Refine All Overlapping Tiles")
        btn_auto_all.clicked.connect(self.auto_align_all_tiles)
        layout_auto.addWidget(btn_auto_all)

        layout_align.addWidget(grp_auto)

        scroll_align.setWidget(tab_align)
        tabs.addTab(scroll_align, "Alignment")

        # --- Tab 3: Fusion & Export ---
        tab_fuse = QWidget()
        layout_fuse = QVBoxLayout(tab_fuse)

        grp_fuse_opt = QGroupBox("Stitching Parameters")
        layout_fuse_opt = QVBoxLayout(grp_fuse_opt)

        h_mode = QHBoxLayout()
        h_mode.addWidget(QLabel("Blending Mode:"))
        self.combo_blend = QComboBox()
        self.combo_blend.addItems(["Maximum Intensity", "Average / Mean", "Linear Feathering"])
        h_mode.addWidget(self.combo_blend)
        layout_fuse_opt.addLayout(h_mode)

        self.chk_norm_contrast = QCheckBox("Normalize Tile Contrast")
        self.chk_norm_contrast.setChecked(True)
        layout_fuse_opt.addWidget(self.chk_norm_contrast)

        layout_fuse.addWidget(grp_fuse_opt)

        btn_fuse = QPushButton("🧩 Fuse & Generate Stitched Image")
        btn_fuse.setStyleSheet("font-weight: bold; background-color: #2e7d32; color: white; padding: 8px;")
        btn_fuse.clicked.connect(self.fuse_tiles)
        layout_fuse.addWidget(btn_fuse)

        grp_export = QGroupBox("Export & Coordinates")
        layout_exp = QVBoxLayout(grp_export)

        btn_save_mrc = QPushButton("💾 Save Fused Image (.mrc / .tif)...")
        btn_save_mrc.clicked.connect(self.save_fused_image)
        layout_exp.addWidget(btn_save_mrc)

        h_coord_btns = QHBoxLayout()
        btn_save_coords = QPushButton("📝 Save Aligned Coordinates (.json)...")
        btn_save_coords.clicked.connect(self.save_aligned_coordinates)
        h_coord_btns.addWidget(btn_save_coords)

        btn_load_coords_exp = QPushButton("📂 Load Aligned Coordinates (.json)...")
        btn_load_coords_exp.setToolTip("Upload / load a saved aligned tile coordinates JSON file")
        btn_load_coords_exp.clicked.connect(lambda: self.load_aligned_coordinates())
        h_coord_btns.addWidget(btn_load_coords_exp)
        layout_exp.addLayout(h_coord_btns)

        layout_fuse.addWidget(grp_export)
        tabs.addTab(tab_fuse, "Fuse & Export")

        # Sync with Napari layer selection
        self.viewer.layers.selection.events.changed.connect(self.on_napari_layer_selection_changed)

    def setup_canvas_mouse_callbacks(self):
        """Attaches interactive mouse click and drag callbacks to the Napari canvas for selective tile dragging."""

        @self.viewer.mouse_drag_callbacks.append
        def on_canvas_drag(viewer, event):
            # Only handle left click
            if event.button != 1:
                return

            pos_start = np.array(event.position, dtype=np.float64)
            py_start, px_start = pos_start[-2], pos_start[-1]

            # Find all tiles under the clicked cursor (topmost first)
            hit_tiles = [t for t in reversed(self.tiles) if t.contains_point(py_start, px_start)]

            is_shift = 'Shift' in event.modifiers
            current_selected = self.get_selected_tiles()

            if hit_tiles:
                clicked_tile = hit_tiles[0]  # Topmost tile under cursor

                if is_shift:
                    # Shift-click: toggle clicked tile in selection group
                    if clicked_tile in current_selected:
                        current_selected.remove(clicked_tile)
                    else:
                        current_selected.append(clicked_tile)
                    self.set_selected_tiles(current_selected)
                else:
                    # Regular click: if clicked tile is not in selection, select ONLY that tile
                    if clicked_tile not in current_selected:
                        self.set_selected_tiles([clicked_tile])
            else:
                # Clicked background without shift -> clear selection
                if not is_shift:
                    self.set_selected_tiles([])
                    return

            selected_tiles = self.get_selected_tiles()
            if not selected_tiles:
                return

            # Record initial offsets ONLY for the selected tiles at drag start
            initial_offsets = {t.tile_name: (t.offset_y, t.offset_x) for t in selected_tiles}

            yield  # Wait for mouse drag movement

            while event.type == 'mouse_move':
                pos_curr = np.array(event.position, dtype=np.float64)
                py_curr, px_curr = pos_curr[-2], pos_curr[-1]

                delta_y = py_curr - py_start
                delta_x = px_curr - px_start

                # Shift ONLY the selected tiles together by delta (unselected tiles remain fixed!)
                self.is_updating = True
                for t in selected_tiles:
                    init_y, init_x = initial_offsets[t.tile_name]
                    new_y = init_y + delta_y
                    new_x = init_x + delta_x

                    t.offset_y = new_y
                    t.offset_x = new_x

                    if t.tile_name in self.viewer.layers:
                        self.viewer.layers[t.tile_name].translate = (new_y, new_x)

                active = selected_tiles[0]
                self.spin_y.setValue(active.offset_y)
                self.spin_x.setValue(active.offset_x)

                self.update_bounding_boxes_layer()
                self.is_updating = False

                yield

    def get_step_size(self):
        """Returns step size in pixels."""
        return float(self.combo_step.currentText())

    def on_browse_directory(self):
        """Directory selection dialog with sensible starting path."""
        initial_dir = self.data_dir if (self.data_dir and os.path.exists(self.data_dir)) else ""
        folder = QFileDialog.getExistingDirectory(self, "Select Tile / SearchMap Directory", initial_dir)
        if folder:
            self.load_directory(folder)

    def _find_tile_subdirectories(self, folder_path):
        """Finds subdirectories within 2 levels that contain tile files."""
        candidates = []
        for root, dirs, files in os.walk(folder_path):
            depth = os.path.relpath(root, folder_path).count(os.sep)
            if depth > 2:
                dirs.clear()
                continue
            has_xml = any(f.lower().endswith('.xml') and (f.startswith('Tile_') or f.startswith('tile_')) for f in files)
            has_img = any(
                f.lower().endswith(('.mrc', '.tif', '.tiff')) and (f.startswith('Tile_') or f.startswith('tile_'))
                for f in files
            )
            if has_xml or has_img:
                candidates.append(root)
        return sorted(candidates)

    def _scan_directory_for_tiles(self, folder_path):
        """Scans a single directory for XML and image tile files, pairing them properly."""
        # 1. Look for XML metadata files
        xml_files = glob.glob(os.path.join(folder_path, "Tile_*.xml")) + glob.glob(os.path.join(folder_path, "tile_*.xml"))
        if not xml_files:
            xml_files = [
                f for f in glob.glob(os.path.join(folder_path, "*.xml"))
                if not any(os.path.basename(f).startswith(p) for p in ["SearchMap", "Overview", "Atlas", "TileSetAcquisition"])
            ]

        # 2. Look for image files
        img_candidates = []
        for ext in [".mrc", ".MRC", ".tiff", ".TIFF", ".tif", ".TIF", ".mrcs", ".MRCS", ".st", ".ST"]:
            img_candidates.extend(glob.glob(os.path.join(folder_path, f"Tile_*{ext}")))
            img_candidates.extend(glob.glob(os.path.join(folder_path, f"tile_*{ext}")))

        # If no Tile_* image files, but folder is specifically named 'tiles' or 'atlas', or has XML files, check broader images
        if not img_candidates and (xml_files or os.path.basename(folder_path).lower() in ["tiles", "atlas"]):
            for ext in ["*.mrc", "*.MRC", "*.tiff", "*.TIFF", "*.tif", "*.TIF", "*.mrcs", "*.MRCS", "*.st", "*.ST"]:
                img_candidates.extend(glob.glob(os.path.join(folder_path, ext)))
            img_candidates = [
                f for f in img_candidates
                if not any(os.path.basename(f).startswith(p) for p in ["SearchMap", "Overview", "Atlas"])
            ]

        # Fallback to JPG/PNG if no MRC or TIFF tiles
        if not img_candidates and xml_files:
            for ext in [".jpg", ".jpeg", ".JPG", ".JPEG", ".png", ".PNG"]:
                img_candidates.extend(glob.glob(os.path.join(folder_path, f"Tile_*{ext}")))
                img_candidates.extend(glob.glob(os.path.join(folder_path, f"tile_*{ext}")))

        tile_list = []
        processed_images = set()

        if xml_files:
            xml_files.sort(key=lambda x: self.extract_tile_number(x))
            for xf in xml_files:
                try:
                    tile = TileMetadata(xml_path=xf)
                    if tile.image_path and os.path.exists(tile.image_path):
                        tile.load_image()
                        if tile.image_data is not None:
                            tile_list.append(tile)
                            processed_images.add(os.path.abspath(tile.image_path))
                except Exception as e:
                    print(f"Error parsing XML tile {xf}: {e}")

        # If any image files exist without an XML pair, or if no XML files were present at all:
        remaining_imgs = [img for img in img_candidates if os.path.abspath(img) not in processed_images]
        if remaining_imgs:
            remaining_imgs.sort(key=lambda x: self.extract_tile_number(x))
            for img in remaining_imgs:
                try:
                    tile = TileMetadata(image_path=img)
                    tile.load_image()
                    if tile.image_data is not None:
                        tile_list.append(tile)
                except Exception as e:
                    print(f"Error loading image tile {img}: {e}")

        tile_list.sort(key=lambda t: t.tile_id)
        return tile_list

    def load_directory(self, folder_path):
        """Loads all tile XML and image files in the specified directory or its subdirectories."""
        if not folder_path or not os.path.exists(folder_path):
            QMessageBox.warning(self, "Directory Not Found", f"Directory does not exist:\n{folder_path}")
            return

        folder_path = os.path.abspath(folder_path)

        # 1. Scan the selected directory
        tiles = self._scan_directory_for_tiles(folder_path)

        # 2. If no tiles directly in selected folder, check subdirectories
        if not tiles:
            candidate_subdirs = self._find_tile_subdirectories(folder_path)
            if len(candidate_subdirs) == 1:
                folder_path = candidate_subdirs[0]
                tiles = self._scan_directory_for_tiles(folder_path)
            elif len(candidate_subdirs) > 1:
                items = [os.path.relpath(p, folder_path) for p in candidate_subdirs]
                chosen, ok = QInputDialog.getItem(
                    self, "Select Tile Dataset",
                    f"Found {len(candidate_subdirs)} tile datasets in {os.path.basename(folder_path)}.\nSelect one to open:",
                    items, 0, False
                )
                if ok and chosen:
                    folder_path = os.path.join(folder_path, chosen)
                    tiles = self._scan_directory_for_tiles(folder_path)
                else:
                    return

        if not tiles:
            QMessageBox.warning(
                self, "No Tiles Found",
                f"No tile images (.mrc, .tif, .tiff) or XML metadata found in:\n{folder_path}"
            )
            return

        self.data_dir = folder_path
        self.tiles = tiles
        self.lbl_info.setText(f"Loaded {len(self.tiles)} tile(s) from:\n{os.path.basename(folder_path)}")
        self.populate_tile_list()
        self.auto_set_grid_dims_from_tiles()
        self.recalculate_initial_offsets()

    def extract_tile_number(self, filename):
        """Extracts integer tile index for sorting."""
        base = os.path.basename(filename).split('.')[0]
        parts = base.split('_')
        if len(parts) >= 4 and parts[2].isdigit():
            return int(parts[2])
        elif len(parts) >= 3 and parts[-1].isdigit():
            return int(parts[-1])
        try:
            return int(parts[-1])
        except ValueError:
            match = re.search(r'\d+', base)
            return int(match.group(0)) if match else 0

    def populate_tile_list(self):
        """Populates the tile selection list widget."""
        self.list_tiles.blockSignals(True)
        self.list_tiles.clear()
        for tile in self.tiles:
            item = QListWidgetItem(f"{tile.tile_name} ({tile.height}x{tile.width})")
            item.setData(Qt.UserRole, tile)
            self.list_tiles.addItem(item)
        self.list_tiles.blockSignals(False)
        self.populate_pair_combos()

    def recalculate_initial_offsets(self):
        """Converts stage coordinates (X, Y) to initial pixel offsets (y_px, x_px), or arranges in a grid if no stage metadata."""
        if not self.tiles:
            return

        has_stage = any(getattr(t, 'has_stage_metadata', False) for t in self.tiles)

        min_sx = min(t.stage_x for t in self.tiles)
        max_sx = max(t.stage_x for t in self.tiles)
        min_sy = min(t.stage_y for t in self.tiles)
        max_sy = max(t.stage_y for t in self.tiles)

        # If stage coordinates exist and are not all identical
        if has_stage and (max_sx > min_sx or max_sy > min_sy):
            invert_y = self.chk_invert_y.isChecked()
            invert_x = self.chk_invert_x.isChecked()

            for tile in self.tiles:
                py_scale = tile.pixel_size_y if tile.pixel_size_y > 0 else 1.0
                px_scale = tile.pixel_size_x if tile.pixel_size_x > 0 else 1.0

                if invert_y:
                    tile.offset_y = (max_sy - tile.stage_y) / py_scale
                else:
                    tile.offset_y = (tile.stage_y - min_sy) / py_scale

                if invert_x:
                    tile.offset_x = (max_sx - tile.stage_x) / px_scale
                else:
                    tile.offset_x = (tile.stage_x - min_sx) / px_scale
        else:
            # Layout tiles in a neat grid (for datasets without stage XML metadata)
            N = len(self.tiles)
            cols = self.spin_grid_cols.value() if hasattr(self, 'spin_grid_cols') else int(np.ceil(np.sqrt(N)))
            for i, tile in enumerate(self.tiles):
                r = i // cols
                c = i % cols
                step_y = int(tile.height * 0.9) if tile.height > 0 else 1000
                step_x = int(tile.width * 0.9) if tile.width > 0 else 1000
                tile.offset_y = float(r * step_y)
                tile.offset_x = float(c * step_x)

        self.render_tiles_in_napari()

    def render_tiles_in_napari(self):
        """Adds or updates all tile image layers in the Napari viewer."""
        self.is_updating = True

        tile_layer_names = {t.tile_name for t in self.tiles}
        existing_layers = [
            l for l in self.viewer.layers
            if l.name in tile_layer_names or l.name.startswith("Tile_") or l.name.startswith("tile_") or l.name == "Tile Bounding Boxes"
        ]
        for layer in existing_layers:
            self.viewer.layers.remove(layer)

        for tile in self.tiles:
            if tile.image_data is None:
                tile.load_image()
            if tile.image_data is None:
                continue

            # Compute contrast limits to avoid blown out or black images
            vmin = float(np.nanpercentile(tile.image_data, 1))
            vmax = float(np.nanpercentile(tile.image_data, 99))
            if np.isnan(vmin) or np.isnan(vmax) or vmin >= vmax:
                vmin = float(np.nanmin(tile.image_data))
                vmax = float(np.nanmax(tile.image_data))
                if np.isnan(vmin) or np.isnan(vmax) or vmin >= vmax:
                    vmin, vmax = 0.0, 1.0

            self.viewer.add_image(
                tile.image_data,
                name=tile.tile_name,
                translate=(tile.offset_y, tile.offset_x),
                blending='translucent',
                opacity=0.85,
                contrast_limits=(vmin, vmax)
            )

        if self.tiles:
            self.set_selected_tiles([self.tiles[0]])

        self.is_updating = False

    def update_bounding_boxes_layer(self):
        """Creates or updates a Shapes layer displaying tile boundaries and IDs."""
        shapes = []
        selected_names = self.selected_tile_names

        edge_colors = []
        edge_widths = []
        for tile in self.tiles:
            y0 = tile.offset_y
            x0 = tile.offset_x
            y1 = y0 + tile.height
            x1 = x0 + tile.width

            rect = np.array([[y0, x0], [y1, x0], [y1, x1], [y0, x1]])
            shapes.append(rect)

            if tile.tile_name in selected_names:
                edge_colors.append('lime')
                edge_widths.append(3)
            else:
                edge_colors.append('yellow')
                edge_widths.append(1.5)

        if "Tile Bounding Boxes" in self.viewer.layers:
            boxes_layer = self.viewer.layers["Tile Bounding Boxes"]
            boxes_layer.data = shapes
            if shapes:
                boxes_layer.edge_color = edge_colors
                boxes_layer.edge_width = edge_widths
        else:
            if shapes:
                self.viewer.add_shapes(
                    shapes,
                    shape_type='rectangle',
                    name="Tile Bounding Boxes",
                    edge_color=edge_colors,
                    face_color='transparent',
                    edge_width=edge_widths,
                    opacity=0.8,
                )

    def get_tile_by_name(self, name):
        """Finds TileMetadata by tile_name."""
        for t in self.tiles:
            if t.tile_name == name:
                return t
        return None

    def populate_pair_combos(self):
        """Populates the pair shift and grid anchor combo boxes with currently loaded tile names."""
        names = [t.tile_name for t in self.tiles]
        combos = [
            getattr(self, 'combo_source_ref', None),
            getattr(self, 'combo_source_target', None),
            getattr(self, 'combo_dest_ref', None),
            getattr(self, 'combo_dest_target', None),
            getattr(self, 'combo_grid_anchor', None),
        ]
        for combo in combos:
            if combo is not None:
                current = combo.currentText()
                combo.blockSignals(True)
                combo.clear()
                combo.addItems(names)
                if current in names:
                    combo.setCurrentText(current)
                elif names:
                    combo.setCurrentIndex(0)
                combo.blockSignals(False)

    def on_grid_dims_changed(self):
        """Updates grid info label and dynamic button text when cols/rows/order changes."""
        if not hasattr(self, 'spin_grid_cols') or not hasattr(self, 'spin_grid_rows'):
            return
        cols = self.spin_grid_cols.value()
        rows = self.spin_grid_rows.value()
        total_cells = cols * rows
        n_loaded = len(self.tiles)
        if hasattr(self, 'lbl_grid_info'):
            self.lbl_grid_info.setText(
                f"Grid: {cols} cols x {rows} rows = {total_cells} tiles (Loaded: {n_loaded})"
            )

        order = self.combo_scan_order.currentText() if hasattr(self, 'combo_scan_order') else "Row-by-Row"
        if "Column-by-Column" in order:
            col_target_idx = rows + 1
            row_target_idx = 2
        else:
            col_target_idx = 2
            row_target_idx = cols + 1

        if hasattr(self, 'btn_record_col_shift'):
            self.btn_record_col_shift.setText(f"📏 Record Col Shift (Tile 1 → Tile {col_target_idx})")
        if hasattr(self, 'btn_record_row_shift'):
            self.btn_record_row_shift.setText(f"📏 Record Row Shift (Tile 1 → Tile {row_target_idx})")

    def auto_set_grid_dims_from_tiles(self):
        """Calculates and sets sensible default grid dimensions based on number of loaded tiles."""
        N = len(self.tiles)
        if N <= 0 or not hasattr(self, 'spin_grid_cols') or not hasattr(self, 'spin_grid_rows'):
            return

        best_cols, best_rows = None, None
        sqrt_n = int(round(np.sqrt(N)))
        if sqrt_n * sqrt_n == N:
            best_cols, best_rows = sqrt_n, sqrt_n
        else:
            for c in range(sqrt_n, 0, -1):
                if N % c == 0:
                    r = N // c
                    best_cols, best_rows = max(c, r), min(c, r)
                    break

        if not best_cols:
            best_cols = int(np.ceil(np.sqrt(N)))
            best_rows = int(np.ceil(N / best_cols))

        self.spin_grid_cols.blockSignals(True)
        self.spin_grid_rows.blockSignals(True)
        self.spin_grid_cols.setValue(best_cols)
        self.spin_grid_rows.setValue(best_rows)
        self.spin_grid_cols.blockSignals(False)
        self.spin_grid_rows.blockSignals(False)
        self.on_grid_dims_changed()

    def get_grid_tile_coord(self, index, cols, rows, scan_order):
        """Returns (row, col) grid coordinates for a tile index based on scan order."""
        if "Column-by-Column" in scan_order:
            if "Snake" in scan_order:
                c = index // rows
                r = (index % rows) if (c % 2 == 0) else (rows - 1 - (index % rows))
            else:
                c = index // rows
                r = index % rows
        else:  # Row-by-Row
            if "Snake" in scan_order:
                r = index // cols
                c = (index % cols) if (r % 2 == 0) else (cols - 1 - (index % cols))
            else:
                r = index // cols
                c = index % cols
        return r, c

    def record_col_shift(self):
        """Records relative shift (dx, dy) for the horizontal column step."""
        selected = self.get_selected_tiles()
        if len(selected) == 2:
            tile_a, tile_b = selected[0], selected[1]
        elif len(self.tiles) >= 2:
            cols = self.spin_grid_cols.value()
            rows = self.spin_grid_rows.value()
            scan_order = self.combo_scan_order.currentText()
            target_idx = rows if "Column-by-Column" in scan_order else 1
            if target_idx < len(self.tiles):
                tile_a = self.tiles[0]
                tile_b = self.tiles[target_idx]
            else:
                tile_a = self.tiles[0]
                tile_b = self.tiles[1]
        else:
            QMessageBox.information(self, "Need 2 Tiles", "Please load at least 2 tiles to record the column step shift.")
            return

        dy = tile_b.offset_y - tile_a.offset_y
        dx = tile_b.offset_x - tile_a.offset_x

        self.spin_col_dx.setValue(dx)
        self.spin_col_dy.setValue(dy)

        QMessageBox.information(
            self, "Column Shift Recorded",
            f"Recorded Column Step Shift from '{tile_a.tile_name}' to '{tile_b.tile_name}':\n\n"
            f"ΔX = {dx:+.2f} px\nΔY = {dy:+.2f} px"
        )
        print(f"Recorded col shift from {tile_a.tile_name} to {tile_b.tile_name}: dx={dx:.2f}, dy={dy:.2f}")

    def record_row_shift(self):
        """Records relative shift (dx, dy) for the vertical row step."""
        selected = self.get_selected_tiles()
        if len(selected) == 2:
            tile_a, tile_b = selected[0], selected[1]
        elif len(self.tiles) >= 2:
            cols = self.spin_grid_cols.value()
            rows = self.spin_grid_rows.value()
            scan_order = self.combo_scan_order.currentText()
            target_idx = 1 if "Column-by-Column" in scan_order else cols
            if target_idx < len(self.tiles):
                tile_a = self.tiles[0]
                tile_b = self.tiles[target_idx]
            else:
                QMessageBox.information(
                    self, "Select Row Pair",
                    f"Dataset has {len(self.tiles)} tiles, but Tile {target_idx + 1} is needed for row shift.\n"
                    "Please select 2 vertically adjacent tiles on canvas to record row shift."
                )
                return
        else:
            QMessageBox.information(self, "Need 2 Tiles", "Please load at least 2 tiles to record the row step shift.")
            return

        dy = tile_b.offset_y - tile_a.offset_y
        dx = tile_b.offset_x - tile_a.offset_x

        self.spin_row_dx.setValue(dx)
        self.spin_row_dy.setValue(dy)

        QMessageBox.information(
            self, "Row Shift Recorded",
            f"Recorded Row Step Shift from '{tile_a.tile_name}' to '{tile_b.tile_name}':\n\n"
            f"ΔX = {dx:+.2f} px\nΔY = {dy:+.2f} px"
        )
        print(f"Recorded row shift from {tile_a.tile_name} to {tile_b.tile_name}: dx={dx:.2f}, dy={dy:.2f}")

    def record_both_grid_shifts(self):
        """Automatically records both column and row shifts from grid tile offsets."""
        if len(self.tiles) < 2:
            QMessageBox.information(self, "Need Tiles", "Please load at least 2 tiles to record shifts.")
            return

        cols = self.spin_grid_cols.value()
        rows = self.spin_grid_rows.value()
        scan_order = self.combo_scan_order.currentText()

        col_target_idx = rows if "Column-by-Column" in scan_order else 1
        row_target_idx = 1 if "Column-by-Column" in scan_order else cols

        tile_0 = self.tiles[0]
        recorded = []

        if col_target_idx < len(self.tiles):
            tile_col = self.tiles[col_target_idx]
            dx_c = tile_col.offset_x - tile_0.offset_x
            dy_c = tile_col.offset_y - tile_0.offset_y
            self.spin_col_dx.setValue(dx_c)
            self.spin_col_dy.setValue(dy_c)
            recorded.append(f"Col Step ({tile_0.tile_name} → {tile_col.tile_name}): ΔX={dx_c:+.2f}, ΔY={dy_c:+.2f}")

        if row_target_idx < len(self.tiles):
            tile_row = self.tiles[row_target_idx]
            dx_r = tile_row.offset_x - tile_0.offset_x
            dy_r = tile_row.offset_y - tile_0.offset_y
            self.spin_row_dx.setValue(dx_r)
            self.spin_row_dy.setValue(dy_r)
            recorded.append(f"Row Step ({tile_0.tile_name} → {tile_row.tile_name}): ΔX={dx_r:+.2f}, ΔY={dy_r:+.2f}")

        if recorded:
            QMessageBox.information(
                self, "Grid Shifts Recorded",
                "Successfully recorded shifts:\n\n" + "\n".join(recorded)
            )
        else:
            QMessageBox.warning(self, "Shifts Not Recorded", "Could not find target tiles to record shifts.")

    def apply_uniform_grid_shift(self):
        """Applies uniform column and row coordinate shifts across all tiles in the grid."""
        if not self.tiles:
            QMessageBox.information(self, "No Tiles", "Please load tiles first.")
            return

        cols = self.spin_grid_cols.value()
        rows = self.spin_grid_rows.value()
        scan_order = self.combo_scan_order.currentText()

        dx_col = self.spin_col_dx.value()
        dy_col = self.spin_col_dy.value()
        dx_row = self.spin_row_dx.value()
        dy_row = self.spin_row_dy.value()

        if dx_col == 0.0 and dy_col == 0.0 and dx_row == 0.0 and dy_row == 0.0:
            res = QMessageBox.question(
                self, "Zero Shifts",
                "Both Column and Row shifts are currently 0.0 px.\nDo you still want to apply?",
                QMessageBox.Yes | QMessageBox.No
            )
            if res != QMessageBox.Yes:
                return

        # Find anchor tile and its (row, col)
        anchor_name = self.combo_grid_anchor.currentText()
        anchor_tile = self.get_tile_by_name(anchor_name) or self.tiles[0]
        anchor_idx = self.tiles.index(anchor_tile) if anchor_tile in self.tiles else 0
        r_anchor, c_anchor = self.get_grid_tile_coord(anchor_idx, cols, rows, scan_order)

        # Base origin (r=0, c=0) coordinates
        Y0 = anchor_tile.offset_y - (r_anchor * dy_row + c_anchor * dy_col)
        X0 = anchor_tile.offset_x - (r_anchor * dx_row + c_anchor * dx_col)

        self.is_updating = True
        count = 0

        for i, tile in enumerate(self.tiles):
            r, c = self.get_grid_tile_coord(i, cols, rows, scan_order)
            new_y = Y0 + r * dy_row + c * dy_col
            new_x = X0 + r * dx_row + c * dx_col

            tile.offset_y = float(new_y)
            tile.offset_x = float(new_x)

            if tile.tile_name in self.viewer.layers:
                self.viewer.layers[tile.tile_name].translate = (tile.offset_y, tile.offset_x)

            count += 1

        selected = self.get_selected_tiles()
        if selected:
            self.spin_y.setValue(selected[0].offset_y)
            self.spin_x.setValue(selected[0].offset_x)

        self.update_bounding_boxes_layer()
        self.is_updating = False

        if hasattr(self.viewer, 'reset_view'):
            self.viewer.reset_view()

        QMessageBox.information(
            self, "Grid Shifts Applied",
            f"Successfully applied uniform shifts to {count} tiles across a {cols}x{rows} grid!\n\n"
            f"Col Step: ΔX={dx_col:+.2f} px, ΔY={dy_col:+.2f} px\n"
            f"Row Step: ΔX={dx_row:+.2f} px, ΔY={dy_row:+.2f} px\n"
            f"Anchor: {anchor_tile.tile_name}"
        )
        print(
            f"Uniform grid shift applied to {count} tiles ({cols}x{rows}, {scan_order}): "
            f"col_step=({dy_col:.2f}, {dx_col:.2f}), row_step=({dy_row:.2f}, {dx_row:.2f})"
        )

    def get_selected_tiles(self):
        """Returns list of currently selected TileMetadata objects preserving selection order."""
        tile_map = {t.tile_name: t for t in self.tiles}
        ordered = [tile_map[name] for name in getattr(self, 'selected_tile_order', []) if name in tile_map]
        remaining = [t for t in self.tiles if t.tile_name in self.selected_tile_names and t not in ordered]
        return ordered + remaining

    def set_selected_tiles(self, tiles_list):
        """Sets current selection in self.selected_tile_names, Qt list, and Napari layer selection."""
        self.is_updating = True
        self.selected_tile_order = [t.tile_name for t in tiles_list if t is not None]
        self.selected_tile_names = set(self.selected_tile_order)

        # Update Qt List Selection
        self.list_tiles.blockSignals(True)
        self.list_tiles.clearSelection()
        for i in range(self.list_tiles.count()):
            item = self.list_tiles.item(i)
            t = item.data(Qt.UserRole)
            if t and t.tile_name in self.selected_tile_names:
                item.setSelected(True)
        self.list_tiles.blockSignals(False)

        # Update Napari Layer Selection
        self.viewer.layers.selection.events.changed.block()
        try:
            self.viewer.layers.selection.clear()
            for t_name in self.selected_tile_order:
                if t_name in self.viewer.layers:
                    self.viewer.layers.selection.add(self.viewer.layers[t_name])
        finally:
            self.viewer.layers.selection.events.changed.unblock()

        # Update Status Label and Spinboxes
        count = len(self.selected_tile_names)
        ordered = self.get_selected_tiles()
        if count == 0:
            self.lbl_selected.setText("Selected: 0 tiles")
        elif count == 1:
            active = ordered[0]
            self.lbl_selected.setText(f"Selected: {active.tile_name}")
            self.spin_y.setValue(active.offset_y)
            self.spin_x.setValue(active.offset_x)
        else:
            active = ordered[0]
            self.lbl_selected.setText(f"Selected: {count} tiles (Group)")
            self.spin_y.setValue(active.offset_y)
            self.spin_x.setValue(active.offset_x)

        # Auto-update Pair Shift combo boxes when tiles are selected
        if len(ordered) == 2:
            t1, t2 = ordered[0], ordered[1]
            if not getattr(self, 'recorded_shift', None):
                if hasattr(self, 'combo_source_ref') and hasattr(self, 'combo_source_target'):
                    self.combo_source_ref.blockSignals(True)
                    self.combo_source_target.blockSignals(True)
                    self.combo_source_ref.setCurrentText(t1.tile_name)
                    self.combo_source_target.setCurrentText(t2.tile_name)
                    self.combo_source_ref.blockSignals(False)
                    self.combo_source_target.blockSignals(False)
            else:
                if hasattr(self, 'combo_dest_ref') and hasattr(self, 'combo_dest_target'):
                    self.combo_dest_ref.blockSignals(True)
                    self.combo_dest_target.blockSignals(True)
                    self.combo_dest_ref.setCurrentText(t1.tile_name)
                    self.combo_dest_target.setCurrentText(t2.tile_name)
                    self.combo_dest_ref.blockSignals(False)
                    self.combo_dest_target.blockSignals(False)
        elif len(ordered) == 1:
            t1 = ordered[0]
            if getattr(self, 'recorded_shift', None) and hasattr(self, 'combo_dest_target'):
                self.combo_dest_target.blockSignals(True)
                self.combo_dest_target.setCurrentText(t1.tile_name)
                self.combo_dest_target.blockSignals(False)

        self.update_bounding_boxes_layer()
        self.is_updating = False

    def on_tile_list_selection(self):
        """Handles selection changes in the Qt tile list."""
        if self.is_updating:
            return

        items = self.list_tiles.selectedItems()
        selected_tiles = [item.data(Qt.UserRole) for item in items if item.data(Qt.UserRole) is not None]
        self.set_selected_tiles(selected_tiles)

    def on_napari_layer_selection_changed(self, event=None):
        """Handles selection changes in Napari layers."""
        if self.is_updating:
            return

        if self.viewer.layers.selection:
            tile_names = {t.tile_name for t in self.tiles}
            selected_names = [l.name for l in self.viewer.layers.selection if l.name in tile_names]
            if selected_names:
                name_map = {t.tile_name: t for t in self.tiles}
                selected_tiles = [name_map[name] for name in selected_names if name in name_map]
                self.set_selected_tiles(selected_tiles)

    def on_spin_offset_changed(self):
        """Callback when Y or X offset spinbox values are modified."""
        if self.is_updating:
            return

        selected = self.get_selected_tiles()
        if not selected:
            return

        active = selected[0]
        dy = self.spin_y.value() - active.offset_y
        dx = self.spin_x.value() - active.offset_x

        if dy == 0 and dx == 0:
            return

        self.nudge_selected_tiles(dy, dx)

    def nudge_selected_tiles(self, dy, dx):
        """Nudges ONLY the currently selected tiles by (dy, dx)."""
        selected = self.get_selected_tiles()
        if not selected:
            return

        self.is_updating = True
        for tile in selected:
            tile.offset_y += dy
            tile.offset_x += dx

            if tile.tile_name in self.viewer.layers:
                self.viewer.layers[tile.tile_name].translate = (tile.offset_y, tile.offset_x)

        active = selected[0]
        self.spin_y.setValue(active.offset_y)
        self.spin_x.setValue(active.offset_x)

        self.update_bounding_boxes_layer()
        self.is_updating = False

    def record_shift_from_selection(self):
        """Records the relative shift vector (dy, dx) between two selected tiles or source combo tiles."""
        selected = self.get_selected_tiles()
        if len(selected) == 2:
            tile_ref = selected[0]
            tile_target = selected[1]
            if hasattr(self, 'combo_source_ref') and hasattr(self, 'combo_source_target'):
                self.combo_source_ref.blockSignals(True)
                self.combo_source_target.blockSignals(True)
                self.combo_source_ref.setCurrentText(tile_ref.tile_name)
                self.combo_source_target.setCurrentText(tile_target.tile_name)
                self.combo_source_ref.blockSignals(False)
                self.combo_source_target.blockSignals(False)
        else:
            tile_ref = self.get_tile_by_name(self.combo_source_ref.currentText())
            tile_target = self.get_tile_by_name(self.combo_source_target.currentText())

        if not tile_ref or not tile_target:
            QMessageBox.information(
                self, "Select 2 Tiles",
                "Please select exactly 2 tiles (or choose Reference and Target from the dropdowns) to record their shift."
            )
            return

        if tile_ref.tile_name == tile_target.tile_name:
            QMessageBox.warning(
                self, "Identical Tiles",
                "Reference and Target must be two different tiles."
            )
            return

        dy = tile_target.offset_y - tile_ref.offset_y
        dx = tile_target.offset_x - tile_ref.offset_x

        self.recorded_shift = (dy, dx)
        self.recorded_source_pair = (tile_ref.tile_name, tile_target.tile_name)

        self.lbl_recorded_shift.setText(
            f"Recorded Shift:\n"
            f"  Ref: {tile_ref.tile_name}\n"
            f"  Target: {tile_target.tile_name}\n"
            f"  ΔY = {dy:+.2f} px, ΔX = {dx:+.2f} px"
        )
        self.lbl_recorded_shift.setStyleSheet(
            "padding: 5px; background-color: #e3f2fd; border: 1px solid #90caf9; border-radius: 4px; font-weight: bold; color: #0d47a1;"
        )
        print(f"Recorded shift between '{tile_ref.tile_name}' and '{tile_target.tile_name}': dy={dy:.2f}, dx={dx:.2f}")

    def apply_shift_to_pair(self):
        """Applies the recorded coordinate shift (dy, dx) to another tile pair."""
        if self.recorded_shift is None:
            QMessageBox.warning(
                self, "No Recorded Shift",
                "Please select two tiles and record their shift first."
            )
            return

        dy, dx = self.recorded_shift
        selected = self.get_selected_tiles()

        if len(selected) == 2:
            dest_ref = selected[0]
            dest_target = selected[1]
            if hasattr(self, 'combo_dest_ref') and hasattr(self, 'combo_dest_target'):
                self.combo_dest_ref.blockSignals(True)
                self.combo_dest_target.blockSignals(True)
                self.combo_dest_ref.setCurrentText(dest_ref.tile_name)
                self.combo_dest_target.setCurrentText(dest_target.tile_name)
                self.combo_dest_ref.blockSignals(False)
                self.combo_dest_target.blockSignals(False)
        elif len(selected) == 1:
            dest_target = selected[0]
            dest_ref = self.get_tile_by_name(self.combo_dest_ref.currentText())
        else:
            dest_ref = self.get_tile_by_name(self.combo_dest_ref.currentText())
            dest_target = self.get_tile_by_name(self.combo_dest_target.currentText())

        if not dest_ref or not dest_target:
            QMessageBox.information(
                self, "Select Destination Pair",
                "Please select 2 tiles (or choose Reference and Move tiles from the dropdowns) to apply the shift."
            )
            return

        if dest_ref.tile_name == dest_target.tile_name:
            QMessageBox.warning(
                self, "Identical Tiles",
                "Destination Reference and Move target must be two different tiles."
            )
            return

        old_y, old_x = dest_target.offset_y, dest_target.offset_x
        dest_target.offset_y = dest_ref.offset_y + dy
        dest_target.offset_x = dest_ref.offset_x + dx

        self.is_updating = True
        if dest_target.tile_name in self.viewer.layers:
            self.viewer.layers[dest_target.tile_name].translate = (dest_target.offset_y, dest_target.offset_x)

        # Update spinboxes if dest_target is currently active
        selected_curr = self.get_selected_tiles()
        if selected_curr and selected_curr[0].tile_name == dest_target.tile_name:
            self.spin_y.setValue(dest_target.offset_y)
            self.spin_x.setValue(dest_target.offset_x)

        self.update_bounding_boxes_layer()
        self.is_updating = False

        print(
            f"Applied shift to pair: moved '{dest_target.tile_name}' relative to '{dest_ref.tile_name}' "
            f"from ({old_y:.2f}, {old_x:.2f}) to ({dest_target.offset_y:.2f}, {dest_target.offset_x:.2f}) "
            f"(Shift: dy={dy:+.2f}, dx={dx:+.2f})"
        )

    def invert_recorded_shift(self):
        """Inverts the recorded shift vector (dy = -dy, dx = -dx)."""
        if self.recorded_shift is None:
            QMessageBox.information(self, "No Recorded Shift", "No shift has been recorded yet to invert.")
            return

        dy, dx = self.recorded_shift
        self.recorded_shift = (-dy, -dx)
        src = getattr(self, 'recorded_source_pair', None)
        pair_str = f" ({src[1]} -> {src[0]})" if src else ""
        self.lbl_recorded_shift.setText(
            f"Inverted Shift{pair_str}:\n"
            f"  ΔY = {-dy:+.2f} px, ΔX = {-dx:+.2f} px"
        )

    def swap_dest_pair(self):
        """Swaps the destination reference and target tiles in the combo boxes and selection."""
        t_ref = self.combo_dest_ref.currentText()
        t_target = self.combo_dest_target.currentText()
        self.combo_dest_ref.blockSignals(True)
        self.combo_dest_target.blockSignals(True)
        self.combo_dest_ref.setCurrentText(t_target)
        self.combo_dest_target.setCurrentText(t_ref)
        self.combo_dest_ref.blockSignals(False)
        self.combo_dest_target.blockSignals(False)

        selected = self.get_selected_tiles()
        if len(selected) == 2:
            self.set_selected_tiles([selected[1], selected[0]])

    def nudge_by_recorded_shift(self):
        """Nudges the currently selected tile(s) by the recorded (dy, dx)."""
        if self.recorded_shift is None:
            QMessageBox.information(self, "No Recorded Shift", "No shift has been recorded yet.")
            return
        dy, dx = self.recorded_shift
        self.nudge_selected_tiles(dy=dy, dx=dx)

    def auto_align_active_tile(self):
        """Refines alignment of the active tile against neighboring overlapping tiles using phase cross-correlation."""
        selected = self.get_selected_tiles()
        if not selected:
            QMessageBox.information(self, "No Selection", "Please select a tile to align.")
            return

        active_tile = selected[0]
        ref_tiles = [t for t in self.tiles if t.tile_name != active_tile.tile_name]
        if not ref_tiles:
            return

        best_overlap_area = 0
        best_ref = None
        best_overlap_rect = None

        y0, x0 = active_tile.offset_y, active_tile.offset_x
        y1, x1 = y0 + active_tile.height, x0 + active_tile.width

        for ref in ref_tiles:
            ry0, rx0 = ref.offset_y, ref.offset_x
            ry1, rx1 = ry0 + ref.height, rx0 + ref.width

            iy0 = max(y0, ry0)
            ix0 = max(x0, rx0)
            iy1 = min(y1, ry1)
            ix1 = min(x1, rx1)

            if iy1 > iy0 and ix1 > ix0:
                area = (iy1 - iy0) * (ix1 - ix0)
                if area > best_overlap_area:
                    best_overlap_area = area
                    best_ref = ref
                    best_overlap_rect = (iy0, ix0, iy1, ix1)

        if not best_ref or best_overlap_rect is None:
            QMessageBox.information(self, "No Overlap", f"No overlapping neighbor tiles found for {active_tile.tile_name}.")
            return

        iy0, ix0, iy1, ix1 = best_overlap_rect

        ay0, ax0 = int(round(iy0 - active_tile.offset_y)), int(round(ix0 - active_tile.offset_x))
        ay1, ax1 = int(round(iy1 - active_tile.offset_y)), int(round(ix1 - active_tile.offset_x))

        ry0, rx0 = int(round(iy0 - best_ref.offset_y)), int(round(ix0 - best_ref.offset_x))
        ry1, rx1 = int(round(iy1 - best_ref.offset_y)), int(round(ix1 - best_ref.offset_x))

        # Clamp coordinates to valid bounds
        ay0, ay1 = max(0, min(active_tile.height, ay0)), max(0, min(active_tile.height, ay1))
        ax0, ax1 = max(0, min(active_tile.width, ax0)), max(0, min(active_tile.width, ax1))
        ry0, ry1 = max(0, min(best_ref.height, ry0)), max(0, min(best_ref.height, ry1))
        rx0, rx1 = max(0, min(best_ref.width, rx0)), max(0, min(best_ref.width, rx1))

        ch = min(ay1 - ay0, ry1 - ry0)
        cw = min(ax1 - ax0, rx1 - rx0)

        if ch <= 0 or cw <= 0:
            return

        crop_active = active_tile.image_data[ay0:ay0+ch, ax0:ax0+cw]
        crop_ref = best_ref.image_data[ry0:ry0+ch, rx0:rx0+cw]

        if crop_active.size == 0 or crop_ref.size == 0:
            return

        try:
            shift, error, _ = phase_cross_correlation(crop_ref, crop_active, upsample_factor=10)
            dy, dx = shift[0], shift[1]

            self.nudge_selected_tiles(dy, dx)
            print(f"Auto-aligned {active_tile.tile_name} with {best_ref.tile_name}: shift=(dy={dy:.2f}, dx={dx:.2f})")
        except Exception as e:
            print(f"Auto-align error: {e}")

    def auto_align_all_tiles(self):
        """Iteratively refines alignment across all overlapping tile pairs."""
        if len(self.tiles) < 2:
            return

        for i in range(len(self.tiles)):
            tile = self.tiles[i]
            self.set_selected_tiles([tile])
            self.auto_align_active_tile()

        QMessageBox.information(self, "Auto-Align Complete", "Iterative phase cross-correlation alignment completed across all tiles.")

    def fuse_tiles(self):
        """Fuses all tiles into a single stitched composite image array."""
        if not self.tiles:
            return

        mode = self.combo_blend.currentText()
        norm_contrast = self.chk_norm_contrast.isChecked()

        min_y = min(t.offset_y for t in self.tiles)
        min_x = min(t.offset_x for t in self.tiles)
        max_y = max(t.offset_y + t.height for t in self.tiles)
        max_x = max(t.offset_x + t.width for t in self.tiles)

        canvas_h = int(np.ceil(max_y - min_y))
        canvas_w = int(np.ceil(max_x - min_x))

        print(f"Fusing {len(self.tiles)} tiles into canvas shape ({canvas_h}, {canvas_w})...")

        if mode == "Maximum Intensity":
            composite = np.zeros((canvas_h, canvas_w), dtype=np.float32)
            for tile in self.tiles:
                y0 = int(round(tile.offset_y - min_y))
                x0 = int(round(tile.offset_x - min_x))
                h, w = tile.height, tile.width

                img = tile.image_data
                if norm_contrast:
                    img = (img - img.min()) / (img.max() - img.min() + 1e-8)

                dh, dw = min(h, canvas_h - y0), min(w, canvas_w - x0)
                if dh <= 0 or dw <= 0:
                    continue
                sub = composite[y0:y0+dh, x0:x0+dw]
                composite[y0:y0+dh, x0:x0+dw] = np.maximum(sub, img[:dh, :dw])

        elif mode == "Average / Mean":
            composite = np.zeros((canvas_h, canvas_w), dtype=np.float32)
            count = np.zeros((canvas_h, canvas_w), dtype=np.float32)

            for tile in self.tiles:
                y0 = int(round(tile.offset_y - min_y))
                x0 = int(round(tile.offset_x - min_x))
                h, w = tile.height, tile.width

                img = tile.image_data
                if norm_contrast:
                    img = (img - img.min()) / (img.max() - img.min() + 1e-8)

                dh, dw = min(h, canvas_h - y0), min(w, canvas_w - x0)
                if dh <= 0 or dw <= 0:
                    continue
                composite[y0:y0+dh, x0:x0+dw] += img[:dh, :dw]
                count[y0:y0+dh, x0:x0+dw] += 1.0

            count[count == 0] = 1.0
            composite = composite / count

        elif mode == "Linear Feathering":
            composite = np.zeros((canvas_h, canvas_w), dtype=np.float32)
            weight_sum = np.zeros((canvas_h, canvas_w), dtype=np.float32)

            for tile in self.tiles:
                y0 = int(round(tile.offset_y - min_y))
                x0 = int(round(tile.offset_x - min_x))
                h, w = tile.height, tile.width

                mask = np.ones((h, w), dtype=bool)
                weight = distance_transform_edt(mask)
                weight = weight / (weight.max() + 1e-8)

                img = tile.image_data
                if norm_contrast:
                    img = (img - img.min()) / (img.max() - img.min() + 1e-8)

                dh, dw = min(h, canvas_h - y0), min(w, canvas_w - x0)
                if dh <= 0 or dw <= 0:
                    continue
                composite[y0:y0+dh, x0:x0+dw] += img[:dh, :dw] * weight[:dh, :dw]
                weight_sum[y0:y0+dh, x0:x0+dw] += weight[:dh, :dw]

            weight_sum[weight_sum == 0] = 1.0
            composite = composite / weight_sum

        self.fused_image = composite
        self.fused_origin = (min_y, min_x)

        if "Fused Stitch" in self.viewer.layers:
            self.viewer.layers.remove("Fused Stitch")

        self.viewer.add_image(
            composite,
            name="Fused Stitch",
            translate=(min_y, min_x),
            colormap='gray',
            blending='additive'
        )

        QMessageBox.information(self, "Fusion Complete", f"Successfully fused tiles into 'Fused Stitch' layer!\nDimensions: {canvas_w} x {canvas_h} px")

    def save_fused_image(self):
        """Saves fused composite image as MRC or TIFF."""
        if not hasattr(self, 'fused_image') or self.fused_image is None:
            QMessageBox.warning(self, "No Fused Image", "Please run 'Fuse & Generate Stitched Image' first.")
            return

        default_name = os.path.join(self.data_dir or "", "Stitched_Composite.mrc")
        save_path, selected_filter = QFileDialog.getSaveFileName(
            self, "Save Fused Composite Image", default_name, "MRC Files (*.mrc);;TIFF Files (*.tif *.tiff)"
        )

        if not save_path:
            return

        try:
            if save_path.lower().endswith(('.tif', '.tiff')):
                tif.imwrite(save_path, self.fused_image.astype(np.float32))
            else:
                with mrcfile.new(save_path, overwrite=True) as mrc:
                    mrc.set_data(self.fused_image.astype(np.float32))

            QMessageBox.information(self, "Save Successful", f"Saved stitched composite image to:\n{save_path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Failed to save image:\n{e}")

    def load_aligned_coordinates(self, json_path=None):
        """Loads and applies aligned tile coordinates from a JSON file."""
        if not json_path:
            start_dir = self.data_dir if (self.data_dir and os.path.exists(self.data_dir)) else ""
            json_path, _ = QFileDialog.getOpenFileName(
                self, "Open Aligned Tile Coordinates (.json)", start_dir, "JSON Files (*.json);;All Files (*)"
            )
            if not json_path:
                return

        json_path = os.path.abspath(os.path.expanduser(json_path))
        if not os.path.exists(json_path):
            QMessageBox.critical(self, "File Not Found", f"Coordinates file does not exist:\n{json_path}")
            return

        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
        except Exception as e:
            QMessageBox.critical(self, "Invalid JSON", f"Failed to read JSON file:\n{e}")
            return

        # Restore grid settings if present in JSON
        if isinstance(data, dict) and "grid" in data and isinstance(data["grid"], dict):
            g = data["grid"]
            if "cols" in g and hasattr(self, 'spin_grid_cols'):
                self.spin_grid_cols.setValue(int(g["cols"]))
            if "rows" in g and hasattr(self, 'spin_grid_rows'):
                self.spin_grid_rows.setValue(int(g["rows"]))
            if "scan_order" in g and hasattr(self, 'combo_scan_order'):
                idx = self.combo_scan_order.findText(g["scan_order"])
                if idx >= 0:
                    self.combo_scan_order.setCurrentIndex(idx)
            if "col_shift_dx" in g and hasattr(self, 'spin_col_dx'):
                self.spin_col_dx.setValue(float(g["col_shift_dx"]))
            if "col_shift_dy" in g and hasattr(self, 'spin_col_dy'):
                self.spin_col_dy.setValue(float(g["col_shift_dy"]))
            if "row_shift_dx" in g and hasattr(self, 'spin_row_dx'):
                self.spin_row_dx.setValue(float(g["row_shift_dx"]))
            if "row_shift_dy" in g and hasattr(self, 'spin_row_dy'):
                self.spin_row_dy.setValue(float(g["row_shift_dy"]))

        # If tiles are not loaded yet, check if directory can be loaded
        if not self.tiles:
            target_dir = None
            if isinstance(data, dict) and "directory" in data and data["directory"]:
                if os.path.exists(data["directory"]):
                    target_dir = data["directory"]
            if not target_dir:
                parent_dir = os.path.dirname(json_path)
                if self._scan_directory_for_tiles(parent_dir):
                    target_dir = parent_dir
            if target_dir:
                self.load_directory(target_dir)

        if not self.tiles:
            QMessageBox.warning(
                self, "No Tiles Loaded",
                "Please open a tile directory first before applying aligned coordinates."
            )
            return

        entries = []
        if isinstance(data, dict):
            if "tiles" in data:
                raw_tiles = data["tiles"]
                if isinstance(raw_tiles, list):
                    entries = raw_tiles
                elif isinstance(raw_tiles, dict):
                    entries = [{"tile_name": k, **v} if isinstance(v, dict) else {"tile_name": k, "offset": v}
                               for k, v in raw_tiles.items()]
            else:
                for k, v in data.items():
                    if k == "directory":
                        continue
                    if isinstance(v, dict):
                        entries.append({"tile_name": k, **v})
                    elif isinstance(v, (list, tuple)) and len(v) >= 2:
                        entries.append({"tile_name": k, "offset_y_px": v[0], "offset_x_px": v[1]})
        elif isinstance(data, list):
            entries = data

        if not entries:
            QMessageBox.warning(
                self, "No Coordinates Found",
                f"No tile offset data found in:\n{json_path}"
            )
            return

        matched_count = 0
        self.is_updating = True

        for entry in entries:
            if not isinstance(entry, dict):
                continue

            y = None
            x = None
            for y_key in ["offset_y_px", "offset_y", "y_px", "y", "stage_y_px"]:
                if y_key in entry and entry[y_key] is not None:
                    try:
                        y = float(entry[y_key])
                        break
                    except (ValueError, TypeError):
                        pass

            for x_key in ["offset_x_px", "offset_x", "x_px", "x", "stage_x_px"]:
                if x_key in entry and entry[x_key] is not None:
                    try:
                        x = float(entry[x_key])
                        break
                    except (ValueError, TypeError):
                        pass

            if y is None or x is None:
                if "offset" in entry and isinstance(entry["offset"], (list, tuple)) and len(entry["offset"]) >= 2:
                    y = float(entry["offset"][0])
                    x = float(entry["offset"][1])
                elif "translate" in entry and isinstance(entry["translate"], (list, tuple)) and len(entry["translate"]) >= 2:
                    y = float(entry["translate"][0])
                    x = float(entry["translate"][1])

            if y is None or x is None:
                continue

            target_tile = None
            entry_name = str(entry.get("tile_name") or entry.get("name") or "")
            entry_file = str(entry.get("image_path") or entry.get("mrc_path") or entry.get("xml_path") or "")
            entry_id = entry.get("tile_id")

            for t in self.tiles:
                if entry_name and t.tile_name == entry_name:
                    target_tile = t
                    break
                if entry_name and t.tile_name.lower() == entry_name.lower():
                    target_tile = t
                    break
                if entry_file and (t.filename == os.path.basename(entry_file) or
                                   os.path.splitext(t.filename)[0] == os.path.splitext(os.path.basename(entry_file))[0]):
                    target_tile = t
                    break
                if entry_name and (t.filename == entry_name or os.path.splitext(t.filename)[0] == entry_name):
                    target_tile = t
                    break
                if entry_id is not None and t.tile_id != 0 and t.tile_id == entry_id:
                    target_tile = t
                    break

            if target_tile:
                target_tile.offset_y = y
                target_tile.offset_x = x
                if "stage_x" in entry and entry["stage_x"] is not None:
                    target_tile.stage_x = float(entry["stage_x"])
                if "stage_y" in entry and entry["stage_y"] is not None:
                    target_tile.stage_y = float(entry["stage_y"])
                if "pixel_size_x" in entry and entry["pixel_size_x"] is not None:
                    target_tile.pixel_size_x = float(entry["pixel_size_x"])
                if "pixel_size_y" in entry and entry["pixel_size_y"] is not None:
                    target_tile.pixel_size_y = float(entry["pixel_size_y"])

                if target_tile.tile_name in self.viewer.layers:
                    self.viewer.layers[target_tile.tile_name].translate = (y, x)

                matched_count += 1

        selected = self.get_selected_tiles()
        if selected:
            self.spin_y.setValue(selected[0].offset_y)
            self.spin_x.setValue(selected[0].offset_x)

        self.update_bounding_boxes_layer()
        self.is_updating = False

        if hasattr(self.viewer, 'reset_view'):
            self.viewer.reset_view()

        info_lines = self.lbl_info.text().split("\n")
        base_info = info_lines[0] if info_lines else "Tiles loaded"
        self.lbl_info.setText(
            f"{base_info}\n"
            f"Coords: {os.path.basename(json_path)} ({matched_count}/{len(self.tiles)} aligned)"
        )

        QMessageBox.information(
            self, "Coordinates Loaded",
            f"Successfully applied aligned coordinates to {matched_count} of {len(self.tiles)} tile(s) from:\n"
            f"{json_path}"
        )
        print(f"Loaded aligned coordinates for {matched_count} of {len(self.tiles)} tiles from {json_path}")

    def save_aligned_coordinates(self):
        """Saves adjusted tile offsets and metadata to JSON."""
        if not self.tiles:
            return

        default_name = os.path.join(self.data_dir or "", "aligned_tile_offsets.json")
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Save Aligned Tile Coordinates", default_name, "JSON Files (*.json)"
        )

        if not save_path:
            return

        data = {
            "directory": self.data_dir,
            "grid": {
                "cols": self.spin_grid_cols.value() if hasattr(self, 'spin_grid_cols') else 1,
                "rows": self.spin_grid_rows.value() if hasattr(self, 'spin_grid_rows') else 1,
                "scan_order": self.combo_scan_order.currentText() if hasattr(self, 'combo_scan_order') else "Row-by-Row (Raster)",
                "col_shift_dx": self.spin_col_dx.value() if hasattr(self, 'spin_col_dx') else 0.0,
                "col_shift_dy": self.spin_col_dy.value() if hasattr(self, 'spin_col_dy') else 0.0,
                "row_shift_dx": self.spin_row_dx.value() if hasattr(self, 'spin_row_dx') else 0.0,
                "row_shift_dy": self.spin_row_dy.value() if hasattr(self, 'spin_row_dy') else 0.0,
            },
            "tiles": []
        }

        for tile in self.tiles:
            data["tiles"].append({
                "tile_name": tile.tile_name,
                "xml_path": tile.xml_path,
                "mrc_path": tile.mrc_path,
                "image_path": tile.image_path,
                "offset_y_px": tile.offset_y,
                "offset_x_px": tile.offset_x,
                "stage_x": tile.stage_x,
                "stage_y": tile.stage_y,
                "pixel_size_x": tile.pixel_size_x,
                "pixel_size_y": tile.pixel_size_y,
                "height": tile.height,
                "width": tile.width,
            })

        try:
            with open(save_path, 'w') as f:
                json.dump(data, f, indent=2)
            QMessageBox.information(self, "Save Successful", f"Saved tile coordinates metadata to:\n{save_path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Failed to save coordinates:\n{e}")


@contextlib.contextmanager
def suppress_c_stderr():
    """Temporarily suppresses low-level C library stderr output (e.g. Mesa driver probe messages)."""
    try:
        null_fd = os.open(os.devnull, os.O_RDWR)
        save_fd = os.dup(2)
        os.dup2(null_fd, 2)
        os.close(null_fd)
        try:
            yield
        finally:
            os.dup2(save_fd, 2)
            os.close(save_fd)
    except Exception:
        yield


def launch_napari_stitcher(data_dir=None, coords_file=None):
    """Launches Napari viewer with the Tile Stitcher dock widget."""
    with suppress_c_stderr():
        viewer = napari.Viewer(title="Napari MRC & TIFF Interactive Tile Stitcher")
        widget = TileStitcherWidget(viewer, data_dir=data_dir, coords_file=coords_file)
        viewer.window.add_dock_widget(widget, name="Tile Stitcher & Alignment Controls", area="right")
    napari.run()
    return viewer, widget


def main():
    parser = argparse.ArgumentParser(description="Napari MRC & TIFF Interactive Tile Stitcher & Alignment Tool")
    parser.add_argument(
        "directory", nargs="?",
        default=None,
        help="Path to directory containing MRC/TIFF tiles and XML metadata (or path to aligned coordinates JSON file)."
    )
    parser.add_argument(
        "--coords", "-c",
        default=None,
        help="Path to aligned tile coordinates JSON file to load."
    )
    args = parser.parse_args()

    data_dir = None
    coords_file = None

    if args.coords:
        exp_coords = os.path.expanduser(args.coords)
        if os.path.exists(exp_coords):
            coords_file = exp_coords
        else:
            print(f"Warning: Coordinates file does not exist: {exp_coords}", file=sys.stderr)

    if args.directory:
        expanded = os.path.expanduser(args.directory)
        if os.path.isfile(expanded) and expanded.lower().endswith(".json"):
            coords_file = expanded
        elif os.path.exists(expanded):
            data_dir = expanded
        else:
            print(f"Warning: Directory or file does not exist: {expanded}", file=sys.stderr)

    launch_napari_stitcher(data_dir=data_dir, coords_file=coords_file)


if __name__ == "__main__":
    main()
