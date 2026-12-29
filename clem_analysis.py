#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
clem_analysis.py

A standalone PyQt5 + Matplotlib GUI application for CLEM (Correlative Light and
Electron Microscopy) image registration, replicating the exact structure, workflow,
and function of the MATLAB script DL_CLEM_Analysis.m.

Non-Napari implementation.

Features:
- Dropdown File Selection per Row: Automatically scans fn_root directory for all image files
  (.tif, .tiff, .mrc, .rec, .map) and populates an interactive QComboBox dropdown for each image stage!
- Zoom-Preserving Side-by-Side cpselect Landmark Selector (PyCPSelectDialog):
  - Dual Matplotlib viewports: Left (Source Image) and Right (Target Image).
  - Independent Zoom & Pan sliders for Left and Right viewports.
  - Adding/selecting points PRESERVES current zoom & pan position on both images without resetting!
  - Interactive point pair clicking with matching numbered labels.
  - Fits Projective (Homography), Similarity, Affine, and Rigid spatial transformations.
- Workflow Modes matching MATLAB questdlg:
  - 'No': New registration setup. Select data folder fn_root and image files.
  - 'Some': Re-adjust specific registration pairs using saved transform_.mat files.
  - 'All': Load all saved transform_.mat files and preview compound registration overlays.
- Pair Verification ('This Good?'): Displays false-color overlay and prompts user to save transform_XY.mat.
- Compound Matrix Chaining: Sequentially applies transformation chain to placeholder/auxiliary images.
- Manual Fine-Tuning Shift (tx, ty): Interactive shift input dialog for fine adjustment.
- Fancy Overlay Visualization (fancy_overlay_v2): Turbo/Hot heatmap on grayscale EM background with alpha thresholding.
- 100% MATLAB Interoperability: Saves and loads transform_XY.mat files and images (.tif / .mrc).

Usage:
    python clem_analysis.py
"""

import os
import sys
import glob
import json
import re
import argparse
import numpy as np
import scipy.io as sio
import skimage.transform as st
import tifffile as tif
try:
    import mrcfile
    HAS_MRCFILE = True
except ImportError:
    HAS_MRCFILE = False

import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from qtpy.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QSpinBox, QDoubleSpinBox, QComboBox, QGroupBox, QFileDialog, QCheckBox, QMessageBox,
    QListWidget, QListWidgetItem, QTabWidget, QTableWidget, QTableWidgetItem, QHeaderView,
    QDialog, QSlider, QInputDialog, QLineEdit, QSplitter
)
from qtpy.QtCore import Qt


def load_image_file(file_path, min_percentile=0.5, max_percentile=99.5):
    """
    Loads image data from TIFF or MRC files into a 2D float32 numpy array,
    applying contrast range thresholding similar to load_image_data.m.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext in ['.mrc', '.rec', '.map']:
        if not HAS_MRCFILE:
            raise ImportError("mrcfile library is required to load MRC files.")
        with mrcfile.open(file_path, permissive=True) as mrc:
            raw_data = np.asarray(mrc.data, dtype=np.float32)
    else:
        raw_data = tif.imread(file_path).astype(np.float32)

    data = np.squeeze(raw_data)

    if data.ndim == 2:
        img2d = data
    elif data.ndim == 3:
        if data.shape[2] in [3, 4]:
            img2d = 0.299 * data[:, :, 0] + 0.587 * data[:, :, 1] + 0.114 * data[:, :, 2]
        elif data.shape[0] in [3, 4] and data.shape[1] > 10 and data.shape[2] > 10:
            img2d = 0.299 * data[0] + 0.587 * data[1] + 0.114 * data[2]
        else:
            img2d = np.mean(data, axis=0)
    elif data.ndim >= 4:
        img2d = np.mean(data, axis=tuple(range(data.ndim - 2)))
    else:
        img2d = data

    # Contrast thresholding
    low_b, high_b = np.percentile(img2d, (min_percentile, max_percentile))
    img2d = np.clip(img2d, low_b, high_b)

    min_val, max_val = img2d.min(), img2d.max()
    if max_val > min_val:
        img2d = (img2d - min_val) / (max_val - min_val)
    else:
        img2d = np.zeros_like(img2d)

    return img2d.astype(np.float32)


def load_image_raw(file_path):
    """
    Loads raw unnormalized image data from TIFF or MRC file, preserving original 
    intensity values, dimensions, and data type (squeezing multi-dim if needed).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext in ['.mrc', '.rec', '.map']:
        if not HAS_MRCFILE:
            raise ImportError("mrcfile library is required to load MRC files.")
        with mrcfile.open(file_path, permissive=True) as mrc:
            raw_data = np.asarray(mrc.data)
    else:
        raw_data = tif.imread(file_path)

    data = np.squeeze(raw_data)

    if data.ndim == 2:
        img2d = data
    elif data.ndim == 3:
        if data.shape[2] in [3, 4]:
            img2d = 0.299 * data[:, :, 0] + 0.587 * data[:, :, 1] + 0.114 * data[:, :, 2]
            img2d = img2d.astype(data.dtype)
        elif data.shape[0] in [3, 4] and data.shape[1] > 10 and data.shape[2] > 10:
            img2d = 0.299 * data[0] + 0.587 * data[1] + 0.114 * data[2]
            img2d = img2d.astype(data.dtype)
        else:
            img2d = np.mean(data, axis=0).astype(data.dtype)
    elif data.ndim >= 4:
        img2d = np.mean(data, axis=tuple(range(data.ndim - 2))).astype(data.dtype)
    else:
        img2d = data

    return img2d


def fit_spatial_transform(pts_src, pts_dst, model="affine", allow_reflection=True, force_reflection=None):
    """
    Fits spatial transformation from pts_src to pts_dst, with full support for reflections (axis flips).

    Parameters:
    - pts_src: (N, 2) array of source landmarks
    - pts_dst: (N, 2) array of destination landmarks
    - model: 'affine' (default), 'similar', 'projective', or 'rigid'
    - allow_reflection: If True, allows reflection (negative determinant) when it yields lower residual error
    - force_reflection: If True, forces reflection; if False, enforces non-reflective; if None, decides based on lowest MSE

    Returns:
    - A skimage.transform object (AffineTransform or ProjectiveTransform)
    """
    pts_src = np.asarray(pts_src, dtype=np.float64)
    pts_dst = np.asarray(pts_dst, dtype=np.float64)
    n, dim = pts_src.shape
    if n < 3:
        return None

    model_lower = str(model).lower()

    if "proj" in model_lower:
        tf = st.ProjectiveTransform()
        if tf.estimate(pts_src, pts_dst):
            return tf
        model_lower = "affine"

    if "aff" in model_lower:
        tf = st.AffineTransform()
        if tf.estimate(pts_src, pts_dst):
            det_val = np.linalg.det(tf.params[:2, :2])
            if force_reflection is False and det_val < 0:
                return fit_spatial_transform(pts_src, pts_dst, model="similar", allow_reflection=False, force_reflection=False)
            elif force_reflection is True and det_val > 0:
                return fit_spatial_transform(pts_src, pts_dst, model="similar", allow_reflection=True, force_reflection=True)
            return tf
        model_lower = "similar"

    # Generalized Umeyama algorithm supporting reflection for similarity / rigid
    src_mean = pts_src.mean(axis=0)
    dst_mean = pts_dst.mean(axis=0)
    src_c = pts_src - src_mean
    dst_c = pts_dst - dst_mean

    var_src = src_c.var(axis=0).sum()
    if var_src == 0:
        return None

    A = dst_c.T @ src_c / n
    U, S, Vt = np.linalg.svd(A)

    # 1. Direct similarity (strictly non-reflective, det(R) = +1)
    d_dir = np.ones(dim)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d_dir[-1] = -1.0
    R_dir = U @ np.diag(d_dir) @ Vt
    s_dir = 1.0 if "rigid" in model_lower else ((S @ d_dir) / var_src)
    T_dir = np.eye(dim + 1)
    T_dir[:dim, :dim] = s_dir * R_dir
    T_dir[:dim, dim] = dst_mean - s_dir * (R_dir @ src_mean)

    # 2. Reflective similarity (allows det(R) = -1 for unconstrained orthogonal fit)
    R_refl = U @ Vt
    s_refl = 1.0 if "rigid" in model_lower else (S.sum() / var_src)
    T_refl = np.eye(dim + 1)
    T_refl[:dim, :dim] = s_refl * R_refl
    T_refl[:dim, dim] = dst_mean - s_refl * (R_refl @ src_mean)

    if force_reflection is True:
        return st.AffineTransform(matrix=T_refl)
    elif force_reflection is False or not allow_reflection:
        return st.AffineTransform(matrix=T_dir)

    # Automatically compare residual MSE between direct and reflective similarity
    src_h = np.column_stack([pts_src, np.ones(n)])
    pred_dir = (T_dir @ src_h.T).T[:, :2]
    pred_refl = (T_refl @ src_h.T).T[:, :2]
    mse_dir = np.mean(np.sum((pred_dir - pts_dst)**2, axis=1))
    mse_refl = np.mean(np.sum((pred_refl - pts_dst)**2, axis=1))

    if mse_refl < mse_dir:
        return st.AffineTransform(matrix=T_refl)
    else:
        return st.AffineTransform(matrix=T_dir)


def load_transform_matrix_from_mat(mat_path, src_idx=None, dst_idx=None, default_model="affine"):
    """
    Loads a 3x3 Python-convention spatial transform matrix from a MATLAB transform_.mat file.
    Supports:
    1. Direct t_concord* struct/dict containing a 3x3 matrix 'T' (transposed from MATLAB convention).
    2. Direct 3x3 matrix stored under 'T' or 'M'.
    3. Control point pairs (pts_XYX / pts_XYY), fitted using fit_spatial_transform (default: affine).

    Returns:
    - (M_python, info_str) on success, where M_python is a (3, 3) float64 numpy array.
    - (None, error_msg) on failure.
    """
    if not mat_path or not os.path.exists(mat_path):
        return None, f"File not found: {mat_path}"

    try:
        mat = sio.loadmat(mat_path)
    except Exception as e:
        return None, f"Failed to read .mat file: {e}"

    str_keys = [k for k in mat.keys() if isinstance(k, str) and not k.startswith('__')]

    # 1. Try direct t_concord* key
    key_t_list = [k for k in str_keys if k.startswith('t_concord')]
    for key_t in key_t_list:
        val = mat[key_t]
        try:
            if isinstance(val, dict) and 'T' in val:
                T_raw = val['T']
            elif hasattr(val, 'dtype') and val.dtype.names and 'T' in val.dtype.names:
                T_raw = val['T'][0, 0]
            else:
                T_raw = val
            T_matlab = np.asarray(T_raw, dtype=np.float64)
            if T_matlab.shape == (3, 3):
                return T_matlab.T, f"Loaded matrix from '{key_t}'"
        except Exception:
            continue

    # 1b. Try direct 3x3 matrix under 'T' or 'M'
    for direct_key in ('T', 'M', 'tform', 'transform'):
        if direct_key in mat:
            val = mat[direct_key]
            try:
                if hasattr(val, 'dtype') and val.dtype.names and 'T' in val.dtype.names:
                    T_raw = val['T'][0, 0]
                else:
                    T_raw = val
                T_arr = np.asarray(T_raw, dtype=np.float64)
                if T_arr.shape == (3, 3):
                    T_python = T_arr.T if direct_key != 'M' else T_arr
                    return T_python, f"Loaded matrix from '{direct_key}'"
            except Exception:
                continue

    # 2. Fallback: Fit from MATLAB control points (pts_XYX and pts_XYY)
    pts_keys = [k for k in str_keys if k.startswith('pts')]
    key_src = None
    key_dst = None

    if src_idx is not None and dst_idx is not None:
        src_matches = [k for k in pts_keys if k.endswith(str(src_idx))]
        dst_matches = [k for k in pts_keys if k.endswith(str(dst_idx))]
        if src_matches and dst_matches:
            key_src, key_dst = src_matches[0], dst_matches[0]

    if key_src is None or key_dst is None:
        # Auto-detect pts_{s}{d}{s} and pts_{s}{d}{d} pairs
        parsed = {}
        for k in pts_keys:
            m = re.match(r"^pts_(\d)(\d)(\d)$", k)
            if m:
                s_k, d_k, which_k = m.group(1), m.group(2), m.group(3)
                parsed.setdefault((s_k, d_k), {})[which_k] = k
        for (s_k, d_k), mapping in parsed.items():
            if s_k in mapping and d_k in mapping:
                key_src, key_dst = mapping[s_k], mapping[d_k]
                break

    if (key_src is None or key_dst is None) and len(pts_keys) >= 2:
        valid_pts = []
        for k in sorted(pts_keys):
            arr = np.asarray(mat[k])
            if arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] >= 3:
                valid_pts.append(k)
        if len(valid_pts) >= 2:
            key_src, key_dst = valid_pts[0], valid_pts[1]

    if key_src and key_dst:
        pts_src = np.asarray(mat[key_src], dtype=np.float64)
        pts_dst = np.asarray(mat[key_dst], dtype=np.float64)
        if pts_src.ndim == 2 and pts_dst.ndim == 2 and len(pts_src) >= 3 and len(pts_src) == len(pts_dst):
            tf = fit_spatial_transform(pts_src, pts_dst, model=default_model, allow_reflection=True)
            if tf is not None:
                return tf.params, f"Fitted {default_model} transform from {len(pts_src)} control points ({key_src} ➔ {key_dst})"

    return None, f"No valid 3x3 transform matrix or control point pairs found in {os.path.basename(mat_path)} (keys: {str_keys})"


class PyCPSelectDialog(QDialog):
    """
    Side-by-Side Control Point Selection Dialog replicating MATLAB's cpselect interface.
    Features dual independent Matplotlib viewports with zoom preservation when marking points.
    """

    def __init__(self, parent, src_img, dst_img, src_name="Source", dst_name="Target", init_pts_src=None, init_pts_dst=None):
        super().__init__(parent)
        self.setWindowTitle(f"Control Point Selection (cpselect): {src_name} ➔ {dst_name}")
        self.resize(1200, 700)

        self.src_img = src_img
        self.dst_img = dst_img
        self.src_name = src_name
        self.dst_name = dst_name

        # Landmark points: lists of (x, y) tuples
        self.pts_src = list(init_pts_src) if init_pts_src is not None else []
        self.pts_dst = list(init_pts_dst) if init_pts_dst is not None else []

        self.left_artists = []
        self.right_artists = []

        self.init_ui()
        self.initial_plot_images()

    def init_ui(self):
        """Constructs the side-by-side PyQt + Matplotlib UI layout."""
        layout = QVBoxLayout(self)

        lbl_inst = QLabel(
            f"<b>Landmark Point Selection (cpselect)</b><br>"
            f"Click on the Left Image ({self.src_name}) and Right Image ({self.dst_name}) to add matching landmark point pairs.<br>"
            f"Points are paired in 1-to-1 order. Use the independent zoom sliders or Matplotlib toolbar to zoom in. <b>Zoom levels are strictly preserved when clicking!</b>"
        )
        lbl_inst.setWordWrap(True)
        layout.addWidget(lbl_inst)

        h_main = QHBoxLayout()

        # --- Left Viewport (Source Image) ---
        v_left = QVBoxLayout()
        grp_left = QGroupBox(f"Left Viewport: {self.src_name}")
        layout_grp_left = QVBoxLayout(grp_left)

        self.fig_left = Figure(figsize=(5, 5))
        self.canvas_left = FigureCanvasQTAgg(self.fig_left)
        self.toolbar_left = NavigationToolbar2QT(self.canvas_left, self)
        layout_grp_left.addWidget(self.toolbar_left)
        layout_grp_left.addWidget(self.canvas_left)

        h_zoom_left = QHBoxLayout()
        h_zoom_left.addWidget(QLabel("Zoom Left:"))
        self.slider_zoom_left = QSlider(Qt.Horizontal)
        self.slider_zoom_left.setRange(10, 500)
        self.slider_zoom_left.setValue(100)
        self.slider_zoom_left.valueChanged.connect(self.on_zoom_left_changed)
        h_zoom_left.addWidget(self.slider_zoom_left)
        layout_grp_left.addLayout(h_zoom_left)

        v_left.addWidget(grp_left)
        h_main.addLayout(v_left, stretch=1)

        # --- Right Viewport (Target Image) ---
        v_right = QVBoxLayout()
        grp_right = QGroupBox(f"Right Viewport: {self.dst_name}")
        layout_grp_right = QVBoxLayout(grp_right)

        self.fig_right = Figure(figsize=(5, 5))
        self.canvas_right = FigureCanvasQTAgg(self.fig_right)
        self.toolbar_right = NavigationToolbar2QT(self.canvas_right, self)
        layout_grp_right.addWidget(self.toolbar_right)
        layout_grp_right.addWidget(self.canvas_right)

        h_zoom_right = QHBoxLayout()
        h_zoom_right.addWidget(QLabel("Zoom Right:"))
        self.slider_zoom_right = QSlider(Qt.Horizontal)
        self.slider_zoom_right.setRange(10, 500)
        self.slider_zoom_right.setValue(100)
        self.slider_zoom_right.valueChanged.connect(self.on_zoom_right_changed)
        h_zoom_right.addWidget(self.slider_zoom_right)
        layout_grp_right.addLayout(h_zoom_right)

        v_right.addWidget(grp_right)
        h_main.addLayout(v_right, stretch=1)

        layout.addLayout(h_main, stretch=1)

        # Controls & Buttons Footer
        h_controls = QHBoxLayout()

        self.chk_predictive = QCheckBox("🔮 Predict Target Landmark Position")
        self.chk_predictive.setChecked(True)
        self.chk_predictive.setStyleSheet("font-weight: bold; color: #1565c0;")
        self.chk_predictive.setToolTip("When checked, adding a point in the Left image automatically predicts its target location in the Right image using previous points!")
        h_controls.addWidget(self.chk_predictive)

        self.lbl_status = QLabel("Points: Left=0, Right=0")
        self.lbl_status.setStyleSheet("font-weight: bold; color: #1976d2;")
        h_controls.addWidget(self.lbl_status)

        btn_undo = QPushButton("↺ Remove Last Point Pair")
        btn_undo.clicked.connect(self.remove_last_point)
        h_controls.addWidget(btn_undo)

        btn_clear = QPushButton("🗑️ Clear All Points")
        btn_clear.clicked.connect(self.clear_all_points)
        h_controls.addWidget(btn_clear)

        btn_done = QPushButton("✓ Done / Save Points")
        btn_done.setStyleSheet("font-weight: bold; background-color: #2e7d32; color: white; padding: 6px;")
        btn_done.clicked.connect(self.accept)
        h_controls.addWidget(btn_done)

        layout.addLayout(h_controls)

        self.canvas_left.mpl_connect('button_press_event', self.on_left_click)
        self.canvas_right.mpl_connect('button_press_event', self.on_right_click)

    def initial_plot_images(self):
        """Initial rendering of Source and Target images."""
        self.fig_left.clear()
        self.ax_left = self.fig_left.add_subplot(111)
        self.ax_left.imshow(self.src_img, cmap='gray', origin='upper')
        self.ax_left.set_title(f"Source: {self.src_name}", fontsize=10)
        self.ax_left.axis('off')

        self.fig_right.clear()
        self.ax_right = self.fig_right.add_subplot(111)
        self.ax_right.imshow(self.dst_img, cmap='gray', origin='upper')
        self.ax_right.set_title(f"Target: {self.dst_name}", fontsize=10)
        self.ax_right.axis('off')

        self.update_point_plots()

    def update_point_plots(self):
        """Updates landmark point markers on both viewports while strictly preserving current zoom & pan limits."""
        has_left = hasattr(self, 'ax_left') and self.ax_left is not None
        has_right = hasattr(self, 'ax_right') and self.ax_right is not None

        xlim_left = self.ax_left.get_xlim() if has_left else None
        ylim_left = self.ax_left.get_ylim() if has_left else None
        xlim_right = self.ax_right.get_xlim() if has_right else None
        ylim_right = self.ax_right.get_ylim() if has_right else None

        for artist in self.left_artists:
            try:
                artist.remove()
            except Exception:
                pass
        self.left_artists = []

        for artist in self.right_artists:
            try:
                artist.remove()
            except Exception:
                pass
        self.right_artists = []

        for idx, (x, y) in enumerate(self.pts_src):
            p_line = self.ax_left.plot(x, y, 'ro', markersize=6)[0]
            p_text = self.ax_left.text(x + 5, y - 5, str(idx + 1), color='cyan', fontsize=11, fontweight='bold')
            self.left_artists.extend([p_line, p_text])

        if xlim_left is not None and ylim_left is not None:
            self.ax_left.set_xlim(xlim_left)
            self.ax_left.set_ylim(ylim_left)

        self.canvas_left.draw_idle()

        for idx, (x, y) in enumerate(self.pts_dst):
            color = 'yellow'
            # Highlight predicted last point if auto-placed
            if getattr(self, 'last_predicted', False) and idx == len(self.pts_dst) - 1:
                color = '#ff9100'  # Bright Orange for predicted point

            p_line = self.ax_right.plot(x, y, 'o', color=color, markersize=7)[0]
            label_str = f"{idx + 1} (pred)" if (getattr(self, 'last_predicted', False) and idx == len(self.pts_dst) - 1) else str(idx + 1)
            p_text = self.ax_right.text(x + 5, y - 5, label_str, color=color, fontsize=11, fontweight='bold')
            self.right_artists.extend([p_line, p_text])

        if xlim_right is not None and ylim_right is not None:
            self.ax_right.set_xlim(xlim_right)
            self.ax_right.set_ylim(ylim_right)

        self.canvas_right.draw_idle()

        status_str = f"Points: Left={len(self.pts_src)}, Right={len(self.pts_dst)}"
        if len(self.pts_src) >= 3 and len(self.pts_src) == len(self.pts_dst):
            try:
                tf_check = fit_spatial_transform(self.pts_src, self.pts_dst, model="affine", allow_reflection=True)
                if tf_check is not None and np.linalg.det(tf_check.params[:2, :2]) < 0:
                    status_str += " | 🪞 Flip/Reflection Detected"
            except Exception:
                pass
        if getattr(self, 'last_predicted', False) and len(self.pts_dst) > 0:
            status_str += f" | 🔮 Point #{len(self.pts_dst)} Auto-Predicted (Click Right Image to refine)"
        self.lbl_status.setText(status_str)

    def predict_target_point(self, x_src, y_src, k):
        """Predicts target landmark coordinates (pred_x, pred_y) based on previous k point pairs."""
        src_arr = np.array(self.pts_src[:k])
        dst_arr = np.array(self.pts_dst[:k])

        if k == 1:
            # 1 pair: Pure translation vector
            dx = dst_arr[0, 0] - src_arr[0, 0]
            dy = dst_arr[0, 1] - src_arr[0, 1]
            return (x_src + dx, y_src + dy)
        elif k == 2:
            # 2 pairs: Similarity transform (Scale + Rotation + Translation)
            try:
                tf = st.SimilarityTransform()
                if tf.estimate(src_arr, dst_arr):
                    pred = tf(np.array([[x_src, y_src]]))[0]
                    return (float(pred[0]), float(pred[1]))
            except Exception:
                pass
            dx = np.mean(dst_arr[:, 0] - src_arr[:, 0])
            dy = np.mean(dst_arr[:, 1] - src_arr[:, 1])
            return (x_src + dx, y_src + dy)
        else:
            # k >= 3 pairs: Affine transform (default; handles reflections)
            try:
                tf = st.AffineTransform()
                if tf.estimate(src_arr, dst_arr):
                    pred = tf(np.array([[x_src, y_src]]))[0]
                    return (float(pred[0]), float(pred[1]))
            except Exception:
                pass
            try:
                tf = fit_spatial_transform(src_arr, dst_arr, model="affine", allow_reflection=True)
                if tf is not None:
                    pred = tf(np.array([[x_src, y_src]]))[0]
                    return (float(pred[0]), float(pred[1]))
            except Exception:
                pass
            dx = np.mean(dst_arr[:, 0] - src_arr[:, 0])
            dy = np.mean(dst_arr[:, 1] - src_arr[:, 1])
            return (x_src + dx, y_src + dy)

    def on_left_click(self, event):
        """Callback when mouse is clicked on Left Viewport."""
        if event.inaxes != self.ax_left or event.xdata is None or event.ydata is None:
            return
        if self.toolbar_left.mode != '':
            return

        x, y = event.xdata, event.ydata
        self.pts_src.append((x, y))

        # Check if predictive landmark mode is enabled
        if hasattr(self, 'chk_predictive') and self.chk_predictive.isChecked():
            k = len(self.pts_dst)
            if k >= 1 and len(self.pts_src) == k + 1:
                pred_x, pred_y = self.predict_target_point(x, y, k)
                self.pts_dst.append((pred_x, pred_y))
                self.last_predicted = True
            else:
                self.last_predicted = False
        else:
            self.last_predicted = False

        self.update_point_plots()

    def on_right_click(self, event):
        """Callback when mouse is clicked on Right Viewport."""
        if event.inaxes != self.ax_right or event.xdata is None or event.ydata is None:
            return
        if self.toolbar_right.mode != '':
            return

        x, y = event.xdata, event.ydata

        # If last point was auto-predicted, user click refines/overwrites it
        if getattr(self, 'last_predicted', False) and len(self.pts_dst) == len(self.pts_src) and len(self.pts_dst) > 0:
            self.pts_dst[-1] = (x, y)
            self.last_predicted = False
        elif len(self.pts_dst) < len(self.pts_src):
            self.pts_dst.append((x, y))
            self.last_predicted = False
        elif len(self.pts_dst) == len(self.pts_src) and len(self.pts_dst) > 0:
            self.pts_dst[-1] = (x, y)
            self.last_predicted = False

        self.update_point_plots()

    def on_zoom_left_changed(self, val):
        """Callback for independent Left Zoom slider."""
        factor = val / 100.0
        h, w = self.src_img.shape
        cx, cy = w / 2.0, h / 2.0
        hw, hh = (w / 2.0) / factor, (h / 2.0) / factor

        self.ax_left.set_xlim(cx - hw, cx + hw)
        self.ax_left.set_ylim(cy + hh, cy - hh)
        self.canvas_left.draw_idle()

    def on_zoom_right_changed(self, val):
        """Callback for independent Right Zoom slider."""
        factor = val / 100.0
        h, w = self.dst_img.shape
        cx, cy = w / 2.0, h / 2.0
        hw, hh = (w / 2.0) / factor, (h / 2.0) / factor

        self.ax_right.set_xlim(cx - hw, cx + hw)
        self.ax_right.set_ylim(cy + hh, cy - hh)
        self.canvas_right.draw_idle()

    def remove_last_point(self):
        """Removes the last marked point pair."""
        if len(self.pts_src) > len(self.pts_dst):
            self.pts_src.pop()
        elif len(self.pts_dst) > len(self.pts_src):
            self.pts_dst.pop()
        elif self.pts_src and self.pts_dst:
            self.pts_src.pop()
            self.pts_dst.pop()
        self.update_point_plots()

    def clear_all_points(self):
        """Clears all marked points."""
        self.pts_src = []
        self.pts_dst = []
        self.update_point_plots()

    def get_points(self):
        """Returns point arrays (N, 2) in (x, y) coordinates."""
        return np.array(self.pts_src), np.array(self.pts_dst)


class PairVerificationDialog(QDialog):
    """'This Good?' Dialog displaying false-color overlay with interactive model/flip controls and prompting user approval."""

    def __init__(self, parent, warped_img=None, target_img=None, pair_name="Pair Registration",
                 src_img=None, pts_src=None, pts_dst=None, default_model="affine", tf=None,
                 warped_src=None, **kwargs):
        super().__init__(parent)
        self.setWindowTitle(f"Registration Verification: {pair_name}")
        self.resize(850, 750)

        self.src_img = src_img
        self.target_img = target_img
        self.pts_src = np.asarray(pts_src, dtype=np.float64) if pts_src is not None else None
        self.pts_dst = np.asarray(pts_dst, dtype=np.float64) if pts_dst is not None else None
        self.default_model = default_model
        self.tf = tf
        self.pair_name = pair_name

        if warped_img is not None:
            self.warped_img = warped_img
        elif warped_src is not None:
            self.warped_img = warped_src
        elif self.src_img is not None and self.target_img is not None and self.tf is not None:
            self.warped_img = st.warp(self.src_img, self.tf.inverse, output_shape=self.target_img.shape, order=0, preserve_range=True)
        else:
            self.warped_img = np.zeros_like(self.target_img) if self.target_img is not None else np.zeros((100, 100))

        self.init_ui()

    def init_ui(self):
        """Constructs false-color overlay layout with optional transform controls."""
        layout = QVBoxLayout(self)

        lbl = QLabel(f"<b>Verification Overlay for {self.pair_name}</b><br>Green = Target Image, Magenta = Warped Source Image")
        layout.addWidget(lbl)

        has_points = self.pts_src is not None and self.pts_dst is not None and len(self.pts_src) >= 3

        if has_points:
            grp_model = QGroupBox("Spatial Transformation Model & Flip Controls")
            h_model = QHBoxLayout(grp_model)

            h_model.addWidget(QLabel("Transform Model:"))
            self.combo_model = QComboBox()
            self.combo_model.addItems([
                "Affine (Allows Flip, Scale & Shear)",
                "Similarity (Allow Flip / Reflection)",
                "Projective (Homography)",
                "Similarity (Strict Non-Reflective)"
            ])

            def_str = str(self.default_model).lower()
            if "proj" in def_str:
                self.combo_model.setCurrentIndex(2)
            elif "sim" in def_str:
                self.combo_model.setCurrentIndex(1)
            else:
                self.combo_model.setCurrentIndex(0)

            h_model.addWidget(self.combo_model)

            is_flipped = False
            if self.tf is not None:
                try:
                    is_flipped = bool(np.linalg.det(self.tf.params[:2, :2]) < 0)
                except Exception:
                    pass

            self.chk_flip = QCheckBox("🪞 Reflect / Flip Axis")
            self.chk_flip.setChecked(is_flipped)
            self.chk_flip.setToolTip("Toggle image reflection / axis inversion")
            h_model.addWidget(self.chk_flip)

            self.lbl_metrics = QLabel()
            self.lbl_metrics.setStyleSheet("font-weight: bold; color: #1565c0; padding-left: 10px;")
            h_model.addWidget(self.lbl_metrics)
            h_model.addStretch()

            layout.addWidget(grp_model)

            self.combo_model.currentIndexChanged.connect(self.on_model_changed)
            self.chk_flip.toggled.connect(self.on_flip_toggled)

        self.fig = Figure(figsize=(7, 7))
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        self.ax = self.fig.add_subplot(111)
        self.rgb = np.zeros((*self.target_img.shape, 3), dtype=np.float32)
        self.rgb[:, :, 0] = self.warped_img  # Red -> Magenta
        self.rgb[:, :, 1] = self.target_img  # Green
        self.rgb[:, :, 2] = self.warped_img  # Blue

        self.im_artist = self.ax.imshow(self.rgb, origin='upper')
        self.ax.set_title(self.pair_name, fontsize=11)
        self.ax.axis('off')

        if has_points:
            self.update_metrics_label()

        self.canvas.draw()

        h_btn = QHBoxLayout()
        btn_yes = QPushButton("✓ Yes (Accept & Save Transform)")
        btn_yes.setStyleSheet("font-weight: bold; background-color: #2e7d32; color: white; padding: 8px;")
        btn_yes.clicked.connect(self.accept)
        h_btn.addWidget(btn_yes)

        btn_no = QPushButton("✕ No (Retry Point Selection)")
        btn_no.setStyleSheet("background-color: #c62828; color: white; padding: 8px;")
        btn_no.clicked.connect(self.reject)
        h_btn.addWidget(btn_no)

        layout.addLayout(h_btn)

    def update_metrics_label(self):
        """Updates the status and RMS readout."""
        if not hasattr(self, 'lbl_metrics') or self.tf is None or self.pts_src is None or self.pts_dst is None:
            return
        try:
            res = self.tf(self.pts_src) - self.pts_dst
            rms = float(np.sqrt(np.mean(np.sum(res**2, axis=1))))
            det_val = float(np.linalg.det(self.tf.params[:2, :2]))
            flipped = det_val < 0
            tag = "(🪞 Flipped)" if flipped else "(Direct)"
            self.lbl_metrics.setText(f"RMS: {rms:.2f} px | Det: {det_val:.2f} {tag}")
        except Exception:
            pass

    def recompute_transform(self, force_refl=None):
        """Re-fits transform and re-renders overlay image."""
        if self.src_img is None or self.pts_src is None or len(self.pts_src) < 3:
            return

        idx = self.combo_model.currentIndex()
        if idx == 0:
            model = "affine"
            allow_refl = True
        elif idx == 1:
            model = "similar"
            allow_refl = True
        elif idx == 2:
            model = "projective"
            allow_refl = True
        else:
            model = "similar"
            allow_refl = False

        if force_refl is None and hasattr(self, 'chk_flip'):
            force_refl = self.chk_flip.isChecked() if idx != 3 else False

        new_tf = fit_spatial_transform(self.pts_src, self.pts_dst, model=model,
                                      allow_reflection=allow_refl, force_reflection=force_refl)
        if new_tf is None:
            return

        self.tf = new_tf
        det_val = float(np.linalg.det(self.tf.params[:2, :2]))
        flipped = bool(det_val < 0)

        if hasattr(self, 'chk_flip'):
            self.chk_flip.blockSignals(True)
            self.chk_flip.setChecked(flipped)
            self.chk_flip.blockSignals(False)

        self.update_metrics_label()

        self.warped_img = st.warp(self.src_img, self.tf.inverse, output_shape=self.target_img.shape, order=0, preserve_range=True)
        self.rgb[:, :, 0] = self.warped_img
        self.rgb[:, :, 1] = self.target_img
        self.rgb[:, :, 2] = self.warped_img
        self.im_artist.set_data(self.rgb)
        self.canvas.draw_idle()

    def on_model_changed(self):
        """Callback when user selects a different transformation model."""
        if self.combo_model.currentIndex() == 3:
            if hasattr(self, 'chk_flip'):
                self.chk_flip.blockSignals(True)
                self.chk_flip.setChecked(False)
                self.chk_flip.blockSignals(False)
            self.recompute_transform(force_refl=False)
        else:
            self.recompute_transform()

    def on_flip_toggled(self, checked):
        """Callback when user toggles the Reflect/Flip Axis checkbox."""
        if checked and self.combo_model.currentIndex() == 3:
            self.combo_model.setCurrentIndex(1)
        self.recompute_transform(force_refl=checked)

    def get_transform(self):
        """Returns the accepted transformation object."""
        return self.tf


class CLEMAnalysisApp(QMainWindow):
    """
    Main Application replicating the full structure and workflow of DL_CLEM_Analysis.m.
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("CLEM Multi-Mag Image Registration Analysis (DL_CLEM_Analysis.m)")
        self.resize(1150, 780)

        self.fn_root = ""
        self.available_files = []  # List of image basenames found in fn_root
        self.image_names = []  # List of file basenames
        self.images = []       # Loaded image arrays
        self.pair_transforms = {}
        self.imported_mat_path = ""
        self.imported_mat_matrix = None
        self.last_browse_dir = ""

        self.init_ui()

    def init_ui(self):
        """Constructs main application window."""
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # --- Section 1: Boundary Condition (Matching MATLAB questdlg) ---
        grp_mode = QGroupBox("1. Boundary Condition (Matching MATLAB questdlg)")
        layout_mode = QVBoxLayout(grp_mode)

        h_mode = QHBoxLayout()
        h_mode.addWidget(QLabel("Use Previous Results:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["No (First time / New dataset)", "Some (Re-adjust specific pair transforms)", "All (Load all previous transform_.mat files)"])
        h_mode.addWidget(self.combo_mode)
        layout_mode.addLayout(h_mode)

        layout.addWidget(grp_mode)

        # --- Section 2: Data Root Directory & Dropdown File List ---
        grp_files = QGroupBox("2. Image Dataset Files & Number of Images to Register")
        layout_files = QVBoxLayout(grp_files)

        h_num = QHBoxLayout()
        h_num.addWidget(QLabel("<b>Number of Images to Register (N):</b>"))
        self.spin_num_images = QSpinBox()
        self.spin_num_images.setRange(2, 20)
        self.spin_num_images.setValue(6)
        self.spin_num_images.valueChanged.connect(self.on_num_images_changed)
        h_num.addWidget(self.spin_num_images)
        h_num.addStretch()
        layout_files.addLayout(h_num)

        h_root = QHBoxLayout()
        h_root.addWidget(QLabel("Data Root Directory (fn_root):"))
        self.txt_root = QLineEdit()
        self.txt_root.editingFinished.connect(self.on_fn_root_changed)
        h_root.addWidget(self.txt_root)

        btn_root = QPushButton("📁 Browse Folder...")
        btn_root.clicked.connect(self.browse_root)
        h_root.addWidget(btn_root)
        layout_files.addLayout(h_root)

        # Table of images matching image_0_fn to image_N_fn with QComboBox & File Path per row
        self.tbl_images = QTableWidget()
        self.tbl_images.setColumnCount(5)
        self.tbl_images.setHorizontalHeaderLabels([
            "Index & Variable", "Role / Description", "Select File (Dropdown)", "File Path", "Browse"
        ])
        self.tbl_images.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_images.horizontalHeader().setSectionResizeMode(1, QHeaderView.Interactive)
        self.tbl_images.horizontalHeader().setSectionResizeMode(2, QHeaderView.Interactive)
        self.tbl_images.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.tbl_images.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        layout_files.addWidget(self.tbl_images)

        self.init_default_image_table()

        layout.addWidget(grp_files)

        # --- Section 3: Execution Controls ---
        grp_exec = QGroupBox("3. Run Registration Pipeline")
        layout_exec = QVBoxLayout(grp_exec)

        btn_run = QPushButton("🚀 Run Registration Pipeline (DL_CLEM_Analysis Workflow)")
        btn_run.setStyleSheet("font-weight: bold; background-color: #1976d2; color: white; padding: 10px; font-size: 13px;")
        btn_run.clicked.connect(self.run_pipeline)
        layout_exec.addWidget(btn_run)

        layout.addWidget(grp_exec)

        # --- Section 4: Custom Image Warper & Overlay Visualizer ---
        grp_custom = QGroupBox("4. Custom Image Warper & Overlay Visualizer (e.g. _635nm.tif ➔ searchmap.tif)")
        layout_custom = QVBoxLayout(grp_custom)

        # Source Image Row
        h_csrc = QHBoxLayout()
        h_csrc.addWidget(QLabel("Source Image to Warp (e.g. *_635nm.tif):"))
        self.combo_custom_src = QComboBox()
        self.combo_custom_src.addItem("(Select source image from fn_root...)")
        h_csrc.addWidget(self.combo_custom_src)

        btn_browse_csrc = QPushButton("Browse...")
        btn_browse_csrc.clicked.connect(self.browse_custom_src)
        h_csrc.addWidget(btn_browse_csrc)
        layout_custom.addLayout(h_csrc)

        # Target Background Image Row
        h_ctgt = QHBoxLayout()
        h_ctgt.addWidget(QLabel("Target Background Image (e.g. searchmap.tif):"))
        self.combo_custom_target = QComboBox()
        self.combo_custom_target.addItem("(Select target background image from fn_root...)")
        h_ctgt.addWidget(self.combo_custom_target)

        btn_browse_ctgt = QPushButton("Browse...")
        btn_browse_ctgt.clicked.connect(self.browse_custom_target)
        h_ctgt.addWidget(btn_browse_ctgt)
        layout_custom.addLayout(h_ctgt)

        # Imported transform_.mat File Row
        h_cmat = QHBoxLayout()
        h_cmat.addWidget(QLabel("Imported Transform (.mat):"))
        self.txt_imported_mat = QLineEdit()
        self.txt_imported_mat.setPlaceholderText("No transform_.mat imported (click 'Import transform_.mat...' to load)")
        self.txt_imported_mat.editingFinished.connect(self.on_imported_mat_path_edited)
        h_cmat.addWidget(self.txt_imported_mat)

        btn_import_mat = QPushButton("📂 Import transform_.mat...")
        btn_import_mat.setStyleSheet("font-weight: bold; background-color: #00695c; color: white; padding: 4px 8px;")
        btn_import_mat.clicked.connect(self.import_custom_mat_transform)
        h_cmat.addWidget(btn_import_mat)

        self.chk_invert_imported_mat = QCheckBox("Invert")
        self.chk_invert_imported_mat.setToolTip("Apply the inverse of the imported .mat transformation (target ➔ source)")
        h_cmat.addWidget(self.chk_invert_imported_mat)

        btn_clear_mat = QPushButton("✕ Clear")
        btn_clear_mat.clicked.connect(self.clear_imported_mat_transform)
        h_cmat.addWidget(btn_clear_mat)
        layout_custom.addLayout(h_cmat)

        # Transformation Chain & Shift Row
        h_ctf = QHBoxLayout()
        h_ctf.addWidget(QLabel("Transformation Chain:"))
        self.combo_custom_transform = QComboBox()
        self.combo_custom_transform.addItems([
            "Full Compound Chain (LM ➔ High EM: 2➔3➔4➔5)",
            "Compound [2-5] (LM ➔ High EM: 2➔3➔4➔5)",
            "Compound [2-4] (LM ➔ SearchMap: 2➔3➔4)",
            "Compound [3-5] (Low EM ➔ High EM: 3➔4➔5)",
            "Pair [4-5] (SearchMap ➔ High EM)",
            "Pair [3-4] (Low EM ➔ SearchMap)",
            "Pair [2-3] (LM ➔ Low EM)",
            "Pair [1-2] (Image 1 ➔ LM Image 2)",
            "Imported .mat File",
            "None (No transformation applied)"
        ])
        h_ctf.addWidget(self.combo_custom_transform)

        h_ctf.addWidget(QLabel("X Shift (px):"))
        self.spin_custom_tx = QDoubleSpinBox()
        self.spin_custom_tx.setRange(-5000.0, 5000.0)
        h_ctf.addWidget(self.spin_custom_tx)

        h_ctf.addWidget(QLabel("Y Shift (px):"))
        self.spin_custom_ty = QDoubleSpinBox()
        self.spin_custom_ty.setRange(-5000.0, 5000.0)
        h_ctf.addWidget(self.spin_custom_ty)

        layout_custom.addLayout(h_ctf)

        # Mat File Export Index Row
        h_cidx = QHBoxLayout()
        h_cidx.addWidget(QLabel("<b>Transform Export Pair Indices:</b>"))
        h_cidx.addWidget(QLabel("Source Index [S]:"))
        self.spin_custom_src_idx = QSpinBox()
        self.spin_custom_src_idx.setRange(0, 20)
        self.spin_custom_src_idx.setValue(2)
        h_cidx.addWidget(self.spin_custom_src_idx)

        h_cidx.addWidget(QLabel("Target Index [D]:"))
        self.spin_custom_dst_idx = QSpinBox()
        self.spin_custom_dst_idx.setRange(0, 20)
        self.spin_custom_dst_idx.setValue(5)
        h_cidx.addWidget(self.spin_custom_dst_idx)

        self.lbl_mat_name = QLabel("<b>Target File: transform_25.mat</b>")
        self.lbl_mat_name.setStyleSheet("color: #1565c0; font-family: monospace;")
        h_cidx.addWidget(self.lbl_mat_name)
        h_cidx.addStretch()
        layout_custom.addLayout(h_cidx)

        self.spin_custom_src_idx.valueChanged.connect(self.update_mat_filename_label)
        self.spin_custom_dst_idx.valueChanged.connect(self.update_mat_filename_label)
        self.combo_custom_transform.currentIndexChanged.connect(self.on_custom_transform_changed)

        # Visualization & Buttons Row
        h_cvis = QHBoxLayout()
        h_cvis.addWidget(QLabel("Overlay Colormap:"))
        self.combo_custom_cmap = QComboBox()
        self.combo_custom_cmap.addItems(["turbo", "magenta", "green", "red", "hot", "viridis"])
        h_cvis.addWidget(self.combo_custom_cmap)

        h_cvis.addWidget(QLabel("Opacity:"))
        self.slider_custom_alpha = QSlider(Qt.Horizontal)
        self.slider_custom_alpha.setRange(0, 100)
        self.slider_custom_alpha.setValue(45)
        h_cvis.addWidget(self.slider_custom_alpha)

        h_cvis.addWidget(QLabel("Interpolation:"))
        self.combo_custom_interp = QComboBox()
        self.combo_custom_interp.addItems([
            "Nearest (No blur / Exact pixel values)",
            "Bilinear (Smooth / order=1)",
            "Bicubic (order=3)"
        ])
        h_cvis.addWidget(self.combo_custom_interp)

        btn_preview_custom = QPushButton("🎨 Preview Custom Overlay Window")
        btn_preview_custom.setStyleSheet("font-weight: bold; background-color: #2e7d32; color: white; padding: 6px;")
        btn_preview_custom.clicked.connect(self.preview_custom_overlay)
        h_cvis.addWidget(btn_preview_custom)

        btn_save_custom = QPushButton("💾 Save Warped Image (.tif)")
        btn_save_custom.setStyleSheet("font-weight: bold; background-color: #1976d2; color: white; padding: 6px;")
        btn_save_custom.clicked.connect(self.save_custom_warped_image)
        h_cvis.addWidget(btn_save_custom)

        btn_save_mat_transform = QPushButton("🔢 Save Transform Matrix (.mat)")
        btn_save_mat_transform.setStyleSheet("font-weight: bold; background-color: #6a1b9a; color: white; padding: 6px;")
        btn_save_mat_transform.clicked.connect(self.save_custom_mat_transform)
        h_cvis.addWidget(btn_save_mat_transform)

        layout_custom.addLayout(h_cvis)
        layout.addWidget(grp_custom)

        # --- Section 5: Log Output ---
        self.lbl_log = QLabel("Ready.")
        self.lbl_log.setStyleSheet("background-color: #212121; color: #00e676; padding: 6px; font-family: monospace;")
        layout.addWidget(self.lbl_log)

    def init_default_image_table(self):
        """Sets default table rows matching N images (default image_0_fn to image_5_fn)."""
        self.on_num_images_changed()

    def on_num_images_changed(self):
        """Dynamically resizes table rows according to user-selected N."""
        num = self.spin_num_images.value()
        curr_count = self.tbl_images.rowCount()
        self.tbl_images.setRowCount(num)

        default_roles = [
            ("image_0_fn", "Auxiliary / Placeholder Channel 1 (e.g. Fluorescence Channel 2)"),
            ("image_1_fn", "Auxiliary / Placeholder Channel 2 (e.g. pH Image)"),
            ("image_2_fn", "Light Microscopy (LM) Image used for Registration"),
            ("image_3_fn", "Low-Mag EM Overview Image"),
            ("image_4_fn", "Medium-Mag EM SearchMap Image"),
            ("image_5_fn", "High-Mag EM Reconstruction Image"),
        ]

        for i in range(num):
            if i < len(default_roles):
                var_name, desc = default_roles[i]
            else:
                var_name = f"image_{i}_fn"
                desc = f"Additional Registration Image Stage {i+1}"

            item_idx = QTableWidgetItem(f"[{i}] {var_name}")
            item_idx.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
            self.tbl_images.setItem(i, 0, item_idx)

            if not self.tbl_images.item(i, 1):
                item_role = QTableWidgetItem(desc)
                self.tbl_images.setItem(i, 1, item_role)

            combo = self.tbl_images.cellWidget(i, 2)
            if not isinstance(combo, QComboBox):
                combo = QComboBox()
                combo.addItem("(Select file from fn_root...)")
                if hasattr(self, 'available_files') and self.available_files:
                    for fn in self.available_files:
                        combo.addItem(fn)
                combo.currentIndexChanged.connect(lambda idx, r=i: self.on_dropdown_selected(r))
                self.tbl_images.setCellWidget(i, 2, combo)

            txt_path = self.tbl_images.cellWidget(i, 3)
            if not isinstance(txt_path, QLineEdit):
                txt_path = QLineEdit()
                txt_path.setPlaceholderText("Full file path...")
                self.tbl_images.setCellWidget(i, 3, txt_path)

            btn_row = self.tbl_images.cellWidget(i, 4)
            if not isinstance(btn_row, QPushButton):
                btn_row = QPushButton("Browse...")
                btn_row.clicked.connect(lambda checked, r=i: self.browse_row_file(r))
                self.tbl_images.setCellWidget(i, 4, btn_row)

    def browse_root(self):
        """Browse folder for fn_root."""
        folder = QFileDialog.getExistingDirectory(self, "Select Data Root Folder (fn_root)", "")
        if folder:
            self.txt_root.setText(folder)
            self.on_fn_root_changed()

    def on_fn_root_changed(self):
        """Scans fn_root directory for image files and populates dropdown comboboxes in table."""
        folder = self.txt_root.text().strip()
        if not folder or not os.path.exists(folder):
            return

        self.fn_root = folder
        exts = ['.tif', '.tiff', '.mrc', '.rec', '.map']

        files = []
        for ext in exts:
            files.extend(glob.glob(os.path.join(folder, "*" + ext)))
            files.extend(glob.glob(os.path.join(folder, "*" + ext.upper())))

        self.available_files = sorted(list(set(os.path.basename(f) for f in files)))
        self.log(f"Scanned fn_root: Found {len(self.available_files)} image file(s) in {os.path.basename(folder)}")

        # Update each row's dropdown combobox
        for i in range(self.tbl_images.rowCount()):
            combo = self.tbl_images.cellWidget(i, 2)
            txt_path = self.tbl_images.cellWidget(i, 3)
            if isinstance(combo, QComboBox):
                curr_text = combo.currentText()
                combo.blockSignals(True)
                combo.clear()
                combo.addItem("(Select image file...)")
                for fn in self.available_files:
                    combo.addItem(fn)

                # Smart pre-selection based on role keywords
                matched = self.smart_match_file_for_role(i, self.available_files)
                if matched:
                    idx = combo.findText(matched)
                    if idx >= 0:
                        combo.setCurrentIndex(idx)
                        if isinstance(txt_path, QLineEdit) and not txt_path.text().strip():
                            txt_path.setText(os.path.join(self.fn_root, matched))
                elif curr_text in self.available_files:
                    idx = combo.findText(curr_text)
                    if idx >= 0:
                        combo.setCurrentIndex(idx)
                        if isinstance(txt_path, QLineEdit) and not txt_path.text().strip():
                            txt_path.setText(os.path.join(self.fn_root, curr_text))

                combo.blockSignals(False)

        # Automatically discover and cache all existing transform_XY.mat files in fn_root
        self.load_all_available_mat_transforms()

        # Update Section 4 custom overlay dropdowns
        self.update_custom_overlay_dropdowns()

        # Sync Section 4 export indices and targets
        self.on_custom_transform_changed()

    def update_custom_overlay_dropdowns(self):
        """Populates custom source & target image dropdowns and pre-selects 635nm and target files if available."""
        if not hasattr(self, 'combo_custom_src') or not hasattr(self, 'combo_custom_target'):
            return

        curr_src = self.combo_custom_src.currentText()
        curr_tgt = self.combo_custom_target.currentText()

        self.combo_custom_src.blockSignals(True)
        self.combo_custom_target.blockSignals(True)

        self.combo_custom_src.clear()
        self.combo_custom_target.clear()

        self.combo_custom_src.addItem("(Select source image from fn_root...)", None)
        self.combo_custom_target.addItem("(Select target background image from fn_root...)", None)

        for fn in self.available_files:
            full_p = os.path.join(self.fn_root, fn) if self.fn_root else fn
            self.combo_custom_src.addItem(fn, full_p)
            self.combo_custom_target.addItem(fn, full_p)

        clean_files = [f for f in self.available_files if 'warped' not in f.lower() and 'overlay' not in f.lower()]

        # Try to find target: prefer Row 5 (High-Mag EM) or Row 4 (SearchMap) if already assigned in table
        tgt_match = None
        for r in [5, 4, 3]:
            if r < self.tbl_images.rowCount():
                combo_r = self.tbl_images.cellWidget(r, 2)
                if isinstance(combo_r, QComboBox):
                    text_r = combo_r.currentText()
                    if text_r and not text_r.startswith("(") and text_r in self.available_files:
                        tgt_match = text_r
                        break

        if not tgt_match:
            for kw in ['rec', 'position', 'pos', 'sm0', 'high', 'searchmap', 'map', 'overview']:
                for f in clean_files:
                    if kw in f.lower():
                        tgt_match = f
                        break
                if tgt_match:
                    break

        # Try to find source: prefer Row 0 (Aux/Fluor) or Row 2 (LM)
        src_match = None
        for r in [0, 2]:
            if r < self.tbl_images.rowCount():
                combo_r = self.tbl_images.cellWidget(r, 2)
                if isinstance(combo_r, QComboBox):
                    text_r = combo_r.currentText()
                    if text_r and not text_r.startswith("(") and text_r in self.available_files:
                        src_match = text_r
                        break

        if not src_match:
            for kw in ['635nm', '635', 'channel_2', 'fluor', 'wl', 'white']:
                for f in clean_files:
                    if kw in f.lower():
                        src_match = f
                        break
                if src_match:
                    break

        if src_match:
            idx = self.combo_custom_src.findText(src_match)
            if idx >= 0:
                self.combo_custom_src.setCurrentIndex(idx)
        elif curr_src in self.available_files:
            idx = self.combo_custom_src.findText(curr_src)
            if idx >= 0:
                self.combo_custom_src.setCurrentIndex(idx)

        if tgt_match:
            idx = self.combo_custom_target.findText(tgt_match)
            if idx >= 0:
                self.combo_custom_target.setCurrentIndex(idx)
        elif curr_tgt in self.available_files:
            idx = self.combo_custom_target.findText(curr_tgt)
            if idx >= 0:
                self.combo_custom_target.setCurrentIndex(idx)

        self.combo_custom_src.blockSignals(False)
        self.combo_custom_target.blockSignals(False)

    def on_custom_transform_changed(self):
        """Updates export index spinboxes and target filename label when transformation chain changes."""
        choice = self.combo_custom_transform.currentText()
        if "Imported .mat File" in choice:
            # Keep the user's 2 chosen images intact when using an imported .mat transform
            self.update_mat_filename_label()
            return
        if "2-5" in choice or "Full Compound" in choice:
            self.spin_custom_src_idx.setValue(2)
            self.spin_custom_dst_idx.setValue(5)
            self.auto_select_target_by_row(5)
            self.auto_select_src_by_row(2)
        elif "2-4" in choice:
            self.spin_custom_src_idx.setValue(2)
            self.spin_custom_dst_idx.setValue(4)
            self.auto_select_target_by_row(4)
            self.auto_select_src_by_row(2)
        elif "3-5" in choice:
            self.spin_custom_src_idx.setValue(3)
            self.spin_custom_dst_idx.setValue(5)
            self.auto_select_target_by_row(5)
            self.auto_select_src_by_row(3)
        elif "4-5" in choice:
            self.spin_custom_src_idx.setValue(4)
            self.spin_custom_dst_idx.setValue(5)
            self.auto_select_target_by_row(5)
            self.auto_select_src_by_row(4)
        elif "3-4" in choice:
            self.spin_custom_src_idx.setValue(3)
            self.spin_custom_dst_idx.setValue(4)
            self.auto_select_target_by_row(4)
            self.auto_select_src_by_row(3)
        elif "2-3" in choice:
            self.spin_custom_src_idx.setValue(2)
            self.spin_custom_dst_idx.setValue(3)
            self.auto_select_target_by_row(3)
            self.auto_select_src_by_row(2)
        elif "1-2" in choice or "1 to 2" in choice:
            self.spin_custom_src_idx.setValue(1)
            self.spin_custom_dst_idx.setValue(2)
            self.auto_select_target_by_row(2)
            self.auto_select_src_by_row(1)
        self.update_mat_filename_label()

    def auto_select_target_by_row(self, row_idx):
        """Selects the image file corresponding to the specified table row in combo_custom_target if available."""
        if not hasattr(self, 'combo_custom_target') or not hasattr(self, 'tbl_images'):
            return
        if row_idx < self.tbl_images.rowCount():
            combo_row = self.tbl_images.cellWidget(row_idx, 2)
            if isinstance(combo_row, QComboBox):
                fn = combo_row.currentText()
                if fn and not fn.startswith("("):
                    idx = self.combo_custom_target.findText(fn)
                    if idx >= 0:
                        self.combo_custom_target.setCurrentIndex(idx)

    def auto_select_src_by_row(self, row_idx):
        """Selects the image file corresponding to the specified table row in combo_custom_src if unselected."""
        if not hasattr(self, 'combo_custom_src') or not hasattr(self, 'tbl_images'):
            return
        curr = self.combo_custom_src.currentText()
        if not curr or curr.startswith("("):
            if row_idx < self.tbl_images.rowCount():
                combo_row = self.tbl_images.cellWidget(row_idx, 2)
                if isinstance(combo_row, QComboBox):
                    fn = combo_row.currentText()
                    if fn and not fn.startswith("("):
                        idx = self.combo_custom_src.findText(fn)
                        if idx >= 0:
                            self.combo_custom_src.setCurrentIndex(idx)

    def is_custom_source_row(self, row_idx):
        """Checks if current custom source image corresponds to the specified table row."""
        if not hasattr(self, 'combo_custom_src') or not hasattr(self, 'tbl_images'):
            return False
        fn = self.combo_custom_src.currentText()
        if not fn or fn.startswith("("):
            return False
        if row_idx < self.tbl_images.rowCount():
            combo_r = self.tbl_images.cellWidget(row_idx, 2)
            if isinstance(combo_r, QComboBox) and combo_r.currentText() == fn:
                return True
        return False

    def get_selected_interp_order(self):
        """Returns scikit-image warp interpolation order (0 for Nearest Neighbor, 1 for Bilinear, 3 for Bicubic)."""
        if not hasattr(self, 'combo_custom_interp'):
            return 0
        text = self.combo_custom_interp.currentText()
        if "Bilinear" in text:
            return 1
        elif "Bicubic" in text:
            return 3
        return 0  # Nearest Neighbor default (order=0)

    def browse_custom_src(self):
        """Browse custom source file to warp."""
        start_dir = self.last_browse_dir or self.fn_root or ""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Custom Source Image to Warp (e.g. *_635nm.tif)", start_dir,
            "Supported Images (*.tif *.tiff *.mrc *.rec *.map);;All Files (*)"
        )
        if file_path:
            self.last_browse_dir = os.path.dirname(file_path)
            fn = os.path.basename(file_path)
            idx = self.combo_custom_src.findData(file_path)
            if idx < 0:
                self.combo_custom_src.addItem(fn, file_path)
                idx = self.combo_custom_src.count() - 1
            self.combo_custom_src.setCurrentIndex(idx)
            self.log(f"Selected custom source image: {file_path}")

    def browse_custom_target(self):
        """Browse custom target background file."""
        start_dir = self.last_browse_dir or self.fn_root or ""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Custom Target Background Image (e.g. searchmap.tif)", start_dir,
            "Supported Images (*.tif *.tiff *.mrc *.rec *.map);;All Files (*)"
        )
        if file_path:
            self.last_browse_dir = os.path.dirname(file_path)
            fn = os.path.basename(file_path)
            idx = self.combo_custom_target.findData(file_path)
            if idx < 0:
                self.combo_custom_target.addItem(fn, file_path)
                idx = self.combo_custom_target.count() - 1
            self.combo_custom_target.setCurrentIndex(idx)
            self.log(f"Selected custom target image: {file_path}")

    def import_custom_mat_transform(self):
        """Browse and import a transform_.mat file to apply to the 2 chosen images in Section 4."""
        start_dir = self.last_browse_dir or self.fn_root or ""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Import Transform File (transform_*.mat)", start_dir,
            "MATLAB Transform Files (*.mat);;All Files (*)"
        )
        if file_path:
            self.last_browse_dir = os.path.dirname(file_path)
            self._load_imported_custom_mat(file_path, show_errors=True)

    def on_imported_mat_path_edited(self):
        """Loads a transform_.mat file when typed/pasted into the Imported Transform path box."""
        file_path = self.txt_imported_mat.text().strip()
        if not file_path:
            self.imported_mat_path = ""
            self.imported_mat_matrix = None
            return
        if file_path != self.imported_mat_path or self.imported_mat_matrix is None:
            self._load_imported_custom_mat(file_path, show_errors=True)

    def _load_imported_custom_mat(self, file_path, show_errors=True):
        """Internal helper to parse and activate an imported transform_.mat file."""
        M, info = load_transform_matrix_from_mat(file_path, default_model="affine")
        if M is None:
            self.imported_mat_matrix = None
            self.log(f"Error importing {os.path.basename(file_path)}: {info}")
            if show_errors:
                QMessageBox.warning(self, "Import Transform Failed", f"Could not load transform from:\n{file_path}\n\n{info}")
            return False

        self.imported_mat_path = file_path
        self.imported_mat_matrix = M
        self.txt_imported_mat.blockSignals(True)
        self.txt_imported_mat.setText(file_path)
        self.txt_imported_mat.blockSignals(False)

        # Update export pair indices if filename matches transform_XY.mat
        m_pair = re.match(r"transform_(\d)(\d)\.mat", os.path.basename(file_path))
        if m_pair:
            self.spin_custom_src_idx.setValue(int(m_pair.group(1)))
            self.spin_custom_dst_idx.setValue(int(m_pair.group(2)))

        # Automatically select "Imported .mat File" in the Transformation Chain dropdown
        idx = self.combo_custom_transform.findText("Imported .mat File")
        if idx >= 0:
            self.combo_custom_transform.setCurrentIndex(idx)

        det_val = float(np.linalg.det(M[:2, :2]))
        flip_tag = " [🪞 Flipped]" if det_val < 0 else ""
        self.log(f"Imported {os.path.basename(file_path)}: {info} (det={det_val:.4f}){flip_tag}")
        return True

    def clear_imported_mat_transform(self):
        """Clears the currently imported transform_.mat file."""
        self.imported_mat_path = ""
        self.imported_mat_matrix = None
        self.txt_imported_mat.clear()
        self.chk_invert_imported_mat.setChecked(False)
        self.log("Cleared imported .mat transform.")

    def get_custom_source_path(self):
        """Returns full file path for selected custom source image."""
        data = self.combo_custom_src.currentData()
        if isinstance(data, str) and data:
            return data
        fn = self.combo_custom_src.currentText()
        if fn and not fn.startswith("("):
            return fn if os.path.isabs(fn) else os.path.join(self.fn_root, fn)
        return ""

    def get_custom_target_path(self):
        """Returns full file path for selected custom target background image."""
        data = self.combo_custom_target.currentData()
        if isinstance(data, str) and data:
            return data
        fn = self.combo_custom_target.currentText()
        if fn and not fn.startswith("("):
            return fn if os.path.isabs(fn) else os.path.join(self.fn_root, fn)
        return ""

    def get_computed_custom_matrix(self):
        """Calculates total spatial transform matrix according to selected transform chain and shift."""
        choice = self.combo_custom_transform.currentText()
        tx = self.spin_custom_tx.value()
        ty = self.spin_custom_ty.value()

        M_shift = np.eye(3)
        M_shift[0, 2] = tx
        M_shift[1, 2] = ty

        M_total = np.eye(3)

        if "Imported .mat File" in choice:
            if self.imported_mat_matrix is None:
                mat_text = self.txt_imported_mat.text().strip() if hasattr(self, 'txt_imported_mat') else ""
                if mat_text:
                    self._load_imported_custom_mat(mat_text, show_errors=True)
            if self.imported_mat_matrix is None:
                QMessageBox.warning(
                    self, "No Transform Imported",
                    "Please import a transform_.mat file first using the 'Import transform_.mat...' button."
                )
                return None

            M_imp = self.imported_mat_matrix
            inv_tag = ""
            if hasattr(self, 'chk_invert_imported_mat') and self.chk_invert_imported_mat.isChecked():
                try:
                    M_imp = np.linalg.inv(M_imp)
                    inv_tag = " [Inverted]"
                except np.linalg.LinAlgError:
                    QMessageBox.warning(self, "Invert Error", "The imported transformation matrix is singular and cannot be inverted.")
                    return None
            M_total = M_imp @ M_shift
            self.log(f"Using imported transform {os.path.basename(self.imported_mat_path)}{inv_tag} with shift ({tx:.1f}, {ty:.1f})")

        elif "None" in choice or "No transformation" in choice:
            M_total = M_shift

        elif "Compound [2-5]" in choice or "Full Compound" in choice:
            # Compound transformation from Image 2 (LM) down to Image 5 (High-Mag EM):
            # Coordinates map: p5 = M45 @ M34 @ M23 @ M_shift @ p2
            M23 = self.get_or_load_transform(2, 3)
            M34 = self.get_or_load_transform(3, 4)
            M45 = self.get_or_load_transform(4, 5)
            M24 = self.get_or_load_transform(2, 4)
            M25 = self.get_or_load_transform(2, 5)

            if M45 is not None and M34 is not None and M23 is not None:
                M_total = M45 @ M34 @ M23 @ M_shift
                self.log(f"Computed Compound [2➔5] (LM ➔ Low EM ➔ SearchMap ➔ High EM) with shift ({tx:.1f}, {ty:.1f})")
            elif M45 is not None and M24 is not None:
                M_total = M45 @ M24 @ M_shift
                self.log(f"Computed Compound [2➔5] using M24 and M45 with shift ({tx:.1f}, {ty:.1f})")
            elif M25 is not None:
                M_total = M25 @ M_shift
                self.log(f"Using direct transform_25 with shift ({tx:.1f}, {ty:.1f})")
            elif "Full Compound" in choice:
                # If transform_45.mat is absent, fall back gracefully to 2->4
                if M34 is not None and M23 is not None:
                    M_total = M34 @ M23 @ M_shift
                    self.log(f"Computed Compound [2➔4] (transform_45.mat not found) with shift ({tx:.1f}, {ty:.1f})")
                elif M24 is not None:
                    M_total = M24 @ M_shift
                    self.log(f"Computed Compound [2➔4] using M24 with shift ({tx:.1f}, {ty:.1f})")
                elif M23 is not None:
                    M_total = M23 @ M_shift
                    self.log(f"Computed Compound [2➔3] with shift ({tx:.1f}, {ty:.1f})")
                else:
                    self.log("Warning: No compound transforms loaded. Returning identity shift.")
                    M_total = M_shift
            else:
                missing = []
                if M23 is None and M24 is None: missing.append("transform_23.mat")
                if M34 is None and M24 is None: missing.append("transform_34.mat")
                if M45 is None: missing.append("transform_45.mat")
                self.log(f"Warning: Cannot complete Compound [2➔5]. Missing: {', '.join(missing)}")
                QMessageBox.warning(self, "Transforms Missing", f"Cannot complete Compound [2➔5]. Missing transform file(s):\n" + "\n".join(missing))
                M_total = M_shift

        elif "Compound [2-4]" in choice:
            M23 = self.get_or_load_transform(2, 3)
            M34 = self.get_or_load_transform(3, 4)
            M24 = self.get_or_load_transform(2, 4)
            if M34 is not None and M23 is not None:
                M_total = M34 @ M23 @ M_shift
            elif M24 is not None:
                M_total = M24 @ M_shift
            else:
                self.log("Warning: Missing transform_23.mat or transform_34.mat for Compound [2-4].")
                M_total = M_shift

        elif "Compound [3-5]" in choice:
            M34 = self.get_or_load_transform(3, 4)
            M45 = self.get_or_load_transform(4, 5)
            if M45 is not None and M34 is not None:
                M_total = M45 @ M34 @ M_shift
            else:
                self.log("Warning: Missing transform_34.mat or transform_45.mat for Compound [3-5].")
                M_total = M_shift

        elif "[2-3]" in choice:
            M23 = self.get_or_load_transform(2, 3)
            M_total = (M23 @ M_shift) if M23 is not None else M_shift

        elif "[3-4]" in choice:
            M34 = self.get_or_load_transform(3, 4)
            M_total = (M34 @ M_shift) if M34 is not None else M_shift

        elif "[4-5]" in choice:
            M45 = self.get_or_load_transform(4, 5)
            M_total = (M45 @ M_shift) if M45 is not None else M_shift

        elif "[1-2]" in choice or "1 to 2" in choice:
            M12 = self.get_or_load_transform(1, 2)
            if M12 is not None:
                M_total = M12 @ M_shift
                self.log(f"Computed Pair [1➔2] (Image 1 ➔ Image 2) with shift ({tx:.1f}, {ty:.1f})")
            else:
                self.log("Warning: Missing transform_12.mat for Pair [1-2].")
                M_total = M_shift

        else:
            M_total = M_shift

        # If compounding and custom source image is Row 1 (Image 1), incorporate M12 if available
        if ("Compound" in choice or "Full Compound" in choice) and self.is_custom_source_row(1):
            M12 = self.get_or_load_transform(1, 2)
            if M12 is not None:
                M_total = M_total @ M12
                self.log("Incorporated transform_12 (Image 1 ➔ Image 2) into compound chain.")

        return M_total

    def preview_custom_overlay(self):
        """Warps selected custom source image onto selected target background image and displays preview window."""
        src_path = self.get_custom_source_path()
        target_path = self.get_custom_target_path()

        if not src_path or not os.path.exists(src_path):
            QMessageBox.warning(self, "Invalid Source", "Please select a valid Source image to warp (e.g. *_635nm.tif).")
            return

        if not target_path or not os.path.exists(target_path):
            QMessageBox.warning(self, "Invalid Target", "Please select a valid Target background image (e.g. searchmap.tif).")
            return

        try:
            src_raw = load_image_raw(src_path)
            target_data = load_image_file(target_path)
        except Exception as e:
            QMessageBox.critical(self, "Image Load Error", f"Failed to load images for overlay:\n{e}")
            return

        M_total = self.get_computed_custom_matrix()
        if M_total is None:
            return
        tf_compound = st.ProjectiveTransform(matrix=M_total)

        order = self.get_selected_interp_order()

        warped_src = st.warp(
            src_raw, tf_compound.inverse,
            output_shape=target_data.shape,
            order=order,
            preserve_range=True,
            cval=0.0
        )

        cmap_name = self.combo_custom_cmap.currentText()
        alpha_val = self.slider_custom_alpha.value() / 100.0

        fig, ax = plt.subplots(figsize=(9, 8))
        if hasattr(fig.canvas, 'manager') and fig.canvas.manager:
            fig.canvas.manager.set_window_title(f"Custom Overlay: {os.path.basename(src_path)} ➔ {os.path.basename(target_path)}")

        ax.imshow(target_data, cmap='gray', origin='upper')

        # Mask 0 values so background does not obscure target image
        nonzero_mask = warped_src > 0
        if np.any(nonzero_mask):
            vmin_disp = float(np.percentile(warped_src[nonzero_mask], 1))
            vmax_disp = float(np.percentile(warped_src[nonzero_mask], 99.5))
            warped_disp = np.ma.masked_where(~nonzero_mask, warped_src)
            ax.imshow(warped_disp, cmap=cmap_name, alpha=alpha_val, origin='upper', vmin=vmin_disp, vmax=vmax_disp)
        else:
            ax.imshow(warped_src, cmap=cmap_name, alpha=alpha_val, origin='upper')

        tx = self.spin_custom_tx.value()
        ty = self.spin_custom_ty.value()
        interp_label = "Nearest (No blur)" if order == 0 else ("Bilinear" if order == 1 else "Bicubic")
        tf_label = self.combo_custom_transform.currentText()
        if "Imported .mat File" in tf_label and self.imported_mat_path:
            inv_str = " (Inverted)" if (hasattr(self, 'chk_invert_imported_mat') and self.chk_invert_imported_mat.isChecked()) else ""
            tf_label = f"Imported: {os.path.basename(self.imported_mat_path)}{inv_str}"
        ax.set_title(
            f"Custom Overlay: {os.path.basename(src_path)} (Warped) ➔ {os.path.basename(target_path)}\n"
            f"Transform: {tf_label} | Shift (tx={tx:.1f}, ty={ty:.1f}) | Interp: {interp_label}",
            fontsize=10
        )
        ax.axis('off')
        plt.show(block=False)

    def save_custom_warped_image(self):
        """Warps selected custom source image onto selected target background image and saves as TIFF."""
        src_path = self.get_custom_source_path()
        target_path = self.get_custom_target_path()

        if not src_path or not os.path.exists(src_path):
            QMessageBox.warning(self, "Invalid Source", "Please select a valid Source image to warp.")
            return

        if not target_path or not os.path.exists(target_path):
            QMessageBox.warning(self, "Invalid Target", "Please select a valid Target background image.")
            return

        try:
            src_raw = load_image_raw(src_path)
            target_raw = load_image_raw(target_path)
        except Exception as e:
            QMessageBox.critical(self, "Image Load Error", f"Failed to load images:\n{e}")
            return

        M_total = self.get_computed_custom_matrix()
        if M_total is None:
            return
        tf_compound = st.ProjectiveTransform(matrix=M_total)

        order = self.get_selected_interp_order()

        warped_src = st.warp(
            src_raw, tf_compound.inverse,
            output_shape=target_raw.shape,
            order=order,
            preserve_range=True,
            cval=0.0
        )

        src_stem = os.path.splitext(os.path.basename(src_path))[0]
        tgt_stem = os.path.splitext(os.path.basename(target_path))[0]

        default_out = os.path.join(self.fn_root or os.path.dirname(src_path), f"{src_stem}_warped_to_{tgt_stem}.tif")
        out_path, _ = QFileDialog.getSaveFileName(self, "Save Warped Image", default_out, "TIFF Files (*.tif *.tiff)")

        if out_path:
            # Preserve original source data type (e.g. uint16, float32) and exact intensity values
            if np.issubdtype(src_raw.dtype, np.integer):
                info = np.iinfo(src_raw.dtype)
                warped_out = np.clip(warped_src, info.min, info.max).astype(src_raw.dtype)
            else:
                warped_out = warped_src.astype(src_raw.dtype)

            tif.imwrite(out_path, warped_out)
            interp_label = "Nearest Neighbor (No blur / Exact pixel values)" if order == 0 else f"order={order}"
            QMessageBox.information(
                self, "Image Saved",
                f"Successfully saved warped custom image to:\n{out_path}\n\n"
                f"Output Shape: {warped_out.shape}\n"
                f"Data Type: {warped_out.dtype}\n"
                f"Intensity Range: [{warped_out.min()}, {warped_out.max()}]\n"
                f"Interpolation: {interp_label}"
            )
            self.log(f"Saved custom warped image ({warped_out.dtype}, range=[{warped_out.min()}, {warped_out.max()}], order={order}): {out_path}")

    def update_mat_filename_label(self):
        """Updates the Target File label according to current Source and Target index spinboxes."""
        s = self.spin_custom_src_idx.value()
        d = self.spin_custom_dst_idx.value()
        if hasattr(self, 'lbl_mat_name'):
            self.lbl_mat_name.setText(f"<b>Target File: transform_{s}{d}.mat</b>")

    def save_custom_mat_transform(self):
        """Saves current transformation matrix (including shift or compound transform) to a MATLAB .mat file."""
        s = self.spin_custom_src_idx.value()
        d = self.spin_custom_dst_idx.value()

        if s == d:
            QMessageBox.warning(self, "Index Error", "Source index [S] and Target index [D] must be different.")
            return

        M_total = self.get_computed_custom_matrix()
        if M_total is None:
            return

        # Convert to MATLAB matrix convention (T = M_python^T)
        T_matlab = M_total.T

        mat_dict = {
            f"t_concord_{s}{d}": {"T": T_matlab},
            f"pts_{s}{d}{s}": np.zeros((0, 2)),
            f"pts_{s}{d}{d}": np.zeros((0, 2))
        }

        default_mat_name = f"transform_{s}{d}.mat"
        default_out = os.path.join(self.fn_root or "", default_mat_name) if getattr(self, 'fn_root', None) else default_mat_name

        out_path, _ = QFileDialog.getSaveFileName(
            self, f"Save Transformation File ({default_mat_name})", default_out, "MATLAB Files (*.mat)"
        )

        if out_path:
            sio.savemat(out_path, mat_dict)
            self.pair_transforms[(s, d)] = M_total
            self.log(f"Saved transformation file {os.path.basename(out_path)} for pair [{s}-{d}]")

            tx = self.spin_custom_tx.value()
            ty = self.spin_custom_ty.value()
            tf_name = self.combo_custom_transform.currentText()

            QMessageBox.information(
                self, "Transform Saved",
                f"Successfully saved MATLAB transform file:\n{out_path}\n\n"
                f"Pair: [{s} ➔ {d}] ({os.path.basename(out_path)})\n"
                f"Transform Model: {tf_name}\n"
                f"Manual Shift: tx={tx:.1f} px, ty={ty:.1f} px"
            )

    def on_dropdown_selected(self, row):
        """Callback when user selects a file from the dropdown combobox."""
        combo = self.tbl_images.cellWidget(row, 2)
        txt_path = self.tbl_images.cellWidget(row, 3)
        if isinstance(combo, QComboBox) and isinstance(txt_path, QLineEdit):
            fn = combo.currentText()
            if fn and not fn.startswith("("):
                full_path = fn if os.path.isabs(fn) else os.path.join(self.fn_root, fn)
                txt_path.setText(full_path)

    def smart_match_file_for_role(self, row_idx, files):
        """Suggests best matching filename based on role keywords, preferring original images over warped derivatives."""
        keywords_map = {
            0: ['635nm', '635', 'channel_2', 'color_002', 'fluor', 'ch2'],
            1: ['ph_img', 'ph', 'ch1'],
            2: ['wl', 'white', 'lm', 'color_002', 'channel_2'],
            3: ['overview', 'low'],
            4: ['searchmap', 'bin4', 'map'],
            5: ['rec', 'position', 'pos', 'sm0', 'high', 'avg']
        }
        keywords = keywords_map.get(row_idx, [])
        # Prefer original images (exclude derived files containing 'warped' or 'overlay')
        clean_files = [f for f in files if 'warped' not in f.lower() and 'overlay' not in f.lower()]
        for kw in keywords:
            for f in clean_files:
                if kw in f.lower():
                    return f
        # Fallback to any file if no clean match found
        for kw in keywords:
            for f in files:
                if kw in f.lower():
                    return f
        return None

    def browse_row_file(self, row):
        """Browse file for specific row and add/select it in the dropdown combobox and path box."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, f"Select Image File for Row [{row}]", self.fn_root or "",
            "Supported Images (*.tif *.tiff *.mrc *.rec *.map);;TIFF Files (*.tif *.tiff);;MRC Files (*.mrc *.rec *.map)"
        )
        if file_path:
            fn = os.path.basename(file_path)
            combo = self.tbl_images.cellWidget(row, 2)
            txt_path = self.tbl_images.cellWidget(row, 3)
            if isinstance(txt_path, QLineEdit):
                txt_path.setText(file_path)

            if isinstance(combo, QComboBox):
                combo.blockSignals(True)
                idx = combo.findText(fn)
                if idx < 0:
                    combo.addItem(fn)
                    idx = combo.findText(fn)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)

            if not self.fn_root:
                self.txt_root.setText(os.path.dirname(file_path))
                self.on_fn_root_changed()

    def get_file_for_row(self, row):
        """Returns full file path for row from the File Path input box or dropdown combobox."""
        txt_path = self.tbl_images.cellWidget(row, 3)
        if isinstance(txt_path, QLineEdit) and txt_path.text().strip():
            return txt_path.text().strip()

        combo = self.tbl_images.cellWidget(row, 2)
        if isinstance(combo, QComboBox):
            fn = combo.currentText()
            if fn and not fn.startswith("("):
                if os.path.isabs(fn):
                    return fn
                return os.path.join(self.fn_root, fn)
        return ""

    def log(self, text):
        """Appends log text."""
        self.lbl_log.setText(text)
        print(text)

    def load_all_dataset_images(self):
        """Loads all images selected in table dropdown comboboxes into row-mapped dictionary."""
        self.fn_root = self.txt_root.text().strip()
        self.images_by_row = {}
        self.raw_images_by_row = {}
        self.image_names_by_row = {}

        for i in range(self.tbl_images.rowCount()):
            full_path = self.get_file_for_row(i)
            if not full_path:
                continue

            if not os.path.exists(full_path):
                for ext in ['.tif', '.tiff', '.mrc', '.rec']:
                    if os.path.exists(full_path + ext):
                        full_path = full_path + ext
                        break

            if os.path.exists(full_path):
                try:
                    img = load_image_file(full_path)
                    raw_img = load_image_raw(full_path)
                    self.images_by_row[i] = img
                    self.raw_images_by_row[i] = raw_img
                    self.image_names_by_row[i] = os.path.basename(full_path)
                    self.log(f"Loaded Row [{i}] {os.path.basename(full_path)} shape: {img.shape}")
                except Exception as e:
                    QMessageBox.warning(self, "Load Error", f"Failed to load image Row [{i}] ({full_path}):\n{e}")
            else:
                QMessageBox.warning(self, "File Not Found", f"Image file not found for Row [{i}]:\n{full_path}")

    def run_pipeline(self):
        """Main execution workflow mirroring DL_CLEM_Analysis.m starting registration at Row 2 (LM Image) -> Row 3 (Low-Mag EM)."""
        self.load_all_dataset_images()

        # Registration rows are all loaded rows starting from Row 2 (LM Image)
        reg_rows = [i for i in sorted(self.images_by_row.keys()) if i >= 2]
        if len(reg_rows) < 2:
            QMessageBox.warning(
                self, "Not Enough Registration Images",
                "Please select at least Row [2] (Light Microscopy Image) and Row [3] (Low-Mag EM Image) to register.\nRows [0] and [1] are auxiliary images."
            )
            return

        mode_text = self.combo_mode.currentText()

        # Build consecutive registration pairs starting at Row 2 (LM -> Low EM, Low EM -> Med EM, etc.)
        pairs = [(reg_rows[j], reg_rows[j+1]) for j in range(len(reg_rows) - 1)]

        self.log(f"Primary Registration Chain Pairs: {pairs}")

        if "No" in mode_text:
            for j, (src_idx, dst_idx) in enumerate(pairs):
                # Default to affine transformation for all registration pairs
                model = "affine"
                self.run_registration_pair(src_idx, dst_idx, model, f"transform_{src_idx}{dst_idx}.mat")

        elif "Some" in mode_text:
            for src_idx, dst_idx in pairs:
                self.load_mat_transform(src_idx, dst_idx, f"transform_{src_idx}{dst_idx}.mat")

            pair_options = [f"[{s}-{d}] {self.image_names_by_row[s]} ➔ {self.image_names_by_row[d]}" for s, d in pairs]
            if pair_options:
                pair_choice, ok = QInputDialog.getItem(
                    self, "Select Pair to Adjust", "Which registration pair to adjust?",
                    pair_options, 0, False
                )
                if ok:
                    idx_chosen = pair_options.index(pair_choice)
                    s, d = pairs[idx_chosen]
                    model = "affine"
                    self.run_registration_pair(s, d, model, f"transform_{s}{d}.mat")

        elif "All" in mode_text:
            for src_idx, dst_idx in pairs:
                self.load_mat_transform(src_idx, dst_idx, f"transform_{src_idx}{dst_idx}.mat")

        self.run_compound_warp_and_shift(reg_rows, pairs)

    def run_registration_pair(self, src_idx, dst_idx, default_model, mat_filename):
        """Runs interactive landmark selection, fits transform, and verifies with user."""
        src_name = self.image_names_by_row.get(src_idx, f"Image_{src_idx}")
        dst_name = self.image_names_by_row.get(dst_idx, f"Image_{dst_idx}")

        src_img = self.images_by_row[src_idx]
        dst_img = self.images_by_row[dst_idx]

        init_pts_src, init_pts_dst = None, None
        out_mat_path = os.path.join(self.fn_root, mat_filename)

        if os.path.exists(out_mat_path):
            try:
                mat = sio.loadmat(out_mat_path)
                key_src = [k for k in mat.keys() if k.startswith('pts') and k.endswith(str(src_idx))][0]
                key_dst = [k for k in mat.keys() if k.startswith('pts') and k.endswith(str(dst_idx))][0]
                init_pts_src = mat[key_src]
                init_pts_dst = mat[key_dst]
            except Exception:
                pass

        good = False
        while not good:
            dialog = PyCPSelectDialog(self, src_img, dst_img, src_name, dst_name, init_pts_src, init_pts_dst)
            if dialog.exec_() != QDialog.Accepted:
                return

            pts_src, pts_dst = dialog.get_points()
            if len(pts_src) < 3 or len(pts_dst) < 3 or len(pts_src) != len(pts_dst):
                QMessageBox.warning(self, "Invalid Points", "Please mark at least 3 matching point pairs.")
                continue

            init_pts_src = pts_src
            init_pts_dst = pts_dst

            tf = fit_spatial_transform(pts_src, pts_dst, model=default_model, allow_reflection=True)
            if tf is None:
                QMessageBox.critical(self, "Fit Error", "Failed to fit spatial transform.")
                continue

            warped_src = st.warp(src_img, tf.inverse, output_shape=dst_img.shape, order=0, preserve_range=True)

            v_dialog = PairVerificationDialog(
                self, warped_img=warped_src, target_img=dst_img, pair_name=f"{src_name} ➔ {dst_name}",
                src_img=src_img, pts_src=pts_src, pts_dst=pts_dst, default_model=default_model, tf=tf
            )
            if v_dialog.exec_() == QDialog.Accepted:
                good = True
                final_tf = v_dialog.get_transform()
                if final_tf is not None:
                    tf = final_tf

                T_matlab = tf.params.T
                sio.savemat(out_mat_path, {
                    f"t_concord_{src_idx}{dst_idx}": {"T": T_matlab},
                    f"pts_{src_idx}{dst_idx}{src_idx}": pts_src,
                    f"pts_{src_idx}{dst_idx}{dst_idx}": pts_dst
                })
                self.pair_transforms[(src_idx, dst_idx)] = tf.params
                det_val = np.linalg.det(tf.params[:2, :2])
                flip_tag = " [🪞 Flipped]" if det_val < 0 else ""
                self.log(f"Saved {mat_filename} for pair {src_name} ➔ {dst_name} (det={det_val:.2f}){flip_tag}")

    def load_all_available_mat_transforms(self):
        """Discovers and loads all existing transform_XY.mat files in fn_root into self.pair_transforms."""
        if not hasattr(self, 'fn_root') or not self.fn_root or not os.path.exists(self.fn_root):
            return
        mat_files = glob.glob(os.path.join(self.fn_root, "transform_*.mat"))
        for mat_path in sorted(mat_files):
            fn = os.path.basename(mat_path)
            m = re.match(r"transform_(\d)(\d)\.mat", fn)
            if m:
                s, d = int(m.group(1)), int(m.group(2))
                self.load_mat_transform(s, d, fn)
            elif fn == "transform_registeredFL_to_tomo.mat":
                self.load_mat_transform(0, 5, fn)

    def get_or_load_transform(self, src_idx, dst_idx):
        """Returns transform matrix for (src_idx, dst_idx) from memory or loads from .mat file on disk."""
        if (src_idx, dst_idx) in self.pair_transforms:
            return self.pair_transforms[(src_idx, dst_idx)]

        mat_filename = f"transform_{src_idx}{dst_idx}.mat"
        res = self.load_mat_transform(src_idx, dst_idx, mat_filename)
        if res is not None:
            return res

        if src_idx in (0, 2) and dst_idx == 5:
            alt_mat = "transform_registeredFL_to_tomo.mat"
            if hasattr(self, 'fn_root') and self.fn_root and os.path.exists(os.path.join(self.fn_root, alt_mat)):
                return self.load_mat_transform(src_idx, dst_idx, alt_mat)

        return None

    def load_mat_transform(self, src_idx, dst_idx, mat_filename):
        """Loads transform_XY.mat matrix from disk with support for direct t_concord dicts and MATLAB control points."""
        if not hasattr(self, 'fn_root') or not self.fn_root:
            return None
        mat_path = os.path.join(self.fn_root, mat_filename)
        if not os.path.exists(mat_path):
            return None

        T_python, info = load_transform_matrix_from_mat(
            mat_path, src_idx=src_idx, dst_idx=dst_idx, default_model="affine"
        )
        if T_python is not None:
            self.pair_transforms[(src_idx, dst_idx)] = T_python
            self.log(f"Loaded {mat_filename} for pair [{src_idx}➔{dst_idx}] ({info})")
            return T_python
        else:
            self.log(f"Error loading {mat_filename}: {info}")
            return None

    def run_compound_warp_and_shift(self, reg_rows, pairs):
        """Chains transformations across all registered pairs from LM down to High EM, and applies to primary + auxiliary channels."""
        if not pairs or pairs[0] not in self.pair_transforms:
            QMessageBox.warning(self, "Transforms Missing", "Missing pair transformations. Please register pairs first.")
            return

        tx, ty = 0.0, 0.0
        good = False

        first_reg_row = reg_rows[0]  # Row 2 (LM Image)
        last_reg_row = reg_rows[-1]  # Highest Mag EM Image

        while not good:
            M_total = np.eye(3)
            for src_idx, dst_idx in pairs:
                if (src_idx, dst_idx) in self.pair_transforms:
                    M = self.pair_transforms[(src_idx, dst_idx)]
                    if src_idx == first_reg_row:
                        M_shift = np.eye(3)
                        M_shift[0, 2] = tx
                        M_shift[1, 2] = ty
                        M_total = M @ M_shift @ M_total
                    else:
                        M_total = M @ M_total

            target_em = self.images_by_row[last_reg_row]
            tf_compound = st.ProjectiveTransform(matrix=M_total)
            order = self.get_selected_interp_order() if hasattr(self, 'get_selected_interp_order') else 0

            # Warp primary LM image (Row 2)
            lm_img = self.images_by_row[first_reg_row]
            warped_lm = st.warp(lm_img, tf_compound.inverse, output_shape=target_em.shape, order=order, preserve_range=True, cval=0.0)

            # Also warp auxiliary images if present (Row 0 and Row 1)
            warped_aux_0 = None
            if 0 in self.images_by_row:
                warped_aux_0 = st.warp(self.images_by_row[0], tf_compound.inverse, output_shape=target_em.shape, order=order, preserve_range=True, cval=0.0)

            fig, ax = plt.subplots(figsize=(8, 8))
            if hasattr(fig.canvas, 'manager') and fig.canvas.manager:
                fig.canvas.manager.set_window_title("Compound CLEM Registration Overlay")

            ax.imshow(target_em, cmap='gray', origin='upper')

            if warped_aux_0 is not None:
                mask_aux = warped_aux_0 > 0
                disp_aux = np.ma.masked_where(~mask_aux, warped_aux_0) if np.any(mask_aux) else warped_aux_0
                ax.imshow(disp_aux, cmap='turbo', alpha=0.35, origin='upper')
                ax.set_title(f"Compound Overlay: Aux Channel [0] + {self.image_names_by_row[first_reg_row]} ➔ {self.image_names_by_row[last_reg_row]} (tx={tx}, ty={ty})", fontsize=10)
            else:
                mask_lm = warped_lm > 0
                disp_lm = np.ma.masked_where(~mask_lm, warped_lm) if np.any(mask_lm) else warped_lm
                ax.imshow(disp_lm, cmap='turbo', alpha=0.35, origin='upper')
                ax.set_title(f"Compound Overlay: {self.image_names_by_row[first_reg_row]} (LM) ➔ {self.image_names_by_row[last_reg_row]} (tx={tx}, ty={ty})", fontsize=10)

            ax.axis('off')
            plt.show(block=False)

            reply = QMessageBox.question(
                self, "Add Shift?", f"Add fine-tuning manual shift?\nCurrent Shift: tx={tx}, ty={ty}",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )

            if reply == QMessageBox.No:
                good = True
                plt.close(fig)

                out_tiff_lm = os.path.join(self.fn_root, "registered_lm_overlay.tif")
                raw_lm = self.raw_images_by_row.get(first_reg_row, lm_img)
                raw_warped_lm = st.warp(raw_lm, tf_compound.inverse, output_shape=target_em.shape, order=order, preserve_range=True, cval=0.0)
                if np.issubdtype(raw_lm.dtype, np.integer):
                    info = np.iinfo(raw_lm.dtype)
                    out_lm_data = np.clip(raw_warped_lm, info.min, info.max).astype(raw_lm.dtype)
                else:
                    out_lm_data = raw_warped_lm.astype(raw_lm.dtype)
                tif.imwrite(out_tiff_lm, out_lm_data)

                if warped_aux_0 is not None:
                    out_tiff_aux = os.path.join(self.fn_root, "registered_aux0_overlay.tif")
                    raw_aux_0 = self.raw_images_by_row.get(0, self.images_by_row[0])
                    raw_warped_aux = st.warp(raw_aux_0, tf_compound.inverse, output_shape=target_em.shape, order=order, preserve_range=True, cval=0.0)
                    if np.issubdtype(raw_aux_0.dtype, np.integer):
                        info = np.iinfo(raw_aux_0.dtype)
                        out_aux_data = np.clip(raw_warped_aux, info.min, info.max).astype(raw_aux_0.dtype)
                    else:
                        out_aux_data = raw_warped_aux.astype(raw_aux_0.dtype)
                    tif.imwrite(out_tiff_aux, out_aux_data)

                QMessageBox.information(
                    self, "Pipeline Complete",
                    f"Successfully completed CLEM registration pipeline!\n\nSaved final warped images to:\n- {out_tiff_lm}" +
                    (f"\n- {out_tiff_aux}" if warped_aux_0 is not None else "")
                )
            else:
                plt.close(fig)
                text_x, ok1 = QInputDialog.getText(self, "X Shift", "Enter X Shift (pixels):", QLineEdit.Normal, str(tx))
                text_y, ok2 = QInputDialog.getText(self, "Y Shift", "Enter Y Shift (pixels):", QLineEdit.Normal, str(ty))
                if ok1 and ok2:
                    try:
                        tx = float(text_x)
                        ty = float(text_y)
                    except ValueError:
                        pass


def main():
    parser = argparse.ArgumentParser(description="CLEM Multi-Mag Image Registration Analysis (DL_CLEM_Analysis.m)")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    window = CLEMAnalysisApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
