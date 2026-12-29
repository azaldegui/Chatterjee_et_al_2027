#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_cell_masks_from_3d_tiffs.py

Standalone script that generates orientation-independent smooth 2D binary cell-body
masks (*_cell_mask.tiff, uint8 0/255) from 3D Inner Membrane (IM) and Outer
Membrane (OM) binary TIFF segmentation stacks (e.g., 240 x 1152 x 818).

Algorithm (identical to build_cell_mask in plot_om_im_ratio_vs_fl.py):
  1. Maximum-projects 3D IM and OM stacks along Z to 2D (im_proj, om_proj) and
     removes isolated IM noise specks (< min_im_speck_px).
  2. Estimates the cell's principal longitudinal axis via PCA on IM pixels and
     rotates IM into a canonical vertical frame.
  3. Fills between opposing IM walls row-by-row, linearly interpolates short
     interior gaps (<= 100 rows), and tracks single-wall continuity near poles /
     FOV border exits so lumen fills inward rather than outward.
  4. Rotates the filled IM body back to the original coordinate frame, fills
     internal holes, measures the 90th-percentile distance of external OM pixels
     from the IM body (clamped to [margin_min, margin_max]), and expands IM by
     that periplasmic margin to smoothly bridge missing OM regions.
  5. Unions with om_proj, fills holes, smooths with an isotropic Gaussian
     level-set (sigma = smooth_sigma, threshold 0.5), and retains the largest
     connected component (cell body).

Usage:
  # 1. Batch mode: process all Position subfolders inside a directory
  python3 generate_cell_masks_from_3d_tiffs.py /path/to/tomograms/ --qc

  # 2. Single Position folder containing *IM.tif* and *OM.tif*
  python3 generate_cell_masks_from_3d_tiffs.py /path/to/rep2_g2_H1d1r_sm03_Position_01/ --qc

  # 3. Explicit 3D IM / OM TIFF file paths (OM is optional)
  python3 generate_cell_masks_from_3d_tiffs.py --im seg_IM.tiff --om seg_OM.tiff -o cell_mask.tiff --qc
"""

import os
import sys
import glob
import argparse
import numpy as np
import tifffile
import cv2
import matplotlib

if not os.environ.get("DISPLAY") or "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt, gaussian_filter, binary_fill_holes, label


def build_cell_mask(
    im_stack,
    om_stack=None,
    min_im_speck_px=200,
    margin_min=15.0,
    margin_max=65.0,
    default_margin=35.0,
    smooth_sigma=15.0,
    keep_largest_only=True,
):
    """
    Constructs an orientation-independent smooth 2D boolean mask of the cell body
    from 3D (Z, Y, X) or 2D (Y, X) IM and optional OM segmentation arrays.

    Returns:
        smooth_mask (bool ndarray): (H, W) binary 2D cell mask
        im_proj (bool ndarray):     (H, W) 2D Z-projection of IM
        om_proj (bool ndarray):     (H, W) 2D Z-projection of OM
        info (dict):                PCA angle, median IM width, om_margin, area_px
    """
    im_proj = np.any(im_stack > 0, axis=0) if im_stack.ndim == 3 else (im_stack > 0)
    if om_stack is not None:
        om_proj = np.any(om_stack > 0, axis=0) if om_stack.ndim == 3 else (om_stack > 0)
    else:
        om_proj = np.zeros_like(im_proj, dtype=bool)

    h, w = im_proj.shape

    # Remove tiny isolated IM noise specks before estimating geometry
    lbl, n_c = label(im_proj)
    if n_c > 0 and min_im_speck_px > 0:
        counts = np.bincount(lbl.ravel())
        counts[0] = 0
        im_clean = (counts >= min_im_speck_px)[lbl]
        if not np.any(im_clean):
            im_clean = im_proj
    else:
        im_clean = im_proj

    ys, xs = np.where(im_clean)
    if len(xs) < 10:
        fallback = im_proj | om_proj
        info = {
            "angle_deg": 0.0,
            "median_im_width_px": 0.0,
            "om_margin_px": float(default_margin),
            "area_px": int(np.count_nonzero(fallback)),
        }
        return fallback, im_proj, om_proj, info

    # PCA principal axis of IM pixels -> rotate so cell runs vertically (along Y)
    pts = np.column_stack([xs - xs.mean(), ys - ys.mean()]).astype(np.float64)
    cov = np.cov(pts, rowvar=False)
    _, eigvecs = np.linalg.eigh(cov)
    vx, vy = eigvecs[:, 1]
    ang_deg = float(np.degrees(np.arctan2(vx, vy)))

    diag = int(np.ceil(np.hypot(h, w))) + 40
    pad_y = (diag - h) // 2
    pad_x = (diag - w) // 2
    im_pad = np.zeros((diag, diag), dtype=np.uint8)
    im_pad[pad_y : pad_y + h, pad_x : pad_x + w] = im_clean.astype(np.uint8) * 255
    fov_pad = np.zeros((diag, diag), dtype=np.uint8)
    fov_pad[pad_y : pad_y + h, pad_x : pad_x + w] = 255

    ctr = (diag / 2.0, diag / 2.0)
    M_rot = cv2.getRotationMatrix2D(ctr, -ang_deg, 1.0)
    M_inv = cv2.getRotationMatrix2D(ctr, ang_deg, 1.0)

    im_r = cv2.warpAffine(im_pad, M_rot, (diag, diag), flags=cv2.INTER_NEAREST) > 127
    fov_r = cv2.warpAffine(fov_pad, M_rot, (diag, diag), flags=cv2.INTER_NEAREST) > 127

    c_mins = np.full(diag, -1, dtype=np.int32)
    c_maxs = np.full(diag, -1, dtype=np.int32)
    widths = []
    for r in range(diag):
        cols = np.where(im_r[r])[0]
        if len(cols) >= 2:
            c0, c1 = int(cols[0]), int(cols[-1])
            c_mins[r], c_maxs[r] = c0, c1
            if c1 - c0 >= 90:
                widths.append(c1 - c0)
    med_w = float(np.median(widths)) if widths else 220.0

    im_filled_r = im_r.copy()
    full_rows = np.where((c_maxs - c_mins) >= 0.55 * med_w)[0]
    full_set = set(int(x) for x in full_rows)

    # Fill all rows that contain both opposing IM walls
    for r in full_rows:
        im_filled_r[r, c_mins[r] : c_maxs[r] + 1] = True

    # Linearly interpolate left/right wall bounds across short interior gaps
    if len(full_rows) >= 2:
        for k in range(len(full_rows) - 1):
            r_a, r_b = int(full_rows[k]), int(full_rows[k + 1])
            if 1 < (r_b - r_a) <= 100:
                for r in range(r_a + 1, r_b):
                    t = (r - r_a) / float(r_b - r_a)
                    ca = int(round((1.0 - t) * c_mins[r_a] + t * c_mins[r_b]))
                    cb = int(round((1.0 - t) * c_maxs[r_a] + t * c_maxs[r_b]))
                    if cb > ca:
                        im_filled_r[r, ca : cb + 1] = True

    # Track left/right wall continuity outward from full_rows so single-wall rows
    # fill inward across the cell lumen rather than outward toward the FOV border
    def _fill_single_wall_range(r_anchor, step):
        near_mask = np.abs(full_rows - r_anchor) <= 60
        nr = full_rows[near_mask]
        local_w = float(np.median(c_maxs[nr] - c_mins[nr])) if len(nr) > 0 else med_w
        cur_l = float(c_mins[r_anchor])
        cur_r = float(c_maxs[r_anchor])
        r = r_anchor + step
        while 0 <= r < diag:
            if r in full_set:
                break
            if c_mins[r] < 0:
                r += step
                continue
            fov_cols = np.where(fov_r[r])[0]
            if len(fov_cols) == 0:
                r += step
                continue
            fov_l, fov_r_edge = int(fov_cols[0]), int(fov_cols[-1])
            c0, c1 = int(c_mins[r]), int(c_maxs[r])
            cur_mid = 0.5 * (cur_l + cur_r)
            if c0 <= cur_mid <= c1:
                im_filled_r[r, c0 : c1 + 1] = True
                cur_l, cur_r = float(c0), float(c1)
            elif abs(c0 - cur_l) <= abs(c1 - cur_r):
                c_end = min(int(round(c0 + local_w)), fov_r_edge)
                if c_end > c0:
                    im_filled_r[r, c0 : c_end + 1] = True
                cur_l = float(c0)
                cur_r = float(c0 + local_w)
            else:
                c_start = max(int(round(c1 - local_w)), fov_l)
                if c1 > c_start:
                    im_filled_r[r, c_start : c1 + 1] = True
                cur_r = float(c1)
                cur_l = float(c1 - local_w)
            r += step

    if len(full_rows) > 0:
        _fill_single_wall_range(int(full_rows[0]), -1)
        _fill_single_wall_range(int(full_rows[-1]), +1)
        for k in range(len(full_rows) - 1):
            r_a, r_b = int(full_rows[k]), int(full_rows[k + 1])
            if (r_b - r_a) > 100:
                _fill_single_wall_range(r_a, +1)

    im_filled_back = cv2.warpAffine(
        im_filled_r.astype(np.uint8) * 255, M_inv, (diag, diag), flags=cv2.INTER_NEAREST
    ) > 127
    im_filled = im_filled_back[pad_y : pad_y + h, pad_x : pad_x + w] | im_proj
    im_filled = binary_fill_holes(im_filled)

    # Measure 90th-percentile periplasmic/OM distance outside the filled IM body
    dist_outside_im = distance_transform_edt(~im_filled)
    om_outside_dists = dist_outside_im[om_proj & (~im_filled)]
    if len(om_outside_dists) > 0:
        om_margin = float(np.clip(np.percentile(om_outside_dists, 90), margin_min, margin_max))
    else:
        om_margin = float(default_margin)

    # Expand IM body by om_margin to bridge missing OM gaps, union with OM, smooth
    expanded = (dist_outside_im <= om_margin) | om_proj
    expanded = binary_fill_holes(expanded)
    if smooth_sigma > 0:
        smooth_mask = gaussian_filter(expanded.astype(np.float32), sigma=smooth_sigma) >= 0.5
    else:
        smooth_mask = expanded

    if keep_largest_only:
        mlbl, mn = label(smooth_mask)
        if mn > 1:
            mcounts = np.bincount(mlbl.ravel())
            mcounts[0] = 0
            smooth_mask = mlbl == int(np.argmax(mcounts))

    info = {
        "angle_deg": ang_deg,
        "median_im_width_px": med_w,
        "om_margin_px": om_margin,
        "area_px": int(np.count_nonzero(smooth_mask)),
    }
    return smooth_mask, im_proj, om_proj, info


def save_qc_figure(im_proj, om_proj, cell_mask, title, out_png, show=False):
    """Saves a 2-panel 300 DPI QC figure (100 DPI on-screen display if --show)."""
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 5.4), dpi=100)
    rgb = np.zeros((*im_proj.shape, 3), dtype=np.float32)
    rgb[..., 1] = im_proj.astype(np.float32)
    rgb[..., 0] = om_proj.astype(np.float32)
    rgb[..., 2] = om_proj.astype(np.float32)

    axes[0].imshow(rgb)
    if np.any(cell_mask):
        axes[0].contour(cell_mask, levels=[0.5], colors="cyan", linewidths=1.2)
    axes[0].set_title("IM (green) + OM (magenta) + Mask (cyan)", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(cell_mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"2D Cell Mask (area = {int(np.count_nonzero(cell_mask)):,} px)", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if show and os.environ.get("DISPLAY"):
        plt.show()
    plt.close(fig)


def find_im_om_in_dir(folder):
    """Finds 3D IM and OM TIFF stacks directly inside a folder (excluding slices/)."""
    im_files = sorted(glob.glob(os.path.join(folder, "*IM.tiff")) + glob.glob(os.path.join(folder, "*IM.tif")))
    om_files = sorted(glob.glob(os.path.join(folder, "*OM.tiff")) + glob.glob(os.path.join(folder, "*OM.tif")))
    return (im_files[0] if im_files else None), (om_files[0] if om_files else None)


def process_one(im_path, om_path, out_mask_path, args):
    im_stack = tifffile.imread(im_path)
    om_stack = tifffile.imread(om_path) if om_path else None

    cell_mask, im_proj, om_proj, info = build_cell_mask(
        im_stack,
        om_stack=om_stack,
        min_im_speck_px=args.min_im_speck_px,
        margin_min=args.margin_min,
        margin_max=args.margin_max,
        default_margin=args.default_margin,
        smooth_sigma=args.smooth_sigma,
        keep_largest_only=not args.keep_all_components,
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_mask_path)), exist_ok=True)
    tifffile.imwrite(out_mask_path, cell_mask.astype(np.uint8) * 255)
    stem = os.path.splitext(os.path.basename(out_mask_path))[0]
    print(
        f"Saved: {out_mask_path} | shape={cell_mask.shape}, area={info['area_px']:,} px, "
        f"om_margin={info['om_margin_px']:.1f} px, angle={info['angle_deg']:.1f}°"
    )

    if args.qc:
        qc_png = os.path.splitext(out_mask_path)[0] + "_qc.png"
        save_qc_figure(im_proj, om_proj, cell_mask, stem, qc_png, show=args.show)
        print(f"  QC (300 DPI): {qc_png}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate smooth 2D binary cell masks (*_cell_mask.tiff) from 3D IM/OM segmentation TIFF stacks."
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        default=None,
        help="Path to a single Position folder or a parent directory containing Position subfolders.",
    )
    parser.add_argument("--im", dest="im_file", default=None, help="Explicit path to a 3D (or 2D) IM TIFF stack.")
    parser.add_argument("--om", dest="om_file", default=None, help="Optional explicit path to a 3D (or 2D) OM TIFF stack.")
    parser.add_argument("-o", "--output", default=None, help="Output mask path (single-file mode) or output directory.")
    parser.add_argument("--min-im-speck-px", type=int, default=200, help="Min IM connected component size before PCA (default: 200).")
    parser.add_argument("--margin-min", type=float, default=15.0, help="Lower clamp for periplasmic OM margin in px (default: 15).")
    parser.add_argument("--margin-max", type=float, default=65.0, help="Upper clamp for periplasmic OM margin in px (default: 65).")
    parser.add_argument("--default-margin", type=float, default=35.0, help="Fallback OM margin when no exterior OM is present (default: 35).")
    parser.add_argument("--smooth-sigma", type=float, default=15.0, help="Gaussian level-set smoothing sigma in px (default: 15).")
    parser.add_argument("--keep-all-components", action="store_true", help="Keep all connected components instead of only the largest cell body.")
    parser.add_argument("--qc", action="store_true", help="Save a 300 DPI 2-panel QC overlay PNG next to each generated mask.")
    parser.add_argument("--show", action="store_true", help="Display QC figures interactively at 100 DPI (requires --qc).")
    args = parser.parse_args()

    # Mode A: Explicit --im (and optional --om)
    if args.im_file:
        im_path = os.path.abspath(os.path.expanduser(args.im_file))
        om_path = os.path.abspath(os.path.expanduser(args.om_file)) if args.om_file else None
        if args.output:
            out_path = os.path.abspath(os.path.expanduser(args.output))
            if os.path.isdir(out_path):
                stem = os.path.splitext(os.path.basename(im_path))[0]
                out_path = os.path.join(out_path, f"{stem}_cell_mask.tiff")
        else:
            stem = os.path.splitext(os.path.basename(im_path))[0]
            out_path = os.path.join(os.path.dirname(im_path), f"{stem}_cell_mask.tiff")
        process_one(im_path, om_path, out_path, args)
        return

    # Mode B: Single Position folder OR parent folder of Position subfolders
    if not args.input_dir:
        parser.error("Provide either an input_dir (folder/parent directory) or --im <file.tiff>.")

    target = os.path.abspath(os.path.expanduser(args.input_dir))
    if not os.path.isdir(target):
        parser.error(f"Directory not found: {target}")

    im_direct, om_direct = find_im_om_in_dir(target)
    if im_direct:
        pos_name = os.path.basename(target)
        out_dir = os.path.abspath(os.path.expanduser(args.output)) if args.output else target
        out_path = os.path.join(out_dir, f"{pos_name}_cell_mask.tiff")
        process_one(im_direct, om_direct, out_path, args)
        return

    # Batch scan immediate subdirectories
    subdirs = sorted(d for d in glob.glob(os.path.join(target, "*")) if os.path.isdir(d))
    jobs = []
    for d in subdirs:
        im_f, om_f = find_im_om_in_dir(d)
        if im_f:
            jobs.append((d, im_f, om_f))

    if not jobs:
        print(f"No *IM.tif(f) stacks found in {target} or its immediate subdirectories.")
        sys.exit(1)

    print(f"Found {len(jobs)} folder(s) with 3D IM segmentation stacks in {target}:")
    for d, im_f, om_f in jobs:
        pos_name = os.path.basename(d)
        out_dir = os.path.abspath(os.path.expanduser(args.output)) if args.output else d
        out_path = os.path.join(out_dir, f"{pos_name}_cell_mask.tiff")
        process_one(im_f, om_f, out_path, args)


if __name__ == "__main__":
    main()
