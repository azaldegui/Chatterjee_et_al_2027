#!/usr/bin/env python3
"""
correct_image_drift.py

Microscopy Thermal Stage Drift Correction Tool.
Automatically detects whether dark initial camera-noise frames exist (background signal ~100-120 a.u.)
or if excitation is already active from Frame 0, and selects the reference frame accordingly.
Uses Difference of Gaussians (DoG) lowpass filtering to align peak object intensities,
eliminating twitching caused by Z-axis focus shifts.
Applies subpixel translation to original sharp image frames and exports aligned TIFF stacks,
drift trajectory plots, and CSV measurements.

Usage:
    python correct_image_drift.py /path/to/movie.tif
    python correct_image_drift.py /path/to/folder/
    python correct_image_drift.py /path/to/movie.tif -o /path/to/output_dir --upsample 20
    python correct_image_drift.py /path/to/movie.tif --threshold 150 --include-dark
"""

import os
import sys
import glob
import argparse
import numpy as np
import tifffile
import matplotlib.pyplot as plt
from skimage.registration import phase_cross_correlation
from scipy.ndimage import gaussian_filter, median_filter, shift
from tqdm import tqdm
import pandas as pd


def detect_reference_frame(stack, background_threshold=None):
    """
    Determines whether there are dark initial frames (camera noise baseline ~100-120 a.u.)
    and/or partial-exposure laser-ramp transition frames, or if excitation illumination is
    active from Frame 0.

    If `background_threshold` is None (default), uses an adaptive step detection comparing
    the initial frames to the illuminated plateau so stacks with lower mean intensity
    (e.g., ~145 a.u.) are still detected accurately.

    Returns:
        ref_index (int): Index of the reference frame (0 if laser active at Frame 0, or first fully bright frame).
        has_dark_frames (bool): True if dark/transition initial frames were detected and excluded.
        means (np.ndarray): 1D array of mean intensities for all frames.
        dark_indices (list[int]): Indices of pure dark frames (useful for fixed-pattern noise removal during registration).
    """
    means = np.mean(stack, axis=(1, 2))
    n_frames = len(means)

    if background_threshold is not None:
        initial_mean = float(np.mean(means[:min(3, n_frames)]))
        if initial_mean > background_threshold:
            print(f"✓ No dark initial frames detected. Laser excitation active from Frame 0 (initial mean: {initial_mean:.1f} a.u. > threshold {background_threshold:.1f} a.u.).")
            return 0, False, means, []
        bright_indices = np.where(means > background_threshold)[0]
        if len(bright_indices) > 0:
            ref_index = int(bright_indices[0])
            dark_indices = [i for i in range(ref_index) if means[i] <= initial_mean + 0.25 * (means[ref_index] - initial_mean)]
            print(f"✓ Dark initial frames detected (camera noise ~{initial_mean:.1f} a.u.). Laser excitation ON detected at Frame {ref_index} (mean: {means[ref_index]:.1f} a.u.).")
            return ref_index, True, means, dark_indices
        print(f"Notice: Initial mean is {initial_mean:.1f} a.u. and no frame exceeded threshold {background_threshold:.1f}. Using Frame 0 as reference.")
        return 0, False, means, []

    # Adaptive detection: compare initial frames against steady-state illuminated plateau
    if n_frames < 4:
        return 0, False, means, []

    # Steady-state illuminated plateau from the upper half / latter two-thirds of frames
    tail_start = max(1, n_frames // 3)
    plateau_vals = means[tail_start:]
    plateau_median = float(np.median(plateau_vals))
    plateau_mad = float(np.median(np.abs(plateau_vals - plateau_median)))
    plateau_sigma = 1.4826 * plateau_mad

    # Check if Frame 0 is significantly darker than the illuminated plateau
    dark_baseline = float(np.min(means[:min(5, n_frames)]))
    step_size = plateau_median - dark_baseline

    # Require a clear illumination step-up (both absolute > 8 a.u. and well above plateau fluctuation)
    is_dark_start = (
        (plateau_median - means[0]) > max(8.0, 6.0 * plateau_sigma)
        and step_size > max(10.0, 8.0 * plateau_sigma)
    )

    if not is_dark_start:
        print(f"✓ No dark initial frames detected (adaptive). Laser excitation active from Frame 0 (Frame 0 mean: {means[0]:.1f} a.u., plateau: {plateau_median:.1f} a.u.).")
        return 0, False, means, []

    # Threshold at 80% of the step from dark baseline to illuminated plateau so both
    # dark frames AND partial-exposure shutter-ramp transition frames are excluded.
    adaptive_thresh = dark_baseline + 0.80 * step_size
    bright_indices = np.where(means >= adaptive_thresh)[0]

    if len(bright_indices) > 0 and int(bright_indices[0]) > 0:
        ref_index = int(bright_indices[0])
        # Identify pure dark frames (within 20% of dark baseline) for fixed-pattern noise template
        pure_dark_cutoff = dark_baseline + 0.20 * step_size
        dark_indices = [i for i in range(ref_index) if means[i] <= pure_dark_cutoff]
        n_transition = ref_index - len(dark_indices)
        trans_msg = f" + {n_transition} partial transition frame(s)" if n_transition > 0 else ""
        print(
            f"✓ Dark initial frames detected (adaptive threshold: {adaptive_thresh:.1f} a.u.): "
            f"{len(dark_indices)} dark frame(s) (~{dark_baseline:.1f} a.u.){trans_msg}. "
            f"Full illumination starts at Frame {ref_index} (mean: {means[ref_index]:.1f} a.u., plateau: {plateau_median:.1f} a.u.)."
        )
        return ref_index, True, means, dark_indices

    print(f"Notice: Could not isolate bright transition cleanly (Frame 0 mean: {means[0]:.1f} a.u.). Using Frame 0 as reference.")
    return 0, False, means, []


def filter_for_registration(frame, sigma_small=1.0, sigma_large=5.0, dark_template=None):
    """
    Applies optional dark-frame subtraction (to remove stationary camera hot pixels and
    readout banding) followed by Difference of Gaussians (DoG) bandpass filtering to isolate
    object features and suppress Z-focus blur artifacts.
    """
    frame_f32 = frame.astype(np.float32)
    if dark_template is not None:
        frame_f32 = frame_f32 - dark_template
    if sigma_large > sigma_small > 0:
        return gaussian_filter(frame_f32, sigma=sigma_small) - gaussian_filter(frame_f32, sigma=sigma_large)
    elif sigma_small > 0:
        return gaussian_filter(frame_f32, sigma=sigma_small)
    return frame_f32


def correct_drift(
    input_path,
    output_path=None,
    upsample_factor=10,
    sigma_small=1.0,
    sigma_large=5.0,
    background_threshold=None,
    smooth_trajectory=True,
    exclude_dark=True
):
    """
    Performs thermal stage drift correction on a 3D microscopy TIFF stack.
    """
    input_path = os.path.expanduser(input_path)
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    base_dir = os.path.dirname(os.path.abspath(input_path))
    base_name = os.path.splitext(os.path.basename(input_path))[0]

    if output_path is None:
        output_tif = os.path.join(base_dir, f"{base_name}_aligned.tif")
    else:
        output_tif = os.path.expanduser(output_path)
        if os.path.isdir(output_tif):
            output_tif = os.path.join(output_tif, f"{base_name}_aligned.tif")

    print(f"Reading microscopy TIFF stack: {input_path}")
    stack = tifffile.imread(input_path)

    if stack.ndim != 3:
        raise ValueError(f"Expected 3D TIFF stack (Z, Y, X), got shape {stack.shape}")

    n_frames, height, width = stack.shape
    print(f"Stack Dimensions: {n_frames} frames, {height}x{width} pixels, dtype={stack.dtype}")

    # 1. Automatic reference & dark frame detection
    ref_index, has_dark, means, dark_indices = detect_reference_frame(
        stack, background_threshold=background_threshold
    )

    if has_dark and exclude_dark:
        start_index = ref_index
        print(f"Excluding initial {ref_index} dark/transition frame(s). Processing frames {start_index} to {n_frames-1}.")
    else:
        start_index = 0
        print(f"Processing all frames from index {start_index} to {n_frames-1} using Frame {ref_index} as reference.")

    # Build median dark-frame template (used ONLY for registration to remove stationary
    # camera hot pixels and readout stripes; output pixel values remain untouched).
    dark_template = None
    if len(dark_indices) > 0:
        dark_template = np.median(stack[dark_indices], axis=0).astype(np.float32)
        print(f"Using median of {len(dark_indices)} dark frame(s) to suppress fixed-pattern noise during registration.")

    # Filter reference frame for subpixel registration
    ref_filt = filter_for_registration(
        stack[ref_index],
        sigma_small=sigma_small,
        sigma_large=sigma_large,
        dark_template=dark_template,
    )

    valid_frames = list(range(start_index, n_frames))
    n_valid = len(valid_frames)

    raw_shifts_y = []
    raw_shifts_x = []

    print(f"Calculating subpixel drift registration (DoG sigmas={sigma_small},{sigma_large}, upsample={upsample_factor})...")

    # Step 1: Measure drift shifts using filtered frames
    for z in tqdm(valid_frames, desc="Registering frames"):
        if z == ref_index:
            dy, dx = 0.0, 0.0
        else:
            curr_filt = filter_for_registration(
                stack[z],
                sigma_small=sigma_small,
                sigma_large=sigma_large,
                dark_template=dark_template,
            )

            shift_vector, _, _ = phase_cross_correlation(
                ref_filt,
                curr_filt,
                upsample_factor=upsample_factor,
                normalization=None
            )
            dy, dx = float(shift_vector[0]), float(shift_vector[1])

        raw_shifts_y.append(dy)
        raw_shifts_x.append(dx)

    # Step 2: Smooth trajectory to eliminate any residual Z-focus twitching outliers
    # Use mode='nearest' so endpoints are not artificially pulled toward 0.
    if smooth_trajectory and n_valid >= 7:
        print("Applying trajectory smoothing to filter Z-focus jitter...")
        kernel_size = 7 if n_valid >= 7 else (5 if n_valid >= 5 else 3)
        final_shifts_y = median_filter(np.asarray(raw_shifts_y, dtype=np.float64), size=kernel_size, mode="nearest")
        final_shifts_x = median_filter(np.asarray(raw_shifts_x, dtype=np.float64), size=kernel_size, mode="nearest")
    else:
        final_shifts_y = np.asarray(raw_shifts_y, dtype=np.float64)
        final_shifts_x = np.asarray(raw_shifts_x, dtype=np.float64)

    # Step 3: Apply subpixel shifts to original sharp image frames
    aligned_stack = np.zeros((n_valid, height, width), dtype=stack.dtype)
    print("Applying subpixel translation to original sharp image frames...")

    for i, z in enumerate(tqdm(valid_frames, desc="Shifting frames")):
        dy = final_shifts_y[i]
        dx = final_shifts_x[i]

        if abs(dy) < 1e-4 and abs(dx) < 1e-4:
            aligned_stack[i] = stack[z].copy()
        else:
            aligned_stack[i] = shift(
                stack[z],
                shift=(dy, dx),
                order=1,
                mode='nearest'
            ).astype(stack.dtype)

    # Save aligned TIFF stack
    use_bigtiff = (n_valid * height * width * 2) > (3.8 * 1024**3)
    tifffile.imwrite(output_tif, aligned_stack, photometric='minisblack', bigtiff=use_bigtiff)
    print(f"✓ Aligned TIFF stack saved: {output_tif}")

    # Export CSV drift data
    csv_path = os.path.join(base_dir, f"{base_name}_drift_data.csv")
    df_drift = pd.DataFrame({
        'Frame_Index': valid_frames,
        'Mean_Intensity': means[valid_frames],
        'Drift_Y_px': final_shifts_y,
        'Drift_X_px': final_shifts_x,
        'Raw_Drift_Y_px': raw_shifts_y,
        'Raw_Drift_X_px': raw_shifts_x,
        'Total_Drift_px': np.hypot(final_shifts_y, final_shifts_x)
    })
    df_drift.to_csv(csv_path, index=False)
    print(f"✓ Drift data CSV saved: {csv_path}")

    # Plot & save drift trajectory figure
    png_path = os.path.join(base_dir, f"{base_name}_drift_plot.png")
    svg_path = os.path.join(base_dir, f"{base_name}_drift_plot.svg")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), dpi=150, sharex=True)

    ax1.plot(valid_frames, final_shifts_x, label="Drift X (dx)", color="#1f77b4", linewidth=1.5)
    ax1.plot(valid_frames, final_shifts_y, label="Drift Y (dy)", color="#ff7f0e", linewidth=1.5)
    ax1.axvline(x=ref_index, color="red", linestyle="--", alpha=0.7, label=f"Ref Frame ({ref_index})")
    ax1.set_ylabel("Drift Shift (pixels)", fontsize=11)
    ax1.set_title(f"Thermal Stage Drift Correction: {base_name}", fontsize=12, pad=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="best", frameon=True, fontsize=9)

    ax2.plot(range(n_frames), means, color="green", linewidth=1.2, label="Mean Intensity")
    ax2.axvline(x=ref_index, color="red", linestyle="--", alpha=0.7, label="Reference Frame")
    ax2.set_xlabel("Frame Index", fontsize=11)
    ax2.set_ylabel("Mean Intensity (a.u.)", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="best", frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"✓ Drift trajectory plots saved: {png_path}\n")
    return output_tif


def main():
    parser = argparse.ArgumentParser(description="Thermal Stage Drift Correction for Microscopy Time Series TIFFs.")
    parser.add_argument("input", nargs="*", default=["."], help="Path to input .tif file(s) or directory (default: current directory).")
    parser.add_argument("-o", "--output", help="Output directory or file path.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional fixed laser-on intensity threshold. If omitted, uses adaptive dark/transition frame detection.")
    parser.add_argument("--sigma-small", type=float, default=1.0, help="Small Gaussian sigma for object enhancement (default: 1.0).")
    parser.add_argument("--sigma-large", type=float, default=5.0, help="Large Gaussian sigma for background suppression (default: 5.0).")
    parser.add_argument("--upsample", type=int, default=10, help="Subpixel upsampling factor for registration (default: 10).")
    parser.add_argument("--no-smooth", action="store_true", help="Disable trajectory median smoothing.")
    parser.add_argument("--include-dark", action="store_true", help="Include dark initial frames in output stack instead of excluding them.")

    args = parser.parse_args()

    file_list = []
    for item in args.input:
        expanded = os.path.expanduser(item)
        if os.path.isdir(expanded):
            candidates = sorted(glob.glob(os.path.join(expanded, "*_TL_*.tif")))
            candidates.extend(sorted(glob.glob(os.path.join(expanded, "*.tif"))))
            file_list.extend(f for f in candidates if not os.path.splitext(f)[0].endswith("_aligned"))
        elif "*" in expanded or "?" in expanded:
            file_list.extend(sorted(glob.glob(expanded)))
        elif os.path.isfile(expanded):
            file_list.append(expanded)

    file_list = list(dict.fromkeys(file_list))

    if not file_list:
        print("Error: No valid .tif microscopy files found.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(file_list)} file(s) to process for drift correction.")

    for fpath in file_list:
        try:
            correct_drift(
                fpath,
                output_path=args.output,
                background_threshold=args.threshold,
                sigma_small=args.sigma_small,
                sigma_large=args.sigma_large,
                upsample_factor=args.upsample,
                smooth_trajectory=not args.no_smooth,
                exclude_dark=not args.include_dark
            )
        except Exception as e:
            print(f"Error processing {fpath}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
