#!/usr/bin/env python3
"""
background_subtract_2gauss.py

Background subtraction for microscopy TIFF images using a 2-Gaussian fit to the
pixel intensity histogram.

Method:
1. Build a histogram of pixel intensities (optionally excluding extreme high
   outliers via upper percentile clipping so bright spots don't compress the
   background peak).
2. Fit a sum of two Gaussians to the histogram:
       f(x) = A1 * exp(-((x - mu1)^2) / (2 * sigma1^2))
            + A2 * exp(-((x - mu2)^2) / (2 * sigma2^2))
3. Identify the lower-intensity Gaussian (min(mu1, mu2)) as the background peak.
4. Subtract (mu_bg + n_sigma * sigma_bg) from the image (default: n_sigma = 1.0),
   clipping negative values to 0 (unless --allow-negative is passed).
5. Save the background-corrected image as '<stem>_bgcorr.tif'.

Usage examples:
    python background_subtract_2gauss.py image.tif
    python background_subtract_2gauss.py /path/to/folder/ --plot
    python background_subtract_2gauss.py img1.tif img2.tif --n-sigma 1.0 --bins 256
    python background_subtract_2gauss.py stack.tif --per-slice --plot
"""

import argparse
import glob
import os
import sys
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.signal import find_peaks


def two_gaussians(x, a1, mu1, sigma1, a2, mu2, sigma2):
    """Sum of two Gaussian functions."""
    g1 = a1 * np.exp(-0.5 * ((x - mu1) / sigma1) ** 2)
    g2 = a2 * np.exp(-0.5 * ((x - mu2) / sigma2) ** 2)
    return g1 + g2


def single_gaussian(x, a, mu, sigma):
    """Single Gaussian function."""
    return a * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _estimate_fwhm_sigma(bin_centers, counts, peak_idx):
    """Estimate Gaussian sigma from half-maximum width around a peak."""
    peak_val = counts[peak_idx]
    half_val = 0.5 * peak_val

    left = peak_idx
    while left > 0 and counts[left] > half_val:
        left -= 1

    right = peak_idx
    while right < len(counts) - 1 and counts[right] > half_val:
        right += 1

    width = bin_centers[right] - bin_centers[left]
    if width <= 0:
        width = (bin_centers[-1] - bin_centers[0]) * 0.05
    return max(width / 2.35482, (bin_centers[1] - bin_centers[0]) * 0.5)


def _generate_initial_guesses(values, bin_centers, counts):
    """
    Generate multiple plausible initial guesses for (a1, mu1, s1, a2, mu2, s2)
    to avoid curve_fit local minima across diverse microscopy intensity profiles.
    """
    guesses = []
    hist_range = bin_centers[-1] - bin_centers[0]
    bin_w = bin_centers[1] - bin_centers[0]
    min_s = max(bin_w * 0.5, hist_range * 1e-4)

    smooth = gaussian_filter1d(counts.astype(np.float64), sigma=1.5)
    peaks, props = find_peaks(smooth, prominence=max(smooth.max() * 0.01, 1.0))

    # Guess 1: Peak-based initialization
    if len(peaks) >= 2:
        # Sort top peaks by height, take two strongest, then order by intensity
        top2 = peaks[np.argsort(smooth[peaks])[-2:]]
        top2 = np.sort(top2)
        p1, p2 = int(top2[0]), int(top2[1])
        mu1, mu2 = float(bin_centers[p1]), float(bin_centers[p2])
        a1, a2 = float(max(counts[p1], 1.0)), float(max(counts[p2], 1.0))
        s1 = max(_estimate_fwhm_sigma(bin_centers, smooth, p1), min_s)
        s2 = max(_estimate_fwhm_sigma(bin_centers, smooth, p2), min_s)
        guesses.append([a1, mu1, s1, a2, mu2, s2])

    # Guess 2: Dominant mode as background + upper-tail as second Gaussian
    mode_idx = int(np.argmax(smooth))
    mu1 = float(bin_centers[mode_idx])
    a1 = float(max(counts[mode_idx], 1.0))
    s1 = max(_estimate_fwhm_sigma(bin_centers, smooth, mode_idx), min_s)

    upper = values[values > mu1 + 1.5 * s1]
    if upper.size > 10:
        mu2 = float(np.median(upper))
        s2 = max(float(np.std(upper)), s1, min_s)
    else:
        mu2 = min(float(bin_centers[-1]), mu1 + 3.0 * s1)
        s2 = max(2.0 * s1, min_s)
    idx2 = int(np.argmin(np.abs(bin_centers - mu2)))
    a2 = float(max(counts[idx2], a1 * 0.1, 1.0))
    guesses.append([a1, mu1, s1, a2, mu2, s2])

    # Guess 3: Quantile split (25th and 75th percentiles)
    q25, q50, q75 = np.percentile(values, [25, 50, 75])
    low_vals = values[values <= q50]
    high_vals = values[values > q50]
    if low_vals.size > 5 and high_vals.size > 5:
        mu1_q = float(np.mean(low_vals))
        s1_q = max(float(np.std(low_vals)), min_s)
        mu2_q = float(np.mean(high_vals))
        s2_q = max(float(np.std(high_vals)), min_s)
        idx1_q = int(np.argmin(np.abs(bin_centers - mu1_q)))
        idx2_q = int(np.argmin(np.abs(bin_centers - mu2_q)))
        a1_q = float(max(counts[idx1_q], 1.0))
        a2_q = float(max(counts[idx2_q], 1.0))
        guesses.append([a1_q, mu1_q, s1_q, a2_q, mu2_q, s2_q])

    # Guess 4: Broad second component shifted slightly right of mode
    mu2_b = min(float(bin_centers[-1]), mu1 + 2.0 * s1)
    s2_b = max(3.0 * s1, hist_range * 0.15, min_s)
    guesses.append([a1 * 0.85, mu1, s1, max(a1 * 0.15, 1.0), mu2_b, s2_b])

    return guesses


def fit_two_gaussians_to_image(
    image,
    bins=256,
    min_percentile=0.0,
    max_percentile=99.5,
    ignore_zeros=False,
):
    """
    Build an intensity histogram of `image` and fit a 2-Gaussian model.

    Returns a dictionary containing histogram data, fitted parameters for both
    Gaussians (ordered so component 1 has the lower mean), and goodness-of-fit R^2.
    """
    vals = image.ravel().astype(np.float64)
    vals = vals[np.isfinite(vals)]
    if ignore_zeros:
        vals = vals[vals != 0]

    if vals.size == 0:
        raise ValueError("No valid pixel values available for histogram fitting.")

    lo = float(np.percentile(vals, min_percentile))
    hi = float(np.percentile(vals, max_percentile))
    if hi <= lo:
        lo, hi = float(vals.min()), float(vals.max())
    if hi <= lo:
        raise ValueError(f"Image has constant pixel intensity ({lo}); cannot fit 2-Gaussian model.")

    hist_vals = vals[(vals >= lo) & (vals <= hi)]
    if np.issubdtype(image.dtype, np.integer):
        lo_i = int(np.floor(lo))
        hi_i = int(np.ceil(hi))
        span = hi_i - lo_i + 1
        step = max(1, int(np.round(span / float(bins))))
        n_bins_int = max(2, int(np.ceil(span / float(step))))
        bin_edges = lo_i - 0.5 + np.arange(n_bins_int + 1, dtype=np.float64) * step
        counts, bin_edges = np.histogram(hist_vals, bins=bin_edges)
    else:
        counts, bin_edges = np.histogram(hist_vals, bins=bins, range=(lo, hi))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    counts_f = counts.astype(np.float64)

    lo_fit = float(bin_edges[0])
    hi_fit = float(bin_edges[-1])
    hist_range = hi_fit - lo_fit
    bin_w = bin_centers[1] - bin_centers[0]
    max_c = float(counts_f.max())

    lower_bounds = [0.0, lo_fit, max(bin_w * 0.25, hist_range * 1e-5), 0.0, lo_fit, max(bin_w * 0.25, hist_range * 1e-5)]
    upper_bounds = [max_c * 3.0, hi_fit, hist_range * 2.0, max_c * 3.0, hi_fit, hist_range * 2.0]

    guesses = _generate_initial_guesses(hist_vals, bin_centers, counts_f)

    best_popt = None
    best_rss = np.inf

    for p0 in guesses:
        # Clamp initial guess strictly inside bounds
        p0_clamped = [
            float(np.clip(v, lb + 1e-9 * max(abs(ub - lb), 1.0), ub - 1e-9 * max(abs(ub - lb), 1.0)))
            for v, lb, ub in zip(p0, lower_bounds, upper_bounds)
        ]
        try:
            popt, _ = curve_fit(
                two_gaussians,
                bin_centers,
                counts_f,
                p0=p0_clamped,
                bounds=(lower_bounds, upper_bounds),
                maxfev=20000,
            )
            pred = two_gaussians(bin_centers, *popt)
            rss = float(np.sum((counts_f - pred) ** 2))
            if rss < best_rss:
                best_rss = rss
                best_popt = popt
        except Exception:
            continue

    if best_popt is None:
        raise RuntimeError("2-Gaussian curve_fit failed to converge for all initializations.")

    a1, mu1, s1, a2, mu2, s2 = [float(x) for x in best_popt]
    s1, s2 = abs(s1), abs(s2)

    # Order components so component 1 (background) represents the lower-intensity
    # distribution within the histogram domain (handles broad right-tail Gaussians
    # whose center sits near the lower boundary).
    g1_vals = single_gaussian(bin_centers, a1, mu1, s1)
    g2_vals = single_gaussian(bin_centers, a2, mu2, s2)
    eff_mu1 = float(np.sum(bin_centers * g1_vals) / np.sum(g1_vals)) if np.sum(g1_vals) > 0 else mu1
    eff_mu2 = float(np.sum(bin_centers * g2_vals) / np.sum(g2_vals)) if np.sum(g2_vals) > 0 else mu2

    if eff_mu2 < eff_mu1:
        a1, mu1, s1, a2, mu2, s2 = a2, mu2, s2, a1, mu1, s1

    fitted = two_gaussians(bin_centers, a1, mu1, s1, a2, mu2, s2)
    ss_tot = float(np.sum((counts_f - np.mean(counts_f)) ** 2))
    r2 = 1.0 - (best_rss / ss_tot) if ss_tot > 0 else 1.0

    return {
        "bin_centers": bin_centers,
        "bin_edges": bin_edges,
        "counts": counts_f,
        "fitted": fitted,
        "a_bg": a1,
        "mu_bg": mu1,
        "sigma_bg": s1,
        "a_sig": a2,
        "mu_sig": mu2,
        "sigma_sig": s2,
        "r2": r2,
        "hist_range": (lo, hi),
    }


def subtract_background_array(image, subtract_value, allow_negative=False, out_dtype=None):
    """Subtract scalar `subtract_value` from `image` and cast safely."""
    corrected = image.astype(np.float64) - float(subtract_value)

    if not allow_negative:
        corrected = np.clip(corrected, 0.0, None)

    if out_dtype is None:
        if allow_negative and np.issubdtype(image.dtype, np.unsignedinteger):
            target_dtype = np.float32
        else:
            target_dtype = image.dtype
    else:
        target_dtype = np.dtype(out_dtype)

    if np.issubdtype(target_dtype, np.integer):
        info = np.iinfo(target_dtype)
        corrected = np.clip(np.rint(corrected), info.min, info.max).astype(target_dtype)
    else:
        corrected = corrected.astype(target_dtype)

    return corrected


def save_fit_plot(fit_result, subtract_value, n_sigma, plot_path, title=""):
    """Save a diagnostic plot of the pixel histogram and 2-Gaussian fit."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = fit_result["bin_centers"]
    counts = fit_result["counts"]
    g_bg = single_gaussian(x, fit_result["a_bg"], fit_result["mu_bg"], fit_result["sigma_bg"])
    g_sig = single_gaussian(x, fit_result["a_sig"], fit_result["mu_sig"], fit_result["sigma_sig"])

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    bin_w = x[1] - x[0]
    ax.bar(x, counts, width=bin_w, color="#b0c4de", alpha=0.7, label="Pixel histogram")
    ax.plot(x, fit_result["fitted"], "k-", lw=2.0, label=f"2-Gaussian fit ($R^2$={fit_result['r2']:.4f})")
    ax.plot(
        x, g_bg, "--", color="#1f77b4", lw=1.8,
        label=f"Background G1 ($\\mu$={fit_result['mu_bg']:.2f}, $\\sigma$={fit_result['sigma_bg']:.2f})",
    )
    ax.plot(
        x, g_sig, "--", color="#ff7f0e", lw=1.8,
        label=f"Signal G2 ($\\mu$={fit_result['mu_sig']:.2f}, $\\sigma$={fit_result['sigma_sig']:.2f})",
    )
    ax.axvline(fit_result["mu_bg"], color="#1f77b4", ls=":", lw=1.5, label=f"$\\mu_{{bg}}$ = {fit_result['mu_bg']:.2f}")
    ax.axvline(
        subtract_value, color="#d62728", ls="-.", lw=1.8,
        label=f"Subtract ($\\mu_{{bg}} + {n_sigma:g}\\sigma_{{bg}}$) = {subtract_value:.2f}",
    )

    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Pixel Count")
    ax.set_title(title or "2-Gaussian Histogram Background Fit")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)


def process_image(
    input_path,
    output_dir=None,
    n_sigma=1.0,
    bins=256,
    min_percentile=0.0,
    max_percentile=99.5,
    ignore_zeros=False,
    allow_negative=False,
    out_dtype=None,
    per_slice=False,
    save_plot=True,
    plot_subdir="bgcorr",
):
    """Run 2-Gaussian histogram background subtraction on a single TIFF file."""
    input_path = os.path.abspath(os.path.expanduser(input_path))
    filename = os.path.basename(input_path)
    stem, _ = os.path.splitext(filename)

    if stem.endswith("_bgcorr"):
        print(f"Skipping already corrected file: {filename}")
        return None

    out_folder = os.path.abspath(os.path.expanduser(output_dir)) if output_dir else os.path.dirname(input_path)
    os.makedirs(out_folder, exist_ok=True)
    output_path = os.path.join(out_folder, f"{stem}_bgcorr.tif")

    plot_folder = os.path.join(out_folder, plot_subdir) if plot_subdir else out_folder
    if save_plot:
        os.makedirs(plot_folder, exist_ok=True)

    img = tifffile.imread(input_path)

    if img.ndim == 3 and per_slice:
        corrected_slices = []
        print(f"\nProcessing {filename} (3D stack shape={img.shape}, dtype={img.dtype}, per-slice mode):")
        for idx in range(img.shape[0]):
            sl = img[idx]
            fit = fit_two_gaussians_to_image(
                sl,
                bins=bins,
                min_percentile=min_percentile,
                max_percentile=max_percentile,
                ignore_zeros=ignore_zeros,
            )
            sub_val = fit["mu_bg"] + n_sigma * fit["sigma_bg"]
            corr_sl = subtract_background_array(sl, sub_val, allow_negative=allow_negative, out_dtype=out_dtype)
            corrected_slices.append(corr_sl)
            print(
                f"  Slice {idx:03d}: mu_bg={fit['mu_bg']:.3f}, sigma_bg={fit['sigma_bg']:.3f}, "
                f"subtract={sub_val:.3f} | mu_2={fit['mu_sig']:.3f}, sigma_2={fit['sigma_sig']:.3f}, "
                f"R^2={fit['r2']:.4f}"
            )
            if save_plot:
                plot_path = os.path.join(plot_folder, f"{stem}_slice{idx:03d}_bgcorr_fit.png")
                save_fit_plot(fit, sub_val, n_sigma, plot_path, title=f"{filename} (slice {idx})")
        corrected = np.stack(corrected_slices, axis=0)
    else:
        fit = fit_two_gaussians_to_image(
            img,
            bins=bins,
            min_percentile=min_percentile,
            max_percentile=max_percentile,
            ignore_zeros=ignore_zeros,
        )
        sub_val = fit["mu_bg"] + n_sigma * fit["sigma_bg"]
        corrected = subtract_background_array(img, sub_val, allow_negative=allow_negative, out_dtype=out_dtype)
        print(
            f"{filename} (shape={img.shape}, dtype={img.dtype} -> {corrected.dtype}): "
            f"mu_bg={fit['mu_bg']:.3f}, sigma_bg={fit['sigma_bg']:.3f}, "
            f"subtract={sub_val:.3f} | mu_2={fit['mu_sig']:.3f}, sigma_2={fit['sigma_sig']:.3f}, "
            f"R^2={fit['r2']:.4f}"
        )
        if save_plot:
            plot_path = os.path.join(plot_folder, f"{stem}_bgcorr_fit.png")
            save_fit_plot(fit, sub_val, n_sigma, plot_path, title=filename)

    tifffile.imwrite(output_path, corrected)
    print(f"  Saved: {output_path}")
    if save_plot:
        print(f"  Plot dir: {plot_folder}")
    return output_path


def collect_input_files(targets, recursive=False, pattern="*.tif*"):
    """Expand file paths, globs, and directories into a sorted list of TIFF files."""
    files = []
    seen = set()

    def add_if_tiff(path):
        ap = os.path.abspath(path)
        low = ap.lower()
        if os.path.isfile(ap) and (low.endswith(".tif") or low.endswith(".tiff")):
            if not os.path.splitext(os.path.basename(ap))[0].endswith("_bgcorr"):
                if ap not in seen:
                    seen.add(ap)
                    files.append(ap)

    for target in targets:
        expanded = os.path.expanduser(target)
        if os.path.isfile(expanded):
            add_if_tiff(expanded)
        elif os.path.isdir(expanded):
            search = os.path.join(expanded, "**", pattern) if recursive else os.path.join(expanded, pattern)
            for match in sorted(glob.glob(search, recursive=recursive)):
                add_if_tiff(match)
        else:
            matches = sorted(glob.glob(expanded, recursive=recursive))
            if not matches:
                print(f"Warning: No files matched '{target}'", file=sys.stderr)
            for match in matches:
                add_if_tiff(match)

    return files


def parse_args():
    parser = argparse.ArgumentParser(
        description="Background subtraction via 2-Gaussian histogram fitting. "
                    "Subtracts (mu_bg + n_sigma * sigma_bg) and saves '<stem>_bgcorr.tif'."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Input TIFF file(s), glob pattern(s), or directory(ies).",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default=None,
        help="Optional output directory (default: same directory as each input image).",
    )
    parser.add_argument(
        "--n-sigma",
        type=float,
        default=1.0,
        help="Number of background standard deviations above mu_bg to subtract (default: 1.0).",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=256,
        help="Number of histogram bins (default: 256).",
    )
    parser.add_argument(
        "--min-percentile",
        type=float,
        default=0.0,
        help="Lower intensity percentile for histogram range (default: 0.0).",
    )
    parser.add_argument(
        "--max-percentile",
        type=float,
        default=99.5,
        help="Upper intensity percentile for histogram range to prevent hot pixels from compressing bins (default: 99.5).",
    )
    parser.add_argument(
        "--ignore-zeros",
        action="store_true",
        help="Exclude exact 0-valued pixels when fitting the histogram (useful for zero-padded images).",
    )
    parser.add_argument(
        "--allow-negative",
        action="store_true",
        help="Do not clip negative values to 0 after subtraction (promotes unsigned int inputs to float32).",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["uint8", "uint16", "uint32", "int16", "int32", "float32", "float64"],
        help="Force output TIFF data type (default: preserve input dtype).",
    )
    parser.add_argument(
        "--per-slice",
        action="store_true",
        help="For 3D stacks (Z/C/T, H, W), fit and subtract background independently for each slice.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        default=True,
        help="Save diagnostic histogram + 2-Gaussian fit PNGs into the plot subfolder (enabled by default).",
    )
    parser.add_argument(
        "--no-plot",
        dest="plot",
        action="store_false",
        help="Disable saving diagnostic fit PNGs.",
    )
    parser.add_argument(
        "--plot-subdir",
        default="bgcorr",
        help="Subfolder inside the output directory for diagnostic fit PNGs (default: 'bgcorr').",
    )
    parser.add_argument(
        "-r", "--recursive",
        action="store_true",
        help="Search directories recursively for TIFF files.",
    )
    parser.add_argument(
        "--pattern",
        default="*.tif*",
        help="Filename glob pattern when searching directories (default: '*.tif*').",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    files = collect_input_files(args.inputs, recursive=args.recursive, pattern=args.pattern)
    if not files:
        print("No matching TIFF files found.", file=sys.stderr)
        sys.exit(1)

    n_ok = 0
    for fpath in files:
        try:
            res = process_image(
                fpath,
                output_dir=args.output_dir,
                n_sigma=args.n_sigma,
                bins=args.bins,
                min_percentile=args.min_percentile,
                max_percentile=args.max_percentile,
                ignore_zeros=args.ignore_zeros,
                allow_negative=args.allow_negative,
                out_dtype=args.dtype,
                per_slice=args.per_slice,
                save_plot=args.plot,
                plot_subdir=args.plot_subdir,
            )
            if res is not None:
                n_ok += 1
        except Exception as exc:
            print(f"ERROR processing {fpath}: {exc}", file=sys.stderr)

    print(f"\nDone. Processed {n_ok}/{len(files)} file(s).")


if __name__ == "__main__":
    main()
