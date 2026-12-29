#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_percent_om_vs_scaled_fl.py

Plots % Outer Membrane Volume [100 * OM / (IM + OM)] against searchmap-scaled
average LipidTox fluorescence intensity across Rep 1 and Rep 2 from
rep1_rep2_combined_scaled_fluorescence.csv.

Computes full ordinary least-squares (OLS) linear regression statistics via
scipy.stats.linregress (slope ± SE, y-intercept ± SE, 95% CIs, H0: b=0 test,
residual SE, RMSE, Pearson r, R², and Spearman rho), optionally draws the
95% confidence band, displays at 100 DPI (with --show), and saves publication-ready
300 DPI PNG + SVG figures plus a fit-statistics summary text file.

Usage:
    python plot_percent_om_vs_scaled_fl.py /path/to/rep1_rep2_combined_scaled_fluorescence.csv
    python plot_percent_om_vs_scaled_fl.py data.csv --out-dir ./figures --show
    python plot_percent_om_vs_scaled_fl.py data.csv --swap-axes --color --no-ci
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

if not os.environ.get("DISPLAY") or "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt


def compute_ols_stats(x, y):
    """Returns full OLS linear regression statistics with SEs and 95% CIs."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    dof = n - 2
    res = stats.linregress(x, y)
    rho, p_rho = stats.spearmanr(x, y)

    y_hat = res.slope * x + res.intercept
    resid = y - y_hat
    rss = float(np.sum(resid ** 2))
    s_err = float(np.sqrt(rss / dof)) if dof > 0 else np.nan
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))

    t_crit = float(stats.t.ppf(0.975, dof)) if dof > 0 else np.nan
    ci_m = (res.slope - t_crit * res.stderr, res.slope + t_crit * res.stderr)
    ci_b = (res.intercept - t_crit * res.intercept_stderr, res.intercept + t_crit * res.intercept_stderr)
    t_b = float(res.intercept / res.intercept_stderr) if res.intercept_stderr > 0 else np.nan
    p_b = float(2.0 * stats.t.sf(abs(t_b), dof)) if dof > 0 else np.nan

    return {
        "n": n,
        "dof": dof,
        "slope": float(res.slope),
        "slope_se": float(res.stderr),
        "slope_ci95": ci_m,
        "intercept": float(res.intercept),
        "intercept_se": float(res.intercept_stderr),
        "intercept_ci95": ci_b,
        "intercept_t": t_b,
        "intercept_p": p_b,
        "r": float(res.rvalue),
        "r2": float(res.rvalue ** 2),
        "p": float(res.pvalue),
        "spearman_rho": float(rho),
        "spearman_p": float(p_rho),
        "residual_se": s_err,
        "rmse": rmse,
        "mae": mae,
        "x_mean": float(np.mean(x)),
        "s_xx": float(np.sum((x - np.mean(x)) ** 2)),
        "t_crit": t_crit,
    }


def format_stats_block(label, st):
    lines = [
        f"=== {label} (n={st['n']}, df={st['dof']}) ===",
        f"  Equation:       y = ({st['slope']:.4f} ± {st['slope_se']:.4f}) * x + ({st['intercept']:.4f} ± {st['intercept_se']:.4f})",
        f"  Slope m:        {st['slope']:.4f} ± {st['slope_se']:.4f} (SE), 95% CI [{st['slope_ci95'][0]:.4f}, {st['slope_ci95'][1]:.4f}]",
        f"  Y-intercept b:  {st['intercept']:.4f} ± {st['intercept_se']:.4f} (SE), 95% CI [{st['intercept_ci95'][0]:.4f}, {st['intercept_ci95'][1]:.4f}]",
        f"    H0 (b = 0):   t = {st['intercept_t']:.3f}, p = {st['intercept_p']:.4g}",
        f"  Fit error:      Residual SE (s_e) = {st['residual_se']:.4f} | RMSE = {st['rmse']:.4f} | MAE = {st['mae']:.4f}",
        f"  Correlation:    Pearson r = {st['r']:.4f} (R² = {st['r2']:.4f}, p = {st['p']:.4e}) | Spearman rho = {st['spearman_rho']:.4f} (p = {st['spearman_p']:.4e})",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Plot % Outer Membrane Volume vs. Scaled Average LipidTox Fluorescence with OLS fit & standard errors."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="rep1_rep2_combined_scaled_fluorescence.csv",
        help="Path to rep1_rep2_combined_scaled_fluorescence.csv (default: ./rep1_rep2_combined_scaled_fluorescence.csv).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (defaults to the CSV's directory).",
    )
    parser.add_argument(
        "--prefix",
        default="rep1_rep2_percent_om_vs_scaled_avg_fluorescence",
        help="Output filename prefix.",
    )
    parser.add_argument("--swap-axes", action="store_true", help="Put Fluorescence on X-axis and % OM on Y-axis.")
    parser.add_argument("--no-fit", action="store_true", help="Omit OLS linear trendline and statistics text.")
    parser.add_argument("--no-ci", action="store_true", help="Omit shaded 95%% confidence band around the OLS fit.")
    parser.add_argument("--no-zero-origin", action="store_true", help="Auto-scale axes to data range instead of starting at (0, 0).")
    parser.add_argument("--no-legend", action="store_true", help="Omit replicate legend.")
    parser.add_argument("--color", action="store_true", help="Use blue/orange replicate colors instead of black/gray.")
    parser.add_argument("--show", action="store_true", help="Display interactive figure at 100 DPI.")
    args = parser.parse_args()

    csv_path = os.path.abspath(os.path.expanduser(args.csv_path))
    out_dir = os.path.abspath(os.path.expanduser(args.out_dir)) if args.out_dir else os.path.dirname(csv_path)
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    om_pct = df["om_percent_of_total"].values.astype(np.float64)
    fl_scaled = df["scaled_avg_fluorescence_cell_mask"].values.astype(np.float64)

    x_all, y_all = (fl_scaled, om_pct) if args.swap_axes else (om_pct, fl_scaled)
    pooled_st = compute_ols_stats(x_all, y_all)

    axis_desc = "% OM (y) vs Scaled Fluorescence (x)" if args.swap_axes else "Scaled Fluorescence (y) vs % OM (x)"
    blocks = [f"Source CSV: {csv_path}", format_stats_block(f"Pooled: {axis_desc}", pooled_st)]
    for rep_name in ["Rep 1", "Rep 2"]:
        sub = df[df["rep"] == rep_name]
        if len(sub) >= 3:
            xs = sub["scaled_avg_fluorescence_cell_mask"].values if args.swap_axes else sub["om_percent_of_total"].values
            ys = sub["om_percent_of_total"].values if args.swap_axes else sub["scaled_avg_fluorescence_cell_mask"].values
            blocks.append(format_stats_block(f"{rep_name}: {axis_desc}", compute_ols_stats(xs, ys)))

    report_text = "\n\n".join(blocks) + "\n"
    print(report_text)

    stats_out = os.path.join(out_dir, f"{args.prefix}_fit_stats.txt")
    with open(stats_out, "w") as fh:
        fh.write(report_text)

    # 100 DPI display figure, saved at 300 DPI
    fig, ax = plt.subplots(figsize=(5.0, 4.1), dpi=100)

    styles = {
        "Rep 1": ("#1f77b4" if args.color else "#000000", f"Rep 1 (n={int((df['rep'] == 'Rep 1').sum())})"),
        "Rep 2": ("#ff7f0e" if args.color else "#9e9e9e", f"Rep 2 (n={int((df['rep'] == 'Rep 2').sum())})"),
    }

    for rep_name in ["Rep 1", "Rep 2"]:
        sub = df[df["rep"] == rep_name]
        xs = sub["scaled_avg_fluorescence_cell_mask"].values if args.swap_axes else sub["om_percent_of_total"].values
        ys = sub["om_percent_of_total"].values if args.swap_axes else sub["scaled_avg_fluorescence_cell_mask"].values
        col, lbl = styles[rep_name]
        ax.scatter(
            xs, ys, s=64, color=col, edgecolor="black", linewidth=0.9, label=lbl, zorder=3
        )

    if not args.no_fit:
        x_start = float(x_all.min()) if args.no_zero_origin else 0.0
        x_line = np.linspace(x_start, float(x_all.max()), 250)
        y_line = pooled_st["slope"] * x_line + pooled_st["intercept"]

        if not args.no_ci:
            se_fit = pooled_st["residual_se"] * np.sqrt(
                1.0 / pooled_st["n"] + ((x_line - pooled_st["x_mean"]) ** 2) / pooled_st["s_xx"]
            )
            ci_half = pooled_st["t_crit"] * se_fit
            ax.fill_between(
                x_line, y_line - ci_half, y_line + ci_half,
                color="#888888", alpha=0.22, edgecolor="none", zorder=1,
            )

        ax.plot(x_line, y_line, color="black", linestyle="--", linewidth=1.4, zorder=2)

        p_val = pooled_st["p"]
        exp = int(np.floor(np.log10(max(p_val, 1e-300))))
        mant = p_val / (10.0 ** exp)
        p_str = f"{mant:.2f} \\times 10^{{{exp}}}" if p_val < 1e-3 else f"{p_val:.4f}"
        stat_txt = (
            f"$y = ({pooled_st['slope']:.2f} \\pm {pooled_st['slope_se']:.2f})x"
            f" + ({pooled_st['intercept']:.1f} \\pm {pooled_st['intercept_se']:.1f})$\n"
            f"$r = {pooled_st['r']:.2f}$, $R^2 = {pooled_st['r2']:.2f}$, $p = {p_str}$"
        )
        ax.text(
            0.03, 0.96, stat_txt,
            transform=ax.transAxes, ha="left", va="top", fontsize=8.4,
        )

    if args.swap_axes:
        ax.set_xlabel("Scaled Average Fluorescence Intensity (a.u.)", fontsize=10.5)
        ax.set_ylabel("% Outer Membrane Volume\n(Outer Membrane / Total Membrane)", fontsize=10.5)
    else:
        ax.set_xlabel("% Outer Membrane Volume\n(Outer Membrane / Total Membrane)", fontsize=10.5)
        ax.set_ylabel("Scaled Average Fluorescence Intensity (a.u.)", fontsize=10.5)

    if not args.no_legend:
        ax.legend(loc="lower right", frameon=False, fontsize=9.2)

    ax.tick_params(labelsize=9.5)
    if args.no_zero_origin:
        ax.margins(x=0.06, y=0.07)
    else:
        ax.set_xlim(0.0, float(x_all.max()) * 1.06)
        ax.set_ylim(0.0, float(y_all.max()) * 1.08)
    fig.tight_layout()

    png_out = os.path.join(out_dir, f"{args.prefix}.png")
    svg_out = os.path.join(out_dir, f"{args.prefix}.svg")
    fig.savefig(png_out, dpi=300, bbox_inches="tight")
    fig.savefig(svg_out, dpi=300, bbox_inches="tight")
    print(f"Saved (300 DPI):\n  {png_out}\n  {svg_out}\n  {stats_out}")

    if args.show and os.environ.get("DISPLAY"):
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
