#!/usr/bin/env python3
"""
generate_sum_stack.py

Reads 3D TIFF stacks matching a filename keyword (default: 'sub'), sums across
the frames (axis 0), and saves each result as a new 2D TIFF image with '_SUM'
appended to the filename.

Usage:
    python generate_sum_stack.py /path/to/folder/
    python generate_sum_stack.py /path/to/stack_sub1.tif
    python generate_sum_stack.py /path/to/folder/ --keyword "" --dtype float32
"""

import os
import sys
import glob
import argparse
import numpy as np
import tifffile


def sum_tiff_stack(input_path, dtype=None):
    """
    Reads a 3D TIFF stack, sums across frames (axis=0), and saves with '_SUM' suffix.
    """
    input_path = os.path.expanduser(input_path)
    base_dir = os.path.dirname(os.path.abspath(input_path))
    filename = os.path.basename(input_path)
    base_name, ext = os.path.splitext(filename)

    # Avoid re-processing already summed files
    if base_name.endswith("_SUM"):
        return None

    output_path = os.path.join(base_dir, f"{base_name}_SUM{ext}")

    stack = tifffile.imread(input_path)
    if stack.ndim < 3:
        print(f"Skipping {filename}: expected a 3D stack, got shape {stack.shape}")
        return None

    # Sum across frames in 64-bit integer/float to prevent overflow during summation
    summed = np.sum(stack, axis=0, dtype=np.float64 if np.issubdtype(stack.dtype, np.floating) else np.uint64)

    # Determine output data type
    if dtype is not None:
        out_dtype = np.dtype(dtype)
    elif stack.dtype == np.uint16 and summed.max() <= np.iinfo(np.uint16).max:
        out_dtype = np.uint16
    elif np.issubdtype(stack.dtype, np.integer) and summed.max() <= np.iinfo(np.uint32).max:
        out_dtype = np.uint32
    else:
        out_dtype = np.float32

    summed_out = summed.astype(out_dtype)
    tifffile.imwrite(output_path, summed_out)
    print(f"Saved: {output_path} (frames: {stack.shape[0]}, shape: {summed_out.shape}, dtype: {summed_out.dtype})")
    return output_path


def process_target(target, keyword="sub", dtype=None):
    """
    Processes a single file or all TIFF files containing `keyword` in the filename inside a directory.
    """
    target = os.path.expanduser(target)
    if os.path.isfile(target):
        if keyword and keyword not in os.path.basename(target):
            print(f"Skipping {target}: filename does not contain keyword '{keyword}'")
            return []
        files = [target]
    elif os.path.isdir(target):
        files = sorted(
            f for f in glob.glob(os.path.join(target, "*"))
            if (not keyword or keyword in os.path.basename(f))
            and os.path.splitext(f)[1].lower() in (".tif", ".tiff")
            and not os.path.splitext(os.path.basename(f))[0].endswith("_SUM")
        )
    else:
        # Handle glob pattern directly if passed
        files = sorted(
            f for f in glob.glob(target)
            if (not keyword or keyword in os.path.basename(f))
            and os.path.splitext(f)[1].lower() in (".tif", ".tiff")
            and not os.path.splitext(os.path.basename(f))[0].endswith("_SUM")
        )

    if not files:
        print(f"No matching TIFF files with keyword '{keyword}' found for: {target}")
        return []

    print(f"Found {len(files)} TIFF file(s) matching keyword '{keyword}' to process.")
    outputs = []
    for f in files:
        out = sum_tiff_stack(f, dtype=dtype)
        if out:
            outputs.append(out)
    return outputs


def main():
    parser = argparse.ArgumentParser(
        description="Read TIFF stacks matching a filename keyword and sum across frames to generate '<name>_SUM.tif'."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        default=["."],
        help="Directory, file path(s), or glob pattern(s) to process (default: current directory).",
    )
    parser.add_argument(
        "-k",
        "--keyword",
        default="sub",
        help="Keyword that must be present in the filename to process (default: 'sub'). Pass '' to match all TIFFs.",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        help="Optional output numpy dtype (e.g., uint16, uint32, float32). Defaults to preserving uint16 if no overflow.",
    )
    args = parser.parse_args()

    for target in args.targets:
        process_target(target, keyword=args.keyword, dtype=args.dtype)


if __name__ == "__main__":
    main()
