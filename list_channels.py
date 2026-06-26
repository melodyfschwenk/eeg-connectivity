"""
list_channels.py
Prints the actual electrode labels in your exported .mat files: the full set
from the first file, the intersection present in everyone, and a flag for any
channel that is not universal. Use this to define ROIs from real names.

  python list_channels.py --real "<export_for_python>"
"""

import argparse
import glob
import os
import numpy as np
from scipy.io import loadmat
from collections import Counter


def labels_of(fp):
    m = loadmat(fp, variable_names=["chanlabels"])
    return [str(np.asarray(c).ravel()[0]) for c in np.asarray(m["chanlabels"]).ravel()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=str, required=True)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.real, "*.mat")))
    if not files:
        raise SystemExit(f"No .mat files in {args.real}")

    counter = Counter()
    common = None
    first = labels_of(files[0])
    for fp in files:
        labs = labels_of(fp)
        counter.update(labs)
        common = set(labs) if common is None else (common & set(labs))

    n = len(files)
    print(f"{n} participants")
    print(f"first file ({os.path.basename(files[0])}) has {len(first)} channels\n")

    print("ALL CHANNELS (order as in first file; * = not present in every participant):")
    line = []
    for ch in first:
        mark = "" if counter[ch] == n else "*"
        line.append(f"{ch}{mark}")
    # print 8 per row for readability
    for i in range(0, len(line), 8):
        print("  " + "  ".join(line[i:i + 8]))

    universal = [ch for ch in first if counter[ch] == n]
    spotty = [(ch, counter[ch]) for ch in first if counter[ch] != n]
    print(f"\nUniversal channels (in all {n}): {len(universal)}")
    print("  " + ", ".join(universal))
    if spotty:
        print(f"\nNon-universal channels: {len(spotty)}")
        for ch, c in spotty:
            print(f"  {ch:6s} in {c}/{n}")


if __name__ == "__main__":
    main()
