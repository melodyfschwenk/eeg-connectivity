"""
channel_diagnostic.py
================================================================================
Reports which channels each participant has, and which survive in EVERYONE.
Run this when a channel-count mismatch appears, to see exactly what's going on.

  python channel_diagnostic.py --real "<export_for_python>"
================================================================================
"""

import argparse
import glob
import os
import numpy as np
from scipy.io import loadmat
from collections import Counter

from eeg_data import FRONTAL, PARIETAL, SENSORIMOTOR, _group_code, GROUP_NAMES


def chanlabels(m):
    return [str(np.asarray(c).ravel()[0]) for c in np.asarray(m["chanlabels"]).ravel()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=str, required=True)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.real, "*.mat")))
    per_file = {}
    counter = Counter()
    common = None

    for fp in files:
        m = loadmat(fp)
        labels = set(chanlabels(m))
        pid = str(np.asarray(m["pid"]).ravel()[0])
        per_file[pid] = labels
        counter.update(labels)
        common = labels if common is None else (common & labels)

    n = len(files)
    print(f"{n} participants\n")

    # which target-ROI channels are universal vs spotty
    for name, roi in [("FRONTAL", FRONTAL), ("PARIETAL", PARIETAL), ("SENSORIMOTOR", SENSORIMOTOR)]:
        print(f"{name}:")
        for ch in roi:
            c = counter.get(ch, 0)
            flag = "" if c == n else f"   <-- missing in {n - c}"
            print(f"  {ch:5s} present in {c:2d}/{n}{flag}")
        print()

    # the usable intersection for each ROI
    f_common = [c for c in FRONTAL if c in common]
    p_common = [c for c in PARIETAL if c in common]
    print("=" * 56)
    print("USABLE (present in EVERY participant):")
    print(f"  frontal : {len(f_common):2d}  {f_common}")
    print(f"  parietal: {len(p_common):2d}  {p_common}")
    print("=" * 56)

    # participants with the fewest channels (the ones forcing the intersection down)
    sizes = sorted(((len(v), pid) for pid, v in per_file.items()))
    print("\nParticipants with fewest channels:")
    for sz, pid in sizes[:6]:
        g = GROUP_NAMES[_group_code(pid)]
        print(f"  {pid:7s} {sz} channels   ({g})")


if __name__ == "__main__":
    main()
