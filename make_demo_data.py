"""
make_demo_data.py  (eeg-connectivity)
================================================================================
Writes synthetic per-participant .mat files (export_epochs.m format) plus a
matching participants.csv, so the connectivity pipeline runs end-to-end without
real EEG data.

Injected structure (so the analysis recovers something real):
  - DEAF groups get stronger frontal->parietal theta phase locking than HEARING.
  - A condition effect: navigation conditions (ego/allo) couple more than control.
  - ASLCT proficiency scores, with hearing non-signers at 0 (the "switch off"
    group), so the dial / switch / combined ASLCT analyses all have inputs.

  python make_demo_data.py            # writes ./demo_data/*.mat + participants.csv
  python plv_proficiency.py --real demo_data --participants demo_data/participants.csv
================================================================================
"""

import os
import csv
import numpy as np
from scipy.io import savemat

OUT = "demo_data"
FRONTAL = ["Fz", "F1", "F2", "F3", "F4", "F7", "F8", "FC1", "FC3", "FC4", "FC5", "FC6", "FT7", "FT8"]
PARIETAL = ["Pz", "P1", "P2", "P3", "P5", "P7", "CP1", "CP2", "CP3", "CP4", "CP5", "CP6", "CPz"]
CENTRAL = ["C1", "C2", "C3", "Cz"]
CHANS = FRONTAL + PARIETAL + CENTRAL
F_IDX = [CHANS.index(c) for c in FRONTAL]
P_IDX = [CHANS.index(c) for c in PARIETAL]

N_PER_GROUP = {"DF": 8, "DNF": 4, "HF": 6, "HNF": 6, "HNS": 6}
ASLCT_BY_GROUP = {"DF": 26, "DNF": 17, "HF": 23, "HNF": 14, "HNS": 0}
COUPLING = {"DF": 0.85, "DNF": 0.80, "HF": 0.45, "HNF": 0.45, "HNS": 0.45}  # deaf > hearing


def make_subject(pid, coupling, rng, fs=500.0, n_trials=130, T=1000):
    t = np.arange(T) / fs
    nav = rng.integers(0, 3, n_trials)
    data = (0.5 * rng.standard_normal((n_trials, len(CHANS), T))).astype(np.float32)
    for i in range(n_trials):
        c = int(nav[i])
        cond_gain = 1.0 if c < 2 else 0.6     # navigation couples more than control
        theta_phase = rng.uniform(0, 2 * np.pi)
        for f in F_IDX:
            data[i, f, :] += np.sin(2 * np.pi * 6 * t + theta_phase).astype(np.float32)
        for p in P_IDX:
            # with prob ~coupling*cond_gain, parietal locks to frontal phase; else random
            if rng.random() < coupling * cond_gain:
                ph = theta_phase
            else:
                ph = rng.uniform(0, 2 * np.pi)
            data[i, p, :] += np.sin(2 * np.pi * 6 * t + ph).astype(np.float32)
    rt = 1.0 + 0.3 * (nav == 0) + rng.normal(0, 0.1, n_trials)
    acc = (rng.random(n_trials) < np.where(nav == 0, 0.65, 0.95)).astype(float)
    return dict(data=data, nav=nav.astype(float).reshape(-1, 1),
                dff=nav.astype(float).reshape(-1, 1),
                acc=acc.reshape(-1, 1), rt=rt.reshape(-1, 1), srate=fs,
                chanlabels=np.array(CHANS, dtype=object).reshape(1, -1),
                group="demo", pid=pid)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(1)
    rows = []
    n = 0
    for prefix, npg in N_PER_GROUP.items():
        for k in range(1, npg + 1):
            pid = f"{prefix}{k:02d}"
            savemat(os.path.join(OUT, f"{pid}.mat"), make_subject(pid, COUPLING[prefix], rng))
            aslct = ASLCT_BY_GROUP[prefix]
            if aslct > 0:
                aslct = max(0, aslct + int(rng.normal(0, 2)))   # jitter among signers
            rows.append([pid, 30, 2, 20, 4.0, aslct, "", 3, 1])
            n += 1
    with open(os.path.join(OUT, "participants.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Participant _ID", "Age", "AoA", "YearsASL", "SBSOD", "ASLCT", "WIAT", "Education", "Gender"])
        w.writerows(rows)
    print(f"wrote {n} synthetic participants + participants.csv to ./{OUT}/")
    print("now run:  python plv_connectivity.py --real demo_data")
    print("     and: python plv_proficiency.py --real demo_data --participants demo_data/participants.csv")


if __name__ == "__main__":
    main()
