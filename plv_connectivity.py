"""
plv_connectivity.py
================================================================================
The correct version of the connectivity analysis: ACROSS-TRIAL PLV.

This is the measure your equifinality finding rests on. For a frontal-parietal
channel pair, in a band, at each time point we take the phase difference on every
trial and ask how consistent it is ACROSS trials:

    PLV(t) = | mean_over_trials exp(i * (phase_frontal - phase_parietal)) |

averaged over time and over frontal-parietal pairs -> one PLV value per subject,
per band. Then we compare DEAF vs HEARING at the subject level, the same level
your dissertation found the effect.

ROIs use only channels present in every participant (your universal set).
No interpolation, so every phase is genuine.

Run:
  python plv_connectivity.py --real "<export_for_python>"
================================================================================
"""

import argparse
import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import ttest_ind
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from eeg_data import load_real_epochs_full, GROUP_NAMES

# ROIs built from your universal channel names (present in all 41 participants)
FRONTAL_ROI = ["Fz", "F1", "F2", "F3", "F4", "F7", "F8",
               "FC1", "FC3", "FC4", "FC5", "FC6", "FT7", "FT8"]
PARIETAL_ROI = ["Pz", "P1", "P2", "P3", "P5", "P7",
                "CP1", "CP2", "CP3", "CP4", "CP5", "CP6", "CPz"]
BANDS = {"theta": (4, 8), "alpha": (8, 13)}


def bandpass(x, lo, hi, fs, order=4):
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x, axis=-1)


def across_trial_plv(phase, f_idx, p_idx):
    """
    phase: (n_trials, C, T) for ONE subject, ONE band.
    Returns (summary_plv, per_frontal_plv): across-trial PLV averaged over time,
    then over parietal channels. summary is the grand mean over frontal too.
    """
    zF = np.exp(1j * phase[:, f_idx, :])          # (ntr, F, T)
    zP = np.exp(1j * phase[:, p_idx, :])          # (ntr, P, T)
    # mean over trials of frontal * conj(parietal) -> (F, P, T)
    M = np.einsum("nft,npt->fpt", zF, np.conj(zP)) / phase.shape[0]
    plv_fp = np.abs(M).mean(axis=2)               # (F, P) PLV per pair, time-averaged
    per_frontal = plv_fp.mean(axis=1)             # (F,) each frontal -> parietal ROI
    return plv_fp.mean(), per_frontal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=str, required=True)
    args = ap.parse_args()

    d = load_real_epochs_full(args.real, roi=FRONTAL_ROI + PARIETAL_ROI)
    x, group, subject, chans = d["x"], d["group"], d["subject"], d["chans"]
    f_idx = [i for i, c in enumerate(chans) if c in FRONTAL_ROI]
    p_idx = [i for i, c in enumerate(chans) if c in PARIETAL_ROI]
    print(f"  {len(f_idx)} frontal x {len(p_idx)} parietal channels")

    # precompute phase for the whole dataset, once per band
    phases = {}
    for band, (lo, hi) in BANDS.items():
        phases[band] = np.angle(hilbert(bandpass(x, lo, hi, 128.0), axis=-1))

    subs = np.unique(subject)
    rows = []          # (group, theta_plv, alpha_plv)
    feat = []          # per-frontal PLV vector per subject (theta + alpha)
    for s in subs:
        sel = subject == s
        g = int(group[sel][0])
        summ, vecs = {}, []
        for band in BANDS:
            sp, pf = across_trial_plv(phases[band][sel], f_idx, p_idx)
            summ[band] = sp
            vecs.append(pf)
        rows.append((g, summ["theta"], summ["alpha"]))
        feat.append(np.concatenate(vecs))

    rows = np.array(rows)
    feat = np.array(feat)
    g_all, theta, alpha = rows[:, 0].astype(int), rows[:, 1], rows[:, 2]

    # ---- per-group means ----
    print("\n" + "=" * 60)
    print("Frontal-parietal across-trial PLV by group (subject-level)")
    print("=" * 60)
    print(f"  {'group':20s}{'theta':>10s}{'alpha':>10s}{'n':>5s}")
    for gi in range(5):
        m = g_all == gi
        if m.sum():
            print(f"  {GROUP_NAMES[gi]:20s}{theta[m].mean():10.3f}{alpha[m].mean():10.3f}{m.sum():5d}")

    # ---- deaf vs hearing ----
    deaf = g_all <= 1
    hear = g_all >= 2
    print("\nDeaf vs Hearing (subject-level t-test):")
    for name, vals in [("theta", theta), ("alpha", alpha)]:
        t, p = ttest_ind(vals[deaf], vals[hear], equal_var=False)
        print(f"  {name}: deaf {vals[deaf].mean():.3f} vs hearing {vals[hear].mean():.3f}"
              f"   t={t:.2f}, p={p:.4f}")

    # ---- subject-level classifier, leave-one-subject-out ----
    y = hear.astype(int)
    loo = LeaveOneOut()
    preds, probs = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in loo.split(feat):
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5))
        m.fit(feat[tr], y[tr])
        preds[te] = m.predict(feat[te])
        probs[te] = m.predict_proba(feat[te])[:, 1]
    print("\nDeaf vs Hearing classification (leave-one-subject-out, PLV features):")
    print(f"  balanced accuracy: {balanced_accuracy_score(y, preds):.3f}  (chance 0.500)")
    print(f"  ROC AUC:           {roc_auc_score(y, probs):.3f}  (chance 0.500)")


if __name__ == "__main__":
    main()
