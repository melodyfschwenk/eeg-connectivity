"""
plv_proficiency.py
================================================================================
Brings together the three things that make the connectivity result interesting:
CONDITION, ASL PROFICIENCY (ASLCT), and BEHAVIOR.

For each subject and each condition (ego / allo / control) it computes frontal-
parietal across-trial PLV in theta and alpha, then relates it to:

  1. GROUP x CONDITION  - is the deaf/hearing PLV difference condition-specific?
  2. ASLCT, three honest ways of using a measure where non-signers are all 0:
       (dial)     proficiency gradient AMONG SIGNERS (ASLCT > 0)   <- your approach
       (switch)   signer vs non-signer contrast (uses the zeros properly)
       (combined) PLV ~ ASLCT + nonsigner_indicator (both at once)
  3. BEHAVIOR  - does PLV-RT / PLV-accuracy coupling differ deaf vs hearing?

ASLCT note: non-signers sit at 0 with a gap up to the lowest signer (~6), so the
combined model's non-signer offset is partly an extrapolation. Flagged below.

Run:
  python plv_proficiency.py --real "<export_for_python>" --participants "ParticipantData.csv"
================================================================================
"""

import argparse
import csv
import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import pearsonr, ttest_ind, t as tdist

from eeg_data import load_real_epochs_full, GROUP_NAMES

FRONTAL_ROI = ["Fz", "F1", "F2", "F3", "F4", "F7", "F8",
               "FC1", "FC3", "FC4", "FC5", "FC6", "FT7", "FT8"]
PARIETAL_ROI = ["Pz", "P1", "P2", "P3", "P5", "P7",
                "CP1", "CP2", "CP3", "CP4", "CP5", "CP6", "CPz"]
BANDS = {"theta": (4, 8), "alpha": (8, 13)}
COND_NAMES = ["ego", "allo", "control"]
MIN_TRIALS = 10   # below this, an across-trial PLV cell is too noisy -> nan


def bandpass(x, lo, hi, fs, order=4):
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x, axis=-1)


def plv(phase, f_idx, p_idx):
    if phase.shape[0] < MIN_TRIALS:
        return np.nan
    zF = np.exp(1j * phase[:, f_idx, :])
    zP = np.exp(1j * phase[:, p_idx, :])
    M = np.einsum("nft,npt->fpt", zF, np.conj(zP)) / phase.shape[0]
    return float(np.abs(M).mean(axis=2).mean())


def read_aslct(path):
    out = {}
    for r in csv.DictReader(open(path)):
        pid = (r.get("Participant _ID") or r.get("Participant_ID") or "").strip()
        v = (r.get("ASLCT") or "").strip()
        if pid and v:
            try:
                out[pid] = float(v)
            except ValueError:
                pass
    return out


def ols(y, X):
    """OLS with p-values. X already includes an intercept column. Returns betas, ses, ps."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    dof = n - k
    sigma2 = (resid @ resid) / dof
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    tvals = beta / se
    ps = 2 * tdist.sf(np.abs(tvals), dof)
    return beta, se, ps


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4:
        return np.nan, np.nan, int(m.sum())
    r, p = pearsonr(a[m], b[m])
    return r, p, int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=str, required=True)
    ap.add_argument("--participants", type=str, required=True)
    args = ap.parse_args()

    d = load_real_epochs_full(args.real, roi=FRONTAL_ROI + PARIETAL_ROI)
    x, group, subject, cond = d["x"], d["group"], d["subject"], d["cond"]
    acc, rt, chans, pids = d["acc"], d["rt"], d["chans"], d["pids"]
    f_idx = [i for i, c in enumerate(chans) if c in FRONTAL_ROI]
    p_idx = [i for i, c in enumerate(chans) if c in PARIETAL_ROI]
    print(f"  {len(f_idx)} frontal x {len(p_idx)} parietal channels")

    phases = {b: np.angle(hilbert(bandpass(x, lo, hi, 128.0), axis=-1))
              for b, (lo, hi) in BANDS.items()}
    aslct_map = read_aslct(args.participants)

    subs = np.unique(subject)
    # per subject: group, aslct, and per-(band,condition) PLV + behavior
    G = np.zeros(len(subs), int)
    ASL = np.full(len(subs), np.nan)
    P = {b: {c: np.full(len(subs), np.nan) for c in range(3)} for b in BANDS}
    Pall = {b: np.full(len(subs), np.nan) for b in BANDS}
    RTm = np.full(len(subs), np.nan)
    ACCm = np.full(len(subs), np.nan)

    for si, s in enumerate(subs):
        sel = subject == s
        G[si] = int(group[sel][0])
        ASL[si] = aslct_map.get(pids[s], np.nan)
        RTm[si] = np.nanmean(rt[sel])
        ACCm[si] = np.nanmean(acc[sel])
        for b in BANDS:
            Pall[b][si] = plv(phases[b][sel], f_idx, p_idx)
            for c in range(3):
                cs = sel & (cond == c)
                P[b][c][si] = plv(phases[b][cs], f_idx, p_idx)

    # ---------- 1. GROUP x CONDITION ----------
    for b in BANDS:
        print("\n" + "=" * 64)
        print(f"{b.upper()} PLV  by GROUP x CONDITION")
        print("=" * 64)
        print(f"  {'group':20s}{'ego':>9s}{'allo':>9s}{'control':>9s}")
        for gi in range(5):
            m = G == gi
            vals = [np.nanmean(P[b][c][m]) for c in range(3)]
            print(f"  {GROUP_NAMES[gi]:20s}" + "".join(f"{v:9.3f}" for v in vals))
        # deaf vs hearing per condition
        deaf, hear = G <= 1, G >= 2
        print("  deaf vs hearing per condition:")
        for c in range(3):
            dd, hh = P[b][c][deaf], P[b][c][hear]
            t, p = ttest_ind(dd[np.isfinite(dd)], hh[np.isfinite(hh)], equal_var=False)
            print(f"    {COND_NAMES[c]:8s} deaf {np.nanmean(dd):.3f} vs hearing {np.nanmean(hh):.3f}  t={t:.2f} p={p:.4f}")

    # ---------- 2. ASLCT ----------
    signer = ASL > 0
    nonsigner = ASL == 0
    print("\n" + "=" * 64)
    print("ASLCT and PLV  (overall, pooled across conditions)")
    print("=" * 64)
    for b in BANDS:
        y = Pall[b]
        # dial: gradient among signers
        r, p, n = corr(np.where(signer, ASL, np.nan), y)
        print(f"\n  {b}:")
        print(f"    dial  (signers only): r(ASLCT, PLV) = {r:+.3f}  p={p:.4f}  n={n}")
        # switch: signer vs non-signer
        sv, nv = y[signer], y[nonsigner]
        sv, nv = sv[np.isfinite(sv)], nv[np.isfinite(nv)]
        if len(nv) > 1 and len(sv) > 1:
            t, pp = ttest_ind(sv, nv, equal_var=False)
            print(f"    switch (signer {sv.mean():.3f} vs non-signer {nv.mean():.3f}): t={t:.2f} p={pp:.4f}")
        # combined: PLV ~ ASLCT + nonsigner
        asl_filled = np.where(nonsigner, 0.0, ASL)   # ASLCT (0 for nonsigners)
        m = np.isfinite(y) & np.isfinite(asl_filled)
        Xd = np.column_stack([np.ones(m.sum()), asl_filled[m], nonsigner[m].astype(float)])
        beta, se, ps = ols(y[m], Xd)
        print(f"    combined PLV ~ ASLCT + nonsigner:")
        print(f"        ASLCT slope   = {beta[1]:+.4f}  p={ps[1]:.4f}")
        print(f"        nonsigner off = {beta[2]:+.4f}  p={ps[2]:.4f}  (extrapolation-sensitive)")

    # ---------- 3. BRAIN-BEHAVIOR by GROUP ----------
    print("\n" + "=" * 64)
    print("PLV-BEHAVIOR coupling by group  (subject-level)")
    print("=" * 64)
    deaf, hear = G <= 1, G >= 2
    for b in BANDS:
        print(f"\n  {b}:")
        for label, beh in [("RT", RTm), ("accuracy", ACCm)]:
            rd, pd, nd = corr(Pall[b][deaf], beh[deaf])
            rh, ph, nh = corr(Pall[b][hear], beh[hear])
            print(f"    PLV-{label:8s}  deaf r={rd:+.3f} (p={pd:.3f}, n={nd})   "
                  f"hearing r={rh:+.3f} (p={ph:.3f}, n={nh})")
    print("\n  Different-signed or different-strength coupling across groups is the")
    print("  brain-behavior face of equifinality: same behavior, different coupling.")


if __name__ == "__main__":
    main()
