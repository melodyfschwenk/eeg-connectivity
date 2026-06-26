# Frontoparietal Connectivity and Brain-Behavior Coupling in EEG

A signal-processing and statistics pipeline that computes frontal-parietal
phase-locking (PLV) from epoched EEG and relates it to group, task condition,
ASL proficiency, and behavior. Built as a reanalysis demonstration on a
five-group spatial-cognition dataset (41 participants).

The project shows the full path from raw exported epochs to defensible
subject-level statistics: ROI handling across participants with different
channel sets, band-specific phase estimation, across-trial PLV computed the
correct way, and honest treatment of a tricky predictor (a proficiency score
where one group is structurally zero).

## What it does

- **Across-trial PLV:** for each frontal-parietal channel pair and frequency
  band (theta, alpha), measures how consistent the phase difference is across a
  subject's trials, then averages over time and pairs to a per-subject value.
- **Subject-level inference:** compares groups, correlates with proficiency, and
  relates connectivity to reaction time and accuracy, all at the level of
  participants rather than trials (so results are not inflated by within-subject
  trial counts).
- **Channel robustness:** keeps only channels present in every participant, so a
  PLV feature means the same thing for everyone, and never interpolates into a
  phase-based measure.

## Results on real data

- **Theta PLV separates groups, condition-specifically.** Deaf participants show
  lower frontoparietal theta PLV than hearing participants in the egocentric
  (p = 0.02) and allocentric (p = 0.03) navigation conditions, but not in the
  non-spatial control condition (p = 0.13). The group difference appears where
  the task taxes spatial processing.
- **Brain-behavior coupling dissociates by group.** Theta PLV correlates with
  reaction time in deaf participants (r = +0.64, p = 0.005) but not in hearing
  participants (r = -0.12, n.s.); alpha shows the same pattern more weakly
  (deaf r = +0.51, p = 0.04). Two groups that perform the task equivalently do
  so with different connectivity-behavior relationships.
- **ASL proficiency (ASLCT) does not scale with this PLV.** Across a gradient
  among signers, a signer/non-signer contrast, and a combined model, no
  significant proficiency relationship appears in this measure. Reported as a
  clean null: the group difference tracks something other than measured ASL
  skill here.

These are portfolio-project reanalysis findings, presented to demonstrate the
pipeline. They are plausible and internally consistent but are not offered as
established results; effect sizes are modest and samples are small (17 deaf, 24
hearing).

## How ASLCT (a structurally-zero predictor) is handled

Hearing non-signers all score 0 on the ASL proficiency test, which is not a low
score but a category ("no ASL"). Dropping twelve identical zeros into one
correlation conflates *having ASL* with *how much ASL*. The pipeline separates
the two: a **dial** (gradient among signers), a **switch** (signer vs
non-signer), and a **combined** regression with both terms. Each answers a
different question; the combined model's non-signer offset is flagged as
extrapolation-sensitive because of the gap between zero and the lowest signer.

## Run it (no real data needed)

```bash
pip install -r requirements.txt

# 1) generate synthetic demo data with injected group/condition/proficiency structure
python make_demo_data.py

# 2) connectivity by group, plus a leave-one-subject-out classifier
python plv_connectivity.py --real demo_data

# 3) the full analysis: condition, proficiency (ASLCT), and behavior
python plv_proficiency.py --real demo_data --participants demo_data/participants.csv
```

On the demo data the analysis recovers the injected effects (deaf > hearing
theta PLV, an ASLCT gradient), which doubles as a validation that the method
detects structure when it is present.

## Run it on your own exported epochs

```bash
python list_channels.py --real /path/to/export          # see your montage
python channel_diagnostic.py --real /path/to/export     # ROI availability
python plv_proficiency.py --real /path/to/export --participants participants.csv
```

## Files

| file | role |
|------|------|
| `plv_connectivity.py` | across-trial frontal-parietal PLV, group comparison, LOSO classifier |
| `plv_proficiency.py` | PLV by condition, related to group, ASLCT, RT, and accuracy |
| `channel_diagnostic.py` | per-channel availability across participants |
| `list_channels.py` | dump the actual electrode montage |
| `eeg_data.py` | loads/pools exported `.mat` epochs, channel intersection, resampling |
| `export_epochs.m` | MATLAB: EEGLAB `.set` -> labeled `.mat` epochs |
| `make_demo_data.py` | writes synthetic demo data + participants.csv |

## Data and privacy

Real human-subjects EEG and participant metadata are **not** included. The repo
ships only synthetic demo data. Keep real data and real paths out of the repo.
