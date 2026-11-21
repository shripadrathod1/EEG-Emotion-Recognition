# %% [markdown]
# # Phase 2 – Preprocessing, Labelling & Feature Extraction
#
# Steps:
# 1. Load all subjects → baseline removal → per-subject z-score → segment into windows
# 2. Assign labels (3-class valence, binary valence/arousal) with class-balance check
# 3. Extract time-domain + frequency-domain features (449 per window)
# 4. Save combined feature table to `data/features.parquet`
# 5. Diagnostic report: window count, class balance, feature stats, NaN/inf check

# %%
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd

from src.data_loader import load_all_subjects
from src.preprocessing import preprocess_subject
from src.features import extract_features_subject

# %%
DATA_DIR     = os.path.join(os.path.dirname(__file__), "..", "data")
FEATURES_OUT = os.path.join(os.path.dirname(__file__), "..", "data", "features.parquet")

# 3-class valence thresholds (can be adjusted after balance check)
VAL_LOW  = 4   # valence <= VAL_LOW  -> Negative
VAL_HIGH = 6   # valence >  VAL_HIGH -> Positive
           # 4 < valence <= 6        -> Neutral

# %% [markdown]
# ## 1. Load raw data

# %%
print("=" * 60)
print("Phase 2 -- Preprocessing, Labelling & Feature Extraction")
print("=" * 60)

all_data, all_labels, filepaths = load_all_subjects(DATA_DIR)
n_subjects = len(all_data)
print(f"Loaded {n_subjects} subjects.")

# %% [markdown]
# ## 2. Assign labels
# **3-class valence**: Negative (valence <= 4), Neutral (4 < val <= 6), Positive (val > 6)
# **Binary valence/arousal**: threshold 5 (low = 0, high = 1)
#
# Class balance is checked here BEFORE feature extraction.
# If any class < 15% of total, the code prints an alert and we stop.

# %%
def make_labels(labels_arr: np.ndarray, val_low: int, val_high: int) -> dict:
    """
    Build label arrays for all three targets from a (n_trials, 4) label array.
    Returns dict with keys: valence_3class, valence_binary, arousal_binary.
    """
    valence = labels_arr[:, 0]
    arousal = labels_arr[:, 1]

    # 3-class: 0=Negative, 1=Neutral, 2=Positive
    val_3class = np.where(valence <= val_low, 0,
                 np.where(valence >  val_high, 2, 1)).astype(np.int8)

    val_bin = (valence > 5).astype(np.int8)   # binary: >5 = high valence
    aro_bin = (arousal > 5).astype(np.int8)   # binary: >5 = high arousal

    return {
        "valence_3class":  val_3class,
        "valence_binary":  val_bin,
        "arousal_binary":  aro_bin,
    }

# Compute overall class balance across all subjects (trial level)
all_labels_stacked = np.concatenate(all_labels, axis=0)
trial_labels = make_labels(all_labels_stacked, VAL_LOW, VAL_HIGH)

CLASS_NAMES = ["Negative", "Neutral", "Positive"]
v3 = trial_labels["valence_3class"]
total_trials = len(v3)

print(f"\n3-class valence distribution (thresholds: <={VAL_LOW} / {VAL_LOW+1}-{VAL_HIGH} / >{VAL_HIGH}):")
fracs = []
for cls_id, name in enumerate(CLASS_NAMES):
    count = (v3 == cls_id).sum()
    frac = count / total_trials
    fracs.append(frac)
    print(f"  {name:10s}: {count:4d} trials  ({frac*100:.1f}%)")

# ---- Balance check ----
min_frac = min(fracs)
if min_frac < 0.15:
    print(f"\n[WARNING] Class imbalance detected! Min fraction = {min_frac*100:.1f}% < 15%")
    print("Consider adjusting thresholds before continuing.")
    # Suggest balanced thresholds
    valence_all = all_labels_stacked[:, 0]
    p33, p66 = np.percentile(valence_all, 33), np.percentile(valence_all, 66)
    print(f"  Suggested percentile-based thresholds: low={p33:.1f}, high={p66:.1f}")
    print("  Stopping. Please update VAL_LOW / VAL_HIGH and re-run.")
    import sys; sys.exit(1)
else:
    print(f"\n[OK] All classes >= 15%. Proceeding with thresholds <={VAL_LOW} / >{VAL_HIGH}.")

# %% [markdown]
# ## 3. Preprocess & Extract Features
# For each subject:
#   - Remove baseline (3 s)
#   - Per-subject, per-channel z-score (mean/std across all 40 trials)
#   - Segment into 4 s windows, 2 s step (29 windows / trial)
#   - Extract 449 features per window
#
# Results cached to `data/features.parquet` to avoid re-running.

# %%
if os.path.exists(FEATURES_OUT):
    print(f"\nCache found: {FEATURES_OUT}")
    print("Loading from cache (delete file to force re-extraction).")
    features_df = pd.read_parquet(FEATURES_OUT)
else:
    all_rows = []
    feat_names_global = None

    for subj_idx, (data, labels, fp) in enumerate(zip(all_data, all_labels, filepaths)):
        subj_id = os.path.basename(fp).replace(".dat", "")
        print(f"  Processing {subj_id} ...", end=" ", flush=True)

        # Preprocess: baseline removal + subject-level z-score + windowing
        windows, trial_ids, window_ids = preprocess_subject(data)
        # windows : (n_windows, 32, 512)

        # Feature extraction
        features, feat_names = extract_features_subject(windows)
        if feat_names_global is None:
            feat_names_global = feat_names

        # Build label vectors – repeat each trial's label for all its windows
        subj_labels = make_labels(labels, VAL_LOW, VAL_HIGH)

        n_windows = len(trial_ids)
        row_df = pd.DataFrame(features, columns=feat_names_global)
        row_df.insert(0, "subject_id",     subj_id)
        row_df.insert(1, "trial_id",       trial_ids.astype(np.int8))
        row_df.insert(2, "window_id",      window_ids.astype(np.int8))
        row_df.insert(3, "valence_3class", subj_labels["valence_3class"][trial_ids])
        row_df.insert(4, "valence_binary", subj_labels["valence_binary"][trial_ids])
        row_df.insert(5, "arousal_binary", subj_labels["arousal_binary"][trial_ids])

        all_rows.append(row_df)
        print(f"{windows.shape[0]} windows")

    features_df = pd.concat(all_rows, ignore_index=True)
    features_df.to_parquet(FEATURES_OUT, index=False)
    print(f"\n[OK] Saved feature table -> {FEATURES_OUT}")

# %% [markdown]
# ## 4. Diagnostic Report

# %%
meta_cols = ["subject_id", "trial_id", "window_id",
             "valence_3class", "valence_binary", "arousal_binary"]
feat_cols = [c for c in features_df.columns if c not in meta_cols]

print("\n" + "=" * 60)
print("DIAGNOSTIC REPORT")
print("=" * 60)

# --- Window count ---
total_windows = len(features_df)
expected = n_subjects * 40 * 29
print(f"\n1. Window count:")
print(f"   Total windows  : {total_windows}")
print(f"   Expected (12x40x29): {expected}")
print(f"   Match: {'YES' if total_windows == expected else 'NO -- check windowing'}")

# --- Class balance (window level) ---
print(f"\n2. Class balance (window level, 3-class valence):")
for cls_id, name in enumerate(CLASS_NAMES):
    count = (features_df["valence_3class"] == cls_id).sum()
    frac  = count / total_windows
    print(f"   {name:10s}: {count:6d} windows  ({frac*100:.1f}%)")

print(f"\n   Binary valence (>5=High):")
for v, name in [(0, "Low"), (1, "High")]:
    count = (features_df["valence_binary"] == v).sum()
    print(f"   {name:6s}: {count:6d}  ({count/total_windows*100:.1f}%)")

print(f"\n   Binary arousal (>5=High):")
for v, name in [(0, "Low"), (1, "High")]:
    count = (features_df["arousal_binary"] == v).sum()
    print(f"   {name:6s}: {count:6d}  ({count/total_windows*100:.1f}%)")

# --- Feature count & NaN/inf ---
print(f"\n3. Feature count: {len(feat_cols)} features per window")
feat_data = features_df[feat_cols]
nan_cols = feat_data.columns[feat_data.isna().any()].tolist()
inf_cols = feat_data.columns[np.isinf(feat_data.values).any(axis=0)].tolist()
print(f"   NaN columns  : {len(nan_cols)}  {nan_cols[:5] if nan_cols else '(none)'}")
print(f"   Inf columns  : {len(inf_cols)}  {inf_cols[:5] if inf_cols else '(none)'}")

# --- Feature group stds ---
print(f"\n4. Feature group standard deviations (sanity check, none should be ~0):")

# Group features by type
time_feats  = [c for c in feat_cols if any(c.endswith(f"_{s}") for s in
               ["mean","var","std","rms","min","max","skewness","kurtosis"])]
band_feats  = [c for c in feat_cols if "logpower" in c]
ratio_feats = [c for c in feat_cols if "ratio" in c]
asym_feats  = [c for c in feat_cols if "asymmetry" in c]

for group_name, cols in [("Time-domain (256)", time_feats),
                          ("Band power log (128)", band_feats),
                          ("Band ratios (64)", ratio_feats),
                          ("Frontal asymmetry (1)", asym_feats)]:
    if cols:
        stds = feat_data[cols].std()
        print(f"   {group_name:25s}: min_std={stds.min():.4f}  "
              f"median_std={stds.median():.4f}  max_std={stds.max():.4f}")

print(f"\n   Total feature columns verified: {len(time_feats)}+{len(band_feats)}"
      f"+{len(ratio_feats)}+{len(asym_feats)} = "
      f"{len(time_feats)+len(band_feats)+len(ratio_feats)+len(asym_feats)}")

print(f"\n   features_df shape: {features_df.shape}")
print("\n" + "=" * 60)
print("Phase 2 complete.")
print("=" * 60)
