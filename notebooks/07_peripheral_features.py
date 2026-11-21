"""
07_peripheral_features.py
-------------------------
Extracts peripheral physiological features from channels 32..39 of the DEAP dataset:
  Channels: hEOG, vEOG, zEMG, tEMG, GSR, RESP, PLETH, TEMP
  Windows: 512 samples (4 s) with step 256 samples (2 s), after dropping first 384 samples (3 s baseline).
  Features per channel & window: mean, std, min, max, skew, kurtosis, mad, slope (8 features * 8 ch = 64).
  Metadata: subject_id, trial_id, window_id (3 columns). Total = 67 columns.
"""

from pathlib import Path
import pickle
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EEG_PARQUET = DATA_DIR / "features.parquet"
OUT_PARQUET = DATA_DIR / "peripheral_features.parquet"

PERIPH_CHANNELS = ["hEOG", "vEOG", "zEMG", "tEMG", "GSR", "RESP", "PLETH", "TEMP"]
BASELINE_SAMPLES = 384
WINDOW_SIZE = 512
STEP_SIZE = 256
N_WINDOWS = 29
N_TRIALS = 40


def extract_subject_peripheral(subject_id: str, eeg_subj_df: pd.DataFrame) -> pd.DataFrame:
    dat_path = DATA_DIR / f"{subject_id}.dat"
    with open(dat_path, "rb") as f:
        content = pickle.load(f, encoding="latin1")

    raw_data = content["data"]      # (40, 40, 8064)
    labels = content["labels"]        # (40, 4)

    # Slice channels 32..39 and drop baseline
    periph_data = raw_data[:, 32:40, BASELINE_SAMPLES:]  # (40, 8, 7680)

    # Vectorize window extraction using sliding_window_view
    # Window across the time dimension (axis=-1)
    # Shape after sliding_window_view: (40, 8, 7680 - 512 + 1, 512)
    win_view = np.lib.stride_tricks.sliding_window_view(periph_data, window_shape=WINDOW_SIZE, axis=-1)
    win_sub = win_view[:, :, ::STEP_SIZE, :]  # (40, 8, 29, 512)

    # Reorder to trial-major, then window: (40, 29, 8, 512) -> (1160, 8, 512)
    w = win_sub.transpose(0, 2, 1, 3).reshape(N_TRIALS * N_WINDOWS, len(PERIPH_CHANNELS), WINDOW_SIZE)

    # Compute 8 statistics across axis=-1 (512 samples)
    feat_dict = {}

    feat_mean = np.mean(w, axis=-1)                                    # (1160, 8)
    feat_std = np.std(w, axis=-1)                                      # (1160, 8)
    feat_min = np.min(w, axis=-1)                                      # (1160, 8)
    feat_max = np.max(w, axis=-1)                                      # (1160, 8)
    feat_skew = stats.skew(w, axis=-1)                                 # (1160, 8)
    feat_kurt = stats.kurtosis(w, axis=-1)                             # (1160, 8)
    feat_mad = np.mean(np.abs(np.diff(w, axis=-1)), axis=-1)          # (1160, 8)
    feat_slope = np.mean(w[:, :, -128:], axis=-1) - np.mean(w[:, :, :128], axis=-1)  # (1160, 8)

    stat_arrays = {
        "mean": feat_mean,
        "std": feat_std,
        "min": feat_min,
        "max": feat_max,
        "skew": feat_skew,
        "kurtosis": feat_kurt,
        "mad": feat_mad,
        "slope": feat_slope,
    }

    # Assemble columns named like "GSR_mean"
    for ch_idx, ch_name in enumerate(PERIPH_CHANNELS):
        for stat_name, stat_arr in stat_arrays.items():
            feat_dict[f"{ch_name}_{stat_name}"] = stat_arr[:, ch_idx]

    df_subj = pd.DataFrame(feat_dict)

    # Replace NaN/inf with 0
    df_subj = df_subj.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Add metadata columns
    trial_ids = np.repeat(np.arange(N_TRIALS), N_WINDOWS)
    window_ids = np.tile(np.arange(N_WINDOWS), N_TRIALS)

    df_subj.insert(0, "window_id", window_ids)
    df_subj.insert(0, "trial_id", trial_ids)
    df_subj.insert(0, "subject_id", subject_id)

    # Assertions per subject against EEG table
    assert len(df_subj) == len(eeg_subj_df), (
        f"{subject_id}: row count mismatch: {len(df_subj)} vs {len(eeg_subj_df)}"
    )
    assert (df_subj["trial_id"].values == eeg_subj_df["trial_id"].values).all(), (
        f"{subject_id}: trial_id does not match EEG table sorted order"
    )
    assert (df_subj["window_id"].values == eeg_subj_df["window_id"].values).all(), (
        f"{subject_id}: window_id does not match EEG table sorted order"
    )

    val_expected = (labels[:, 0] > 5).astype(int).repeat(N_WINDOWS)
    aro_expected = (labels[:, 1] > 5).astype(int).repeat(N_WINDOWS)

    assert (val_expected == eeg_subj_df["valence_binary"].values).all(), (
        f"{subject_id}: valence_binary does not match labels[:, 0] > 5"
    )
    assert (aro_expected == eeg_subj_df["arousal_binary"].values).all(), (
        f"{subject_id}: arousal_binary does not match labels[:, 1] > 5"
    )

    print(f"{subject_id}: {len(df_subj)} windows aligned")
    return df_subj


def main():
    eeg_df = pd.read_parquet(EEG_PARQUET)
    subject_ids = sorted(eeg_df["subject_id"].unique())

    all_dfs = []
    for sid in subject_ids:
        eeg_subj_df = eeg_df[eeg_df["subject_id"] == sid].sort_values(["trial_id", "window_id"])
        subj_periph_df = extract_subject_peripheral(sid, eeg_subj_df)
        all_dfs.append(subj_periph_df)

    final_df = pd.concat(all_dfs, ignore_index=True)
    final_df.to_parquet(OUT_PARQUET, index=False)

    print(f"Shape: {final_df.shape}")
    print(f"NaN count: {final_df.isna().sum().sum()}")


if __name__ == "__main__":
    main()
