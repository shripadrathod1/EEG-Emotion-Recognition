"""
data_loader.py
--------------
Loads raw DEAP .dat files from disk.

DEAP format (preprocessed Python version):
  data   : (40 trials, 40 channels, 8064 samples)  – 128 Hz, band-passed 4-45 Hz
  labels : (40 trials, 4)  – [valence, arousal, dominance, liking]

We use only the first 32 EEG channels (channels 33-40 are peripheral physiological).
Subject files are detected via glob – no hardcoded count.
"""

import glob
import os
import pickle
import numpy as np

# Standard DEAP 32-channel order (used later for feature naming and asymmetry)
DEAP_CHANNELS = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz",
    "Fp2", "AF4", "Fz", "F4", "F8", "FC6", "FC2", "Cz",
    "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
]

# Indices for frontal alpha asymmetry: F4 (index 19) – F3 (index 2)
F3_IDX = DEAP_CHANNELS.index("F3")   # 2
F4_IDX = DEAP_CHANNELS.index("F4")   # 19

SAMPLING_RATE = 128   # Hz


def find_subject_files(data_dir: str) -> list[str]:
    """Return sorted list of .dat files in data_dir (works for any number of subjects)."""
    pattern = os.path.join(data_dir, "s*.dat")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No subject .dat files found in '{data_dir}'. "
            "Expected files matching 's*.dat' (e.g. s01.dat)."
        )
    return files


def load_subject(filepath: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load one DEAP subject file.

    Returns
    -------
    data   : ndarray of shape (40, 32, 8064) – EEG only (first 32 ch)
    labels : ndarray of shape (40, 4)         – [valence, arousal, dominance, liking]
    """
    with open(filepath, "rb") as f:
        subject = pickle.load(f, encoding="latin1")

    data = subject["data"][:, :32, :]   # keep only 32 EEG channels
    labels = subject["labels"]          # (40, 4)
    return data.astype(np.float32), labels.astype(np.float32)


def load_all_subjects(data_dir: str) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """
    Load every subject found in data_dir.

    Returns
    -------
    all_data   : list of (40, 32, 8064) arrays, one per subject
    all_labels : list of (40, 4) arrays
    filepaths  : list of file paths (for subject IDs)
    """
    filepaths = find_subject_files(data_dir)
    all_data, all_labels = [], []
    for fp in filepaths:
        d, l = load_subject(fp)
        all_data.append(d)
        all_labels.append(l)
    return all_data, all_labels, filepaths
