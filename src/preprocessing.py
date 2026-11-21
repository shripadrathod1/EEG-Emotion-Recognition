"""
preprocessing.py
----------------
Steps (applied in order):
  1. Baseline removal  – drop first 3 s (384 samples) of each trial.
  2. Per-subject, per-channel z-score normalisation.
     Mean and std are computed across ALL 40 trials and all post-baseline samples
     for each channel. This preserves between-trial amplitude differences so that
     time-domain features (mean, variance, std, RMS) remain informative.
  3. Segmentation into 4 s (512 sample) windows with 2 s (256 sample) step.
     Each 7680-sample trial (after baseline removal) → 29 windows.

No band-pass filtering is done – DEAP data is already filtered 4-45 Hz.
"""

import numpy as np

SAMPLING_RATE = 128          # Hz
BASELINE_SAMPLES = 3 * SAMPLING_RATE   # 384 samples to remove
WINDOW_SAMPLES = 4 * SAMPLING_RATE     # 512 samples  (~4 s window)
STEP_SAMPLES = 2 * SAMPLING_RATE       # 256 samples  (~2 s step)


def remove_baseline(data: np.ndarray) -> np.ndarray:
    """
    Remove first BASELINE_SAMPLES from each trial.

    Parameters
    ----------
    data : (n_trials, 32, 8064)

    Returns
    -------
    (n_trials, 32, 7680)   i.e. 8064-384 = 7680 samples remaining
    """
    return data[:, :, BASELINE_SAMPLES:]


def zscore_normalize_subject(data: np.ndarray) -> np.ndarray:
    """
    Per-subject, per-channel z-score normalisation.

    Mean and std are computed over ALL trials and ALL post-baseline time points
    for each channel, then applied uniformly. This means:
      - Channel scales are equalised across subjects (good for cross-subject models).
      - Between-trial amplitude differences are PRESERVED (unlike within-trial
        normalisation), keeping time-domain features such as mean and variance
        informative.

    Parameters
    ----------
    data : (n_trials, 32, n_samples)  — post-baseline EEG for one subject

    Returns
    -------
    normalised array of same shape
    """
    n_trials, n_ch, n_samples = data.shape
    # Flatten to (32, n_trials * n_samples) to get one mean/std per channel
    flat = data.transpose(1, 0, 2).reshape(n_ch, -1)  # (32, n_trials*n_samples)
    # Reshape stats to (1, 32, 1) so they broadcast against (n_trials, n_ch, n_samples)
    mean = flat.mean(axis=1).reshape(1, n_ch, 1)      # (1, 32, 1)
    std  = flat.std(axis=1).reshape(1, n_ch, 1)       # (1, 32, 1)
    std[std == 0] = 1.0   # avoid division-by-zero for flat channels
    return (data - mean) / std


def segment_trial(trial_data: np.ndarray) -> np.ndarray:
    """
    Slice one trial into overlapping windows.

    Parameters
    ----------
    trial_data : (32, n_samples)

    Returns
    -------
    windows : (n_windows, 32, WINDOW_SAMPLES)
    """
    n_samples = trial_data.shape[1]
    starts = range(0, n_samples - WINDOW_SAMPLES + 1, STEP_SAMPLES)
    windows = [trial_data[:, s:s + WINDOW_SAMPLES] for s in starts]
    return np.stack(windows, axis=0)   # (n_windows, 32, 512)


def preprocess_subject(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Full preprocessing for one subject's data.

    Parameters
    ----------
    data : (40, 32, 8064)  raw EEG

    Returns
    -------
    all_windows : (n_total_windows, 32, 512)
    trial_ids   : (n_total_windows,) int – which trial each window came from
    window_ids  : (n_total_windows,) int – window index within that trial
    """
    data = remove_baseline(data)              # (40, 32, 7680)
    data = zscore_normalize_subject(data)     # (40, 32, 7680) – subject-level norm

    all_windows, trial_ids, window_ids = [], [], []
    for trial_idx in range(data.shape[0]):
        windows = segment_trial(data[trial_idx])   # (n_win, 32, 512)
        n_win = windows.shape[0]
        all_windows.append(windows)
        trial_ids.extend([trial_idx] * n_win)
        window_ids.extend(range(n_win))

    all_windows = np.concatenate(all_windows, axis=0)
    return all_windows, np.array(trial_ids), np.array(window_ids)
