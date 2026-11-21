"""
features.py
-----------
Feature extraction from pre-processed EEG windows.

TIME-DOMAIN (per channel × 32):
  mean, variance, std, RMS, min, max, skewness, kurtosis  → 8 × 32 = 256 features

FREQUENCY-DOMAIN via Welch PSD (nperseg=128, no delta – data starts at 4 Hz):
  Log band power: theta(4-8), alpha(8-13), beta(13-30), gamma(30-45) → 4 × 32 = 128
  Ratios: alpha/beta, theta/alpha per channel                          → 2 × 32 = 64
  Frontal alpha asymmetry: log(F4 alpha) – log(F3 alpha)              → 1

Total per window: 256 + 128 + 64 + 1 = 449 features
"""

import numpy as np
from scipy import stats
from scipy.signal import welch

from src.data_loader import DEAP_CHANNELS, F3_IDX, F4_IDX, SAMPLING_RATE

# Frequency band definitions (Hz) — no delta since data starts at 4 Hz
BANDS = {
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30),
    "gamma": (30, 45),
}

NPERSEG = 128   # Welch segment length → frequency resolution = 128/128 = 1 Hz


def _band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
    """Integrate PSD within [low, high) Hz; return log power (add small epsilon)."""
    mask = (freqs >= low) & (freqs < high)
    bp = np.trapezoid(psd[mask], freqs[mask])
    return np.log(bp + 1e-10)


def extract_features_window(window: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """
    Extract features from one window.

    Parameters
    ----------
    window : (32, 512)

    Returns
    -------
    feat_vec  : 1-D float32 array of length 449
    feat_names: list of 449 feature name strings
    """
    n_ch = window.shape[0]
    feat_vec, feat_names = [], []

    # ---- TIME-DOMAIN ----
    for i, ch in enumerate(DEAP_CHANNELS):
        sig = window[i]
        for name, val in [
            ("mean",     sig.mean()),
            ("var",      sig.var()),
            ("std",      sig.std()),
            ("rms",      np.sqrt(np.mean(sig ** 2))),
            ("min",      sig.min()),
            ("max",      sig.max()),
            ("skewness", float(stats.skew(sig))),
            ("kurtosis", float(stats.kurtosis(sig))),
        ]:
            feat_vec.append(val)
            feat_names.append(f"{ch}_{name}")

    # ---- FREQUENCY-DOMAIN ----
    # Compute Welch PSD for every channel once
    psd_all = []
    for i in range(n_ch):
        freqs, psd = welch(window[i], fs=SAMPLING_RATE, nperseg=NPERSEG)
        psd_all.append((freqs, psd))

    # Log band powers
    for band_name, (lo, hi) in BANDS.items():
        for i, ch in enumerate(DEAP_CHANNELS):
            freqs, psd = psd_all[i]
            val = _band_power(freqs, psd, lo, hi)
            feat_vec.append(val)
            feat_names.append(f"{ch}_{band_name}_logpower")

    # Band-power ratios per channel
    for i, ch in enumerate(DEAP_CHANNELS):
        freqs, psd = psd_all[i]
        alpha = _band_power(freqs, psd, *BANDS["alpha"])
        beta  = _band_power(freqs, psd, *BANDS["beta"])
        theta = _band_power(freqs, psd, *BANDS["theta"])
        feat_vec.append(alpha - beta)   # log ratio = log(alpha) - log(beta)
        feat_names.append(f"{ch}_alpha_beta_ratio")
        feat_vec.append(theta - alpha)
        feat_names.append(f"{ch}_theta_alpha_ratio")

    # Frontal alpha asymmetry: log(F4 alpha) – log(F3 alpha)
    f3_alpha = _band_power(psd_all[F3_IDX][0], psd_all[F3_IDX][1], *BANDS["alpha"])
    f4_alpha = _band_power(psd_all[F4_IDX][0], psd_all[F4_IDX][1], *BANDS["alpha"])
    feat_vec.append(f4_alpha - f3_alpha)
    feat_names.append("frontal_alpha_asymmetry")

    return np.array(feat_vec, dtype=np.float32), feat_names


def extract_features_subject(
    windows: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """
    Extract features from all windows of one subject.

    Parameters
    ----------
    windows : (n_windows, 32, 512)

    Returns
    -------
    features   : (n_windows, 449)
    feat_names : list of 449 strings
    """
    feat_names = None
    rows = []
    for w in windows:
        fv, fn = extract_features_window(w)
        rows.append(fv)
        if feat_names is None:
            feat_names = fn
    return np.stack(rows, axis=0), feat_names
