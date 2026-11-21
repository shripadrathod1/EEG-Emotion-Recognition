# %% [markdown]
# # Phase 1 – Data Exploration
# Loads all DEAP subject files, prints shapes, plots label histograms,
# sample EEG signals, and a PSD comparison across subjects.
# Run cell-by-cell in VS Code (Python Interactive) or as a script.

# %%
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_all_subjects, DEAP_CHANNELS, SAMPLING_RATE
from scipy.signal import welch

# %% [markdown]
# ## Configuration

# %%
DATA_DIR    = os.path.join(os.path.dirname(__file__), "..", "data")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

LABEL_NAMES = ["valence", "arousal", "dominance", "liking"]
PLOT_CHANNELS = ["Fp1", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]

# %% [markdown]
# ## 1. Load all subjects
# Uses glob internally – finds any number of `s*.dat` files in `data/`.

# %%
print("=" * 60)
print("Phase 1 -- Data Exploration")
print("=" * 60)

all_data, all_labels, filepaths = load_all_subjects(DATA_DIR)
n_subjects = len(all_data)
print(f"\nFound {n_subjects} subject files:")

for i, fp in enumerate(filepaths):
    d, l = all_data[i], all_labels[i]
    print(f"  {os.path.basename(fp)}:  data={d.shape}  labels={l.shape}  "
          f"dtype_data={d.dtype}  dtype_labels={l.dtype}")

# Sanity checks
assert all(d.shape == (40, 32, 8064) for d in all_data), \
    "Unexpected data shape! Expected (40, 32, 8064) per subject."
assert all(l.shape == (40, 4) for l in all_labels), \
    "Unexpected label shape! Expected (40, 4) per subject."
print("\n[OK] Shape checks passed for all subjects.")

# %% [markdown]
# ## 2. Label Statistics

# %%
all_labels_stacked = np.concatenate(all_labels, axis=0)   # (n_subjects*40, 4)
print(f"\nLabel statistics (all subjects, all trials):")
print(f"  Total trials: {all_labels_stacked.shape[0]}")
for i, name in enumerate(LABEL_NAMES):
    vals = all_labels_stacked[:, i]
    print(f"  {name:10s}: min={vals.min():.2f}  max={vals.max():.2f}  "
          f"mean={vals.mean():.2f}  std={vals.std():.2f}")

# %% [markdown]
# ## 3. Label Histograms
# Dashed lines show the thresholds used for 3-class (4/6) and binary (5) labelling.

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
fig.suptitle("DEAP Label Distributions (all subjects)", fontsize=13)
colors = sns.color_palette("husl", 4)
for i, (ax, name) in enumerate(zip(axes, LABEL_NAMES)):
    vals = all_labels_stacked[:, i]
    ax.hist(vals, bins=18, color=colors[i], edgecolor="white")
    ax.axvline(5, color="red", linestyle="--", linewidth=1, label="threshold=5")
    ax.axvline(4, color="orange", linestyle=":", linewidth=1, label="threshold=4")
    ax.axvline(6, color="green",  linestyle=":", linewidth=1, label="threshold=6")
    ax.set_title(name.capitalize())
    ax.set_xlabel("Rating (1-9)")
    ax.set_ylabel("Count" if i == 0 else "")
    if i == 0:
        ax.legend(fontsize=7)
plt.tight_layout()
hist_path = os.path.join(FIGURES_DIR, "label_histograms.png")
fig.savefig(hist_path, dpi=150)
plt.close(fig)
print(f"[OK] Saved label histograms -> {hist_path}")

# %% [markdown]
# ## 4. Sample EEG Time-Series
# Subject 1, Trial 1, first 5 seconds after baseline removal.
# No filtering applied here – DEAP is already bandpassed 4-45 Hz.

# %%
sample_data = all_data[0]          # (40, 32, 8064)
BASELINE = 3 * SAMPLING_RATE       # 384 samples
trial_eeg = sample_data[0, :, BASELINE:BASELINE + 5*SAMPLING_RATE]  # (32, 640)

ch_indices = [DEAP_CHANNELS.index(ch) for ch in PLOT_CHANNELS]
time_axis  = np.arange(trial_eeg.shape[1]) / SAMPLING_RATE  # seconds

fig, axes = plt.subplots(len(PLOT_CHANNELS), 1,
                         figsize=(14, len(PLOT_CHANNELS) * 1.2), sharex=True)
fig.suptitle("Sample EEG signals -- Subject 1, Trial 1 (post-baseline, 5 s)", fontsize=12)
for ax, ch_name, ch_idx in zip(axes, PLOT_CHANNELS, ch_indices):
    ax.plot(time_axis, trial_eeg[ch_idx], linewidth=0.7)
    ax.set_ylabel(ch_name, fontsize=8, rotation=0, labelpad=28)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
eeg_path = os.path.join(FIGURES_DIR, "sample_eeg_signals.png")
fig.savefig(eeg_path, dpi=150)
plt.close(fig)
print(f"[OK] Saved sample EEG signals -> {eeg_path}")

# %% [markdown]
# ## 5. PSD Comparison Across Subjects
# Average Welch PSD of channel Fz per subject over all 40 trials.
# Shaded bands: theta (4-8), alpha (8-13), beta (13-30), gamma (30-45).

# %%
print("\nComputing average PSDs per subject ...")
ch_for_psd = DEAP_CHANNELS.index("Fz")  # frontal midline

fig, ax = plt.subplots(figsize=(10, 5))
palette = sns.color_palette("tab10", n_subjects)
for i, (data, fp) in enumerate(zip(all_data, filepaths)):
    subj_label = os.path.basename(fp).replace(".dat", "")
    psds = []
    for t in range(data.shape[0]):
        sig = data[t, ch_for_psd, BASELINE:]
        freqs, psd = welch(sig, fs=SAMPLING_RATE, nperseg=256)
        psds.append(psd)
    mean_psd = np.mean(psds, axis=0)
    ax.semilogy(freqs, mean_psd, linewidth=0.9, color=palette[i], label=subj_label)

ax.set_xlim([4, 45])
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("PSD (log scale)")
ax.set_title("Average PSD of Fz per subject (4-45 Hz)")
band_colors = {"theta(4-8)": (4,8,"#ffe4c4"), "alpha(8-13)": (8,13,"#c6e2ff"),
               "beta(13-30)": (13,30,"#d5f5d5"), "gamma(30-45)": (30,45,"#f5d5f5")}
for label, (lo, hi, col) in band_colors.items():
    ax.axvspan(lo, hi, alpha=0.12, color=col, label=label)
ax.legend(fontsize=7, ncol=4, loc="upper right")
plt.tight_layout()
psd_path = os.path.join(FIGURES_DIR, "psd_comparison.png")
fig.savefig(psd_path, dpi=150)
plt.close(fig)
print(f"[OK] Saved PSD comparison -> {psd_path}")

# %%
print("\n" + "=" * 60)
print("Phase 1 complete.  All figures in reports/figures/")
print("=" * 60)
