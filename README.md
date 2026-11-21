# EEG-Based Emotion Recognition Using Machine Learning

A final-year major project that classifies emotional valence and arousal from EEG signals
using the DEAP dataset and classical machine-learning methods, coupled with an emotion-aware music recommendation prototype.
This is an **academic prototype** — not a medical or diagnostic tool.

---

## Dataset

| Property | Value |
|---|---|
| Dataset | DEAP (Koelstra et al., 2012) |
| Subjects used | 12 of 32 — s01, s02, s03, s05, s07, s08, s09, s11, s15, s16, s22, s25 |
| EEG channels | 32 (standard 10-20 placement; channels 33-40 are peripheral signals, discarded) |
| Sampling rate | 128 Hz |
| Trials per subject | 40 (one per music video clip) |
| Baseline removed | First 3 s (384 samples) of each trial |
| Pre-processing applied by DEAP | Band-pass filtered 4-45 Hz (delta band therefore unavailable) |
| Windowing | 4 s windows (512 samples), 2 s step (256 samples) → 29 windows per trial |
| Total windows | 12 × 40 × 29 = 13,920 |
| Features | 449 per window (256 time-domain + 128 band-power + 64 band-ratios + 1 frontal asymmetry) |

---

## Project Structure

```
eeg-emotion-recognition/
├── data/
│   ├── music_catalog.csv        # ~100 tracks with illustrative valence & energy
│   └── features.parquet         # extracted features cache
├── notebooks/
│   ├── 01_data_exploration.py   # Phase 1: load, plot EEG, PSD, label histograms
│   ├── 02_preprocessing_features.py  # Phase 2: baseline removal, normalisation, windowing, features → data/features.parquet
│   ├── 03_evaluation.py         # Phase 3: GroupKFold + LOSO for all targets/feature sets
│   ├── 04_significance.py       # Phase 4: Wilcoxon tests on per-subject LOSO accuracy
│   ├── 05_final_model.py        # Phase 5: best model (LR, binary valence) trained on all subjects
│   └── 06_trial_level_test.py   # Phase 6: trial-level LOSO accuracy vs majority baseline
├── src/
│   ├── data_loader.py           # find_subject_files, load_subject, DEAP_CHANNELS
│   ├── preprocessing.py         # baseline removal, per-subject normalisation, windowing
│   ├── features.py              # extract_features_window, extract_features_subject
│   ├── train.py                 # make_pipelines, subject_dependent_cv, loso_evaluation
│   ├── evaluate.py              # plot_confusion_matrix, save_comparison_table, etc.
│   └── recommender.py           # emotion-aware music recommendation engine
├── tests/
│   └── test_recommender.py      # recommender unit tests
├── models/
│   └── final_valence_binary_lr.joblib   # saved pipeline + subject stats
├── reports/
│   ├── figures/                 # confusion matrix, feature importance, EDA plots
│   ├── phase3_results_*.csv     # per-subject per-model accuracy and macro-F1
│   ├── loso_predictions_valence_binary.csv  # per-window LOSO predictions
│   └── feedback_log.csv         # interactive user feedback log (thumbs up/down)
├── app/
│   └── app.py                   # Streamlit dashboard (prediction & music recommendation)
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place DEAP .dat files in data/
#    (download via kagglehub: harshilgupta28/deap-dataset)
```

---

## Running the Notebooks and App

Run the scripts **in order** from the project root.
Every script caches its heavy outputs so re-runs are fast.

```bash
# Phase 1 – data exploration (EDA plots saved to reports/figures/)
python notebooks/01_data_exploration.py

# Phase 2 – preprocessing + feature extraction (saves data/features.parquet)
python notebooks/02_preprocessing_features.py

# Phase 3 – model evaluation: GroupKFold + LOSO (saves reports/phase3_results_*.csv)
python notebooks/03_evaluation.py

# Phase 4 – Wilcoxon significance tests on per-subject LOSO accuracy
python notebooks/04_significance.py

# Phase 5 – final model: Logistic Regression, binary valence, trained on all subjects
#            saves models/final_valence_binary_lr.joblib and reports/loso_predictions_valence_binary.csv
python notebooks/05_final_model.py

# Phase 6 – trial-level LOSO accuracy vs per-subject majority baseline
python notebooks/06_trial_level_test.py

# Run recommender unit tests
python tests/test_recommender.py
```

```bash
# Launch the Streamlit dashboard
streamlit run app\app.py
```

> **Note:** MNE-Python is installed but not used in the pipeline — the DEAP data arrives
> pre-processed (band-passed, downsampled) so raw EEG handling with MNE is unnecessary.

---

## Results

All numbers are averaged across the 12 subjects.
"Majority baseline" always predicts the most common class for that subject.
Evaluation never mixes windows of one trial across the train/test boundary.

### Binary Valence (negative / positive, threshold = 5)

| Feature set | Protocol | Model | Accuracy | Macro F1 | Baseline Acc |
|---|---|---|---|---|---|
| All features | Subject-dependent (GroupKFold) | Logistic Regression | 0.618 | 0.596 | 0.565 |
| All features | Subject-dependent (GroupKFold) | SVM (RBF) | 0.594 | 0.567 | 0.565 |
| All features | Subject-dependent (GroupKFold) | Random Forest | 0.591 | 0.569 | 0.565 |
| All features | Subject-dependent (GroupKFold) | XGBoost | 0.595 | 0.576 | 0.565 |
| All features | LOSO (unseen subjects) | Logistic Regression | 0.561 | 0.555 | 0.527 |
| All features | LOSO (unseen subjects) | SVM (RBF) | 0.561 | 0.555 | 0.527 |
| Freq-domain only | Subject-dependent (GroupKFold) | Logistic Regression | 0.615 | 0.591 | 0.565 |
| Freq-domain only | LOSO (unseen subjects) | Logistic Regression | 0.535 | 0.528 | 0.527 |

**Final model (LR, all features, LOSO):**
- Window-level accuracy: **56.1%** vs baseline 52.7%
- Trial-level accuracy (average window probabilities): **59.4%** vs per-subject majority baseline 56.5%
- Better than baseline in 7 of 12 subjects (mean difference +2.9 percentage points, Wilcoxon p = 0.53 — not statistically significant)
- Trial-level accuracy ranged from 45% to 77.5% across subjects

### Binary Arousal (low / high, threshold = 5)

| Feature set | Protocol | Model | Accuracy | Macro F1 | Baseline Acc |
|---|---|---|---|---|---|
| All features | Subject-dependent (GroupKFold) | Logistic Regression | 0.618 | 0.559 | 0.608 |
| All features | LOSO (unseen subjects) | Logistic Regression | 0.505 | 0.494 | 0.529 |

Models did not consistently beat the arousal baseline in the LOSO setting.

### 3-Class Valence (negative / neutral / positive)

| Protocol | Model | Accuracy | Macro F1 | Baseline Acc |
|---|---|---|---|---|
| Subject-dependent | Logistic Regression | 0.465 | 0.402 | 0.448 |
| LOSO | Logistic Regression | 0.360 | 0.326 | 0.406 |

Three-class valence was at or below chance in the LOSO setting.

---

## Emotion-Aware Music Recommendation Layer

An interactive downstream recommendation module (`src/recommender.py`) translates predicted EEG valence into music suggestions using `data/music_catalog.csv` (~100 popular tracks):

- **Negative + Match:** Returns tracks with low valence ($< 0.40$), filtered by the user's chosen energy level (`calm`, `medium`, or `energetic`).
- **Negative + Improve:** Returns uplifting transition tracks with moderate valence ($0.55 - 0.80$) and moderate energy ($0.35 - 0.75$) to help elevate mood.
- **Positive:** Returns high-valence tracks ($> 0.60$) tailored to the user's energy preference.
- **Uncertain State ($|p - 0.5| < 0.05$):** Returns balanced, neutral options ($0.40 - 0.60$) accompanied by an explicit prompt inviting the user to specify their mood.
- **Interactive Feedback:** Users can log ratings (👍 / 👎) per track directly from the Streamlit app into `reports/feedback_log.csv`.

> **Note on Music Catalog:** All valence and energy scores in `data/music_catalog.csv` are illustrative values, not official audio analysis; no audio files are stored or distributed.

---

## Limitations

- **Small sample:** Only 12 of DEAP's 32 subjects, with strong individual differences.
  Cross-subject results should be interpreted with caution.
- **No delta band:** The data is pre-processed with a 4–45 Hz band-pass filter, so delta
  (0–4 Hz) features are unavailable.
- **Shared stimuli:** All subjects watched the same 40 music-video clips, so some
  cross-subject consistency may reflect the stimuli rather than a generalisable emotion signature.
- **Scalp gamma artifact:** Gamma-band power (30–45 Hz) on scalp EEG can be contaminated
  by electromyographic (muscle) artifacts.
- **Near-chance cross-subject accuracy:** Binary valence improved over the majority baseline
  in 7 of 12 subjects, but the improvement (+2.9 pp at trial level) is not statistically
  significant (Wilcoxon p = 0.53). Three-class valence and arousal showed no reliable signal
  for unseen subjects.
- **Not a medical tool:** This prototype is submitted as an academic project.
  It has not been validated clinically and must not be used for any diagnostic purpose.
- **Self-reported labels:** DEAP labels are participants' own ratings of how they felt,
  which may not align with observable neural patterns.
- **Music Recommender Limitations:**
  - Arousal is not predicted by the model (no better than chance in our evaluation); energy level is chosen manually by the user.
  - Music recommendations are a demonstration prototype, not a clinically validated mood intervention.
  - Track metrics in `data/music_catalog.csv` are illustrative estimates, not official laboratory acoustic extractions.
