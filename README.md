<h1 align="center">EEG-Based Emotion Recognition</h1> <p align="center"> <em>Can EEG signals estimate how pleasant a person found a music video? A leakage-free machine-learning study on the DEAP dataset, with a Streamlit dashboard and a rule-based music recommendation prototype.</em> </p> <p align="center"> <img alt="License" src="https://img.shields.io/badge/code%20license-Apache%202.0-blue"> <img alt="Dataset" src="https://img.shields.io/badge/dataset-DEAP%20(12%20of%2032%20subjects)-orange"> <img alt="scikit-learn" src="https://img.shields.io/badge/ML-scikit--learn%20%7C%20XGBoost-F7931E"> <img alt="Streamlit" src="https://img.shields.io/badge/app-Streamlit-FF4B4B"> <img alt="Status" src="https://img.shields.io/badge/status-academic%20prototype-lightgrey"> </p>

Academic prototype. This is not a medical or diagnostic tool. It estimates self-reported valence for a research demonstration only.

Contents
Overview
Key results at a glance
Dataset and how to get it
Pipeline
Methodology in detail
Detailed results
Streamlit application
Music recommendation layer
Repository structure
Getting started
Reproducibility notes
Limitations
Responsible use
Future work
Citation, licence and team
Overview

Research question. Can patterns in EEG recordings help estimate whether a participant reported a positive or negative experience while watching a music video, and does such an estimate work for people the model has never seen?

What this repository contains

A complete, reproducible pipeline on the public DEAP dataset: baseline removal, per-subject normalisation, 4-second windowing, 449 EEG features per window, feature selection, and four classifiers (Logistic Regression, SVM, Random Forest, XGBoost) compared with a majority-class baseline.
A leakage-free evaluation (windows of one trial never cross the train/test boundary), reported two ways: subject-dependent and leave-one-subject-out (LOSO), with per-subject Wilcoxon significance tests.
An optional experiment adding peripheral body signals (skin conductance, respiration, pulse, temperature) and a four-class valence-arousal quadrant target.
A Streamlit dashboard that shows the signals, the prediction with an explicit Uncertain state, an "honest check" from a model trained without that person, and model performance.
A rule-based music recommendation prototype driven by the valence state, the user's energy preference and their goal (match or improve mood).

Honest summary. Binary valence shows a weak signal within a person and a smaller, statistically non-significant advantage for unseen people. Three-class valence, arousal and the quadrants were not better than the majority baseline for unseen people. The results illustrate how hard cross-subject EEG emotion recognition is with 12 participants.

Key results at a glance
Question	Result
Binary valence, same person	61.8% accuracy (Logistic Regression) vs 56.5% majority baseline; better in 8 of 12 people, Wilcoxon p = 0.077 (borderline)
Binary valence, unseen person, window level	56.1% vs 52.7% baseline; better in 7 of 12 people, p = 0.52
Binary valence, unseen person, trial level (average of 29 windows)	59.4% vs 56.5% per-subject baseline; better in 7 of 12 people (mean +2.9 pp), p = 0.53, not statistically significant; 45% to 77.5% across people
3-class valence, binary arousal, 4 quadrants (unseen person)	not better than the majority baseline
Adding skin conductance, respiration, pulse and temperature	did not improve arousal (best 0.532 vs 0.529 baseline)

All numbers are means over the 12 subjects. Evaluation never places windows of one trial on both sides of a split.

Dataset and how to get it

DEAP (Database for Emotion Analysis using Physiological Signals; Koelstra et al., 2012) recorded 32 participants while they watched 40 one-minute music-video excerpts. After each video the participants rated valence, arousal, dominance and liking on 1-9 scales.

Property	Value used here
Subjects used	12 of 32: s01, s02, s03, s05, s07, s08, s09, s11, s15, s16, s22, s25
Trials	40 per subject (one per video), 480 in total
Channels	40 per trial: 32 EEG (10-20 placement) + 8 peripheral (hEOG, vEOG, zEMG, tEMG, GSR, respiration, plethysmograph, temperature)
Sampling rate	128 Hz
Trial layout	3 s resting baseline + 60 s video = 8,064 samples
Shape per subject file	data (40, 40, 8064), labels (40, 4: valence, arousal, dominance, liking)
Already applied by DEAP	downsampled to 128 Hz, EOG artefacts removed, band-pass filtered 4-45 Hz (so the delta band is not available)
Where to download it

The data is not included in this repository (size and licence). DEAP is licensed for academic research only, so please follow the dataset's own terms.

Source	Link	Notes
Official DEAP page (authoritative)	https://www.eecs.qmul.ac.uk/mmv/datasets/deap/	Access requires signing the DEAP end-user licence agreement and requesting credentials.
Official download page	https://www.eecs.qmul.ac.uk/mmv/datasets/deap/download.html	Credentials are required to download; applications are for people affiliated with an academic or research institute.
Official dataset description	https://www.eecs.qmul.ac.uk/mmv/datasets/deap/readme.html	File formats, channel list and label description.
Kaggle copy used in this project (unofficial, third-party upload, 12 subjects)	https://www.kaggle.com/datasets/harshilgupta28/deap-dataset	Free Kaggle account required. This is the copy we used; it contains the 12 subjects listed above.

There is no official one-click direct download, because DEAP requires a licence agreement. To fetch the Kaggle copy from Python:

bash
python -c "import kagglehub; print(kagglehub.dataset_download('harshilgupta28/deap-dataset'))"

The command prints the folder where the files were saved. Copy the s*.dat files from that folder into this project's data/ folder.

Pipeline
DEAP files12 subjects x 40 trials
Preprocessingbaseline removal,per-subject normalisation
Windowing4 s windows, 2 s step
Feature extraction449 EEG features perwindow
Feature selection + 4classifiers+ majority baseline
Leakage-free evaluationtrial-grouped CV and LOSO
Streamlit appprediction + musicrecommendation

Each script reads a file and writes a file, so any step can be re-run without redoing the earlier ones.

Methodology in detail
Preprocessing and segmentation
Baseline removal: the first 3 s (384 samples) of each trial, the resting period before the video, are discarded.
Normalisation: each EEG channel is normalised per subject, using the mean and standard deviation over all 40 trials of that subject. This reduces amplitude differences between people but keeps differences between trials (per-trial normalisation would make time-domain features nearly constant).
Windowing: each 60 s trial is cut into 4 s windows (512 samples) with a 2 s step (256 samples), giving 29 windows per trial and 12 x 40 x 29 = 13,920 windows.
Labels
Target	Definition	Class balance
Binary valence	rating above 5 = high (positive)	47.3% low / 52.7% high
Binary arousal	rating above 5 = high	47.1% low / 52.9% high
3-class valence	up to 4 negative, above 4 up to 6 neutral, above 6 positive	30.6% / 28.7% / 40.6%
Quadrant	2 x binary valence + binary arousal	24.0% / 23.3% / 23.1% / 29.6%

Labels are the participants' own ratings: the models predict how people said they felt, not a measured emotion.

Features: 449 per window
Group	Count	Description
Time domain	256	per channel: mean, variance, standard deviation, RMS, minimum, maximum, skewness, kurtosis
Band power	128	per channel: log power in theta (4-8 Hz), alpha (8-13 Hz), beta (13-30 Hz), gamma (30-45 Hz)
Band ratios	64	per channel: alpha/beta and theta/alpha
Frontal alpha asymmetry	1	left-right frontal alpha difference

An optional experiment adds 64 peripheral features (8 statistics for each of the 8 body channels).

Models

Every model sits inside a scikit-learn pipeline (variance threshold, standard scaling, SelectKBest with the ANOVA F-score, k = 100, then the classifier), so nothing is fitted on test data. Hyper-parameters were fixed in advance and not tuned; all random seeds are 42.

Model	Settings
Majority-class baseline	always predicts the most frequent training class
Logistic Regression	C = 0.1, up to 2000 iterations
SVM	RBF kernel, C = 1
Random Forest	100 trees
XGBoost	200 trees, depth 4, learning rate 0.1

Before the pipeline, each feature is also standardised per subject. This uses no labels, but in LOSO the held-out person is standardised with their own unlabelled recordings, which is a calibration assumption.

Evaluation protocols

Neighbouring windows overlap and look almost identical, so a random window split leaks information and inflates accuracy. Splits are therefore made on groups:

Subject-dependent: per subject, 5-fold stratified cross-validation with all windows of a trial in the same fold (StratifiedGroupKFold).
Leave-one-subject-out (LOSO): train on 11 subjects, test on the 12th, repeat for all 12.
Trial-level voting: the predicted probabilities of the 29 windows of a trial are averaged to give one prediction per trial.
Metrics and statistics

Accuracy and macro F1 are reported next to the majority baseline. The unit of analysis is the person: for each model, the 12 per-subject differences from the baseline are tested with the Wilcoxon signed-rank test. Many comparisons are made without correction, so p-values are indicative.

Detailed results

All values are means over the 12 subjects.

Binary valence (negative / positive, threshold 5)
Protocol	Model	Accuracy	Macro F1	Majority baseline
Subject-dependent	Logistic Regression	0.618	0.596	0.565
Subject-dependent	SVM (RBF)	0.594	0.567	0.565
Subject-dependent	Random Forest	0.591	0.569	0.565
Subject-dependent	XGBoost	0.595	0.576	0.565
LOSO (unseen subjects)	Logistic Regression	0.561	0.555	0.527
LOSO (unseen subjects)	SVM (RBF)	0.561	0.555	0.527
LOSO (unseen subjects)	Random Forest	0.539	0.531	0.527
LOSO (unseen subjects)	XGBoost	0.553	0.544	0.527

Frequency-domain features only (Logistic Regression): 0.615 subject-dependent and 0.535 LOSO, so the time-domain statistics add a little in the unseen-person setting.

Final model (Logistic Regression, all EEG features, LOSO)

Window level: 56.1% vs 52.7% baseline.
Trial level (average of window probabilities): 59.4% vs 56.5% per-subject majority baseline.
Better than baseline in 7 of 12 subjects (mean difference +2.9 percentage points), Wilcoxon p = 0.53, not statistically significant.
Trial-level accuracy ranges from 45% to 77.5% across subjects.
Binary arousal (low / high, threshold 5)
Protocol	Model	Accuracy	Macro F1	Majority baseline
Subject-dependent	Logistic Regression	0.618	0.559	0.608
Subject-dependent	SVM (RBF)	0.611	0.540	0.608
Subject-dependent	Random Forest	0.605	0.547	0.608
Subject-dependent	XGBoost	0.610	0.559	0.608
LOSO	Logistic Regression	0.505	0.494	0.529
LOSO	SVM (RBF)	0.480	0.473	0.529
LOSO	Random Forest	0.509	0.498	0.529
LOSO	XGBoost	0.506	0.491	0.529

Models did not beat the arousal baseline for unseen subjects.

3-class valence (negative / neutral / positive)
Protocol	Model	Accuracy	Macro F1	Majority baseline
Subject-dependent	Logistic Regression	0.465	0.402	0.448
Subject-dependent	SVM (RBF)	0.455	0.371	0.448
Subject-dependent	Random Forest	0.445	0.364	0.448
Subject-dependent	XGBoost	0.452	0.381	0.448
LOSO	Logistic Regression	0.360	0.326	0.406
LOSO	SVM (RBF)	0.379	0.334	0.406
LOSO	Random Forest	0.391	0.337	0.406
LOSO	XGBoost	0.391	0.345	0.406

Three-class valence was at or below the baseline for unseen subjects.

Peripheral body signals and quadrants (optional experiment)

Features from skin conductance, respiration, plethysmograph (pulse) and temperature ("autonomic" set), alone or combined with EEG, were evaluated with the same protocols.

Target	Features	LOSO best accuracy	Majority baseline
Binary arousal	autonomic only	0.532 (Random Forest)	0.529
Binary arousal	EEG + autonomic	0.532 (Random Forest)	0.529
Binary valence	EEG + autonomic	0.571 (Logistic Regression)	0.527
Quadrant (4 classes)	EEG	0.276 (XGBoost)	0.296
Quadrant (4 classes)	EEG + autonomic	0.283 (XGBoost)	0.296

The autonomic signals did not rescue arousal prediction. The small valence gain over EEG alone (0.571 vs 0.561) is within the spread between subjects. The EOG and EMG channels were excluded from the autonomic set because they reflect eye and facial-muscle activity, not brain or autonomic signals.

Streamlit application
bash
streamlit run app/app.py
Tab	What it shows
Prediction	choose subject, trial, window and EEG channels; EEG traces and band-power chart; predicted state (or Uncertain when the probability is within 0.05 of 0.5), probability, true self-report, a table of the features that drove the prediction, and an honest-check box showing what a model trained without that subject predicted
Model performance	comparison table of all runs, classification reports at window and trial level, confusion matrices, feature importance
About and limitations	summary of findings and limitations
Music recommendation	valence state (model or user), energy preference, goal; recommended tracks with thumbs up/down feedback

The saved demo model is trained on all 12 subjects, so a sample picked in the demo was part of its training data and looks better than real performance. The honest-check box and the LOSO tables show the realistic numbers.

Music recommendation layer

src/recommender.py maps a valence state to tracks from data/music_catalog.csv (about 100 tracks) with simple, transparent rules:

Valence state	Goal	Tracks returned
Negative	Match mood	valence below 0.40, filtered by the user's energy choice
Negative	Improve mood	valence 0.55 to 0.80 and moderate energy (0.35 to 0.75)
Positive	either	valence above 0.60, filtered by the user's energy choice
Uncertain (probability within 0.05 of 0.5)	either	neutral tracks (valence 0.40 to 0.60) and a prompt asking the user to state their mood

Energy is chosen by the user (calm, medium, energetic) because arousal was not predicted better than chance. Thumbs up/down votes are appended to reports/feedback_log.csv for demonstration. Unit tests: python tests/test_recommender.py.

Catalog note. The valence and energy values in data/music_catalog.csv are illustrative values, not official audio analysis. No audio files are stored or distributed. Recommendations are a demonstration and not a validated mood intervention; no user study was conducted.

Repository structure
text
EEG-Emotion-Recognition/
├── app/
│   └── app.py                          # Streamlit dashboard
├── data/
│   ├── README.md                       # where to get the DEAP data
│   ├── music_catalog.csv               # ~100 tracks, illustrative valence/energy
│   ├── s01.dat ... s25.dat             # DEAP files (NOT in the repository; add them yourself)
│   ├── features.parquet                # generated by notebooks/02 (not in the repository)
│   └── peripheral_features.parquet     # generated by notebooks/07 (not in the repository)
├── notebooks/
│   ├── 01_data_exploration.py          # shapes, rating statistics, EEG and PSD plots
│   ├── 02_preprocessing_features.py    # baseline removal, normalisation, windows, 449 features
│   ├── 03_evaluation.py                # subject-dependent + LOSO for a chosen target / feature set
│   ├── 04_significance.py              # Wilcoxon tests against the baseline
│   ├── 05_final_model.py               # final Logistic Regression, voting, figures, saved model
│   ├── 06_trial_level_test.py          # per-subject trial-level test
│   ├── 07_peripheral_features.py       # 64 body-signal features
│   └── 08_multimodal_evaluation.py     # EEG + body signals, including the quadrant target
├── src/
│   ├── data_loader.py                  # locate and load subject files
│   ├── preprocessing.py                # baseline removal, normalisation, windowing
│   ├── features.py                     # feature extraction
│   ├── train.py, evaluate.py           # helper modules (the final experiments run from notebooks/)
│   └── recommender.py                  # rule-based music recommender
├── tests/
│   └── test_recommender.py             # recommender unit tests
├── models/                             # generated: final_valence_binary_lr.joblib (not in the repository)
├── reports/
│   ├── figures/                        # EDA plots, confusion matrix, feature importance
│   ├── phase3_results_*.csv            # per-subject accuracy and macro F1 for every run
│   ├── loso_predictions_valence_binary.csv
│   └── feedback_log.csv                # generated by the app (not in the repository)
├── requirements.txt
├── LICENSE
└── README.md
Getting started
1. Install
bash
git clone https://github.com/shripadrathod1/EEG-Emotion-Recognition.git
cd EEG-Emotion-Recognition

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
2. Add the data

Download DEAP (see Dataset and how to get it) and put the sXX.dat files in data/.

3. Run the pipeline

Run from the project root, one script at a time. Results are written to data/, reports/ and models/.

bash
# 1. Exploration: plots in reports/figures/
python notebooks/01_data_exploration.py

# 2. Preprocessing and features -> data/features.parquet (slow: tens of minutes, then cached)
python notebooks/02_preprocessing_features.py

# 3. Evaluation: one target and feature set per run -> reports/phase3_results_<target>_<set>.csv
#    target: valence_3class | valence_binary | arousal_binary    set: all | freq
python notebooks/03_evaluation.py valence_3class all
python notebooks/03_evaluation.py valence_binary all
python notebooks/03_evaluation.py valence_binary freq
python notebooks/03_evaluation.py arousal_binary all
python notebooks/03_evaluation.py arousal_binary freq

# 4. Wilcoxon significance tests for every result file
python notebooks/04_significance.py

# 5. Final model: saves models/final_valence_binary_lr.joblib,
#    reports/loso_predictions_valence_binary.csv and the figures
python notebooks/05_final_model.py

# 6. Trial-level, per-subject test
python notebooks/06_trial_level_test.py

Optional body-signal and quadrant experiment:

bash
python notebooks/07_peripheral_features.py
#    target: valence_binary | arousal_binary | quadrant
#    set:    eeg | auto | all_periph | eeg+auto | eeg+all
python notebooks/08_multimodal_evaluation.py arousal_binary auto
python notebooks/08_multimodal_evaluation.py arousal_binary eeg+auto
python notebooks/08_multimodal_evaluation.py quadrant eeg+auto

Typical run time is a few minutes per evaluation run, and the feature extraction in step 2 is the slowest step.

4. Test and launch
bash
python tests/test_recommender.py
streamlit run app/app.py

The app needs the DEAP files in data/ and the files generated by steps 2 and 5, so it cannot start on a fresh clone until those steps have been run.

Reproducibility notes
All random seeds are fixed to 42; hyper-parameters were not tuned on test data.
Heavy outputs are cached (features.parquet, peripheral_features.parquet, the saved model).
On Windows PowerShell, set $env:PYTHONIOENCODING="utf-8" before running scripts that print special characters.
NumPy 2 or newer is assumed (np.trapezoid is used instead of the removed np.trapz). Exact versions are in requirements.txt.
MNE-Python is not used: the DEAP files arrive preprocessed (band-passed, downsampled), so raw EEG handling is not needed.
A regression check confirmed that the multimodal evaluation script reproduces the earlier binary-valence results exactly.
Limitations
Small sample: 12 of DEAP's 32 subjects (480 independent trials); strong individual differences. Cross-subject results should be interpreted with caution.
Not significant for unseen people: binary valence improved over the baseline in 7 of 12 subjects (+2.9 pp at trial level), but Wilcoxon p = 0.53.
No delta band: the data is band-passed at 4-45 Hz.
Shared stimuli: all subjects watched the same 40 videos, so some cross-subject consistency may reflect the videos rather than a generalisable emotion signature.
Scalp gamma artefacts: gamma power (30-45 Hz) can be contaminated by muscle activity; the feature-importance charts are descriptive only and are not neuroscience findings.
Self-reported labels: DEAP labels are ratings of how participants felt and may not align with observable neural patterns.
Per-subject standardisation: in LOSO, the held-out person's features are standardised with their own unlabelled data (a calibration assumption).
Demo model: the application model is trained on all 12 subjects.
Recommender: arousal is not predicted (energy is chosen by the user), catalog values are illustrative, and no user study was conducted.
Not clinically validated and must not be used for any diagnostic purpose.
Responsible use

EEG is sensitive personal data. This project uses only an anonymised, publicly available research dataset and collected no new data. Any real deployment would need informed consent, secure storage, clear limits on use and independent validation. The system estimates self-reported valence patterns for academic demonstration only.

Future work
Use all 32 DEAP subjects and additional datasets to raise statistical power.
Study subject adaptation, short per-user calibration and transfer learning.
Explore temporal and deep-learning models with rigorous grouped validation.
Test whole-trial autonomic features for arousal (4-second windows may be too short for slow skin-conductance responses).
Replace the illustrative catalog with measured audio features from a licensed dataset and run a user study with ethical approval.
Move from offline files to live EEG acquisition.
Citation, licence and team

Dataset citation

bibtex
@article{koelstra2012deap,
  title   = {DEAP: A Database for Emotion Analysis Using Physiological Signals},
  author  = {Koelstra, Sander and M{\"u}hl, Christian and Soleymani, Mohammad and Lee, Jong-Seok and
             Yazdani, Ashkan and Ebrahimi, Touradj and Pun, Thierry and Nijholt, Anton and Patras, Ioannis},
  journal = {IEEE Transactions on Affective Computing},
  volume  = {3},
  number  = {1},
  pages   = {18--31},
  year    = {2012},
  doi     = {10.1109/T-AFFC.2011.15}
}

Licence. The code in this repository is released under the Apache License 2.0 (see LICENSE). The DEAP dataset has its own licence (academic research only) and is not covered by it.

Team. Atharv Mandhare, Ishika Agarwal, Shripad Rathod and Akash Kotwal. Computer Engineering, 2026-2027.