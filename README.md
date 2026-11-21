<div align="center">

# 🧠 EEG-Based Emotion Recognition

**Can EEG signals estimate how pleasant a person found a music video?**

A leakage-free machine-learning study on the DEAP dataset, with a Streamlit dashboard and a music-recommendation prototype.

![License](https://img.shields.io/badge/code%20license-Apache%202.0-blue)
![Dataset](https://img.shields.io/badge/dataset-DEAP%2C%2012%20subjects-orange)
![ML](https://img.shields.io/badge/ML-scikit--learn%20%7C%20XGBoost-F7931E)
![App](https://img.shields.io/badge/app-Streamlit-FF4B4B)
![Status](https://img.shields.io/badge/status-academic%20prototype-lightgrey)

</div>

> ⚠️ **Academic prototype. Not a medical or diagnostic tool.** It estimates *self-reported* valence for research demonstration only.

---

## ✨ Overview

We use 12 participants from the public **DEAP** dataset and cut every EEG recording into 4-second windows. Each window is described by **449 features**, and four classifiers are compared with a majority-class baseline.

- **Honest evaluation:** windows of one trial never cross the train/test split; results are reported for the same person and for unseen people (leave-one-subject-out), with Wilcoxon significance tests.
- **Streamlit dashboard:** EEG plots, predictions with an explicit *Uncertain* state, and an "honest check" from a model trained without that person.
- **Music recommendation demo:** simple rules combine the predicted valence with the user's energy preference and goal.

---

## 📊 Key results

| Question | Result |
| --- | --- |
| Binary valence, **same person** | 61.8% accuracy vs 56.5% baseline |
| Binary valence, **unseen person** | 56.1% (window) and 59.4% (trial) vs 52.7% and 56.5% baseline; **p = 0.53, not statistically significant** |
| 3-class valence, arousal, quadrants (unseen person) | no better than the baseline |
| Adding body signals (skin conductance, breathing, pulse, temperature) | did not help arousal (0.532 vs 0.529) |

**Takeaway:** there is a weak valence signal within a person, but generalisation to unseen people was not established with 12 participants.

---

## 🔬 Pipeline

```mermaid
flowchart LR
    A["DEAP files<br/>12 subjects x 40 trials"] --> B["Preprocessing<br/>baseline removal, normalisation"]
    B --> C["Windowing<br/>4 s windows, 2 s step"]
    C --> D["449 features<br/>per window"]
    D --> E["4 classifiers<br/>+ baseline"]
    E --> F["Evaluation<br/>trial-grouped CV and LOSO"]
    F --> G["Streamlit app<br/>+ music recommender"]
```

---

## 📦 Dataset

**DEAP** (Koelstra et al., 2012): 32 participants watched 40 one-minute music videos while EEG and body signals were recorded, then rated each video for valence, arousal, dominance and liking. This project uses **12 of the 32** participants (s01, s02, s03, s05, s07, s08, s09, s11, s15, s16, s22, s25), sampled at 128 Hz.

> The data is **not included** in this repository. DEAP is licensed for **academic research only**.

| Source | Link |
| --- | --- |
| Official DEAP page (licence agreement required) | https://www.eecs.qmul.ac.uk/mmv/datasets/deap/ |
| Kaggle copy used here (unofficial, 12 subjects) | https://www.kaggle.com/datasets/harshilgupta28/deap-dataset |

To fetch the Kaggle copy, then copy the `s*.dat` files from the printed folder into `data/`:

```bash
python -c "import kagglehub; print(kagglehub.dataset_download('harshilgupta28/deap-dataset'))"
```

---

## 🚀 Quick start

```bash
git clone https://github.com/shripadrathod1/EEG-Emotion-Recognition.git
cd EEG-Emotion-Recognition

python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Add the DEAP `.dat` files to `data/`, then run the scripts in order:

```bash
python notebooks/01_data_exploration.py
python notebooks/02_preprocessing_features.py            # slow, then cached
python notebooks/03_evaluation.py valence_binary all     # targets: valence_3class | valence_binary | arousal_binary
                                                         # feature sets: all | freq
python notebooks/04_significance.py
python notebooks/05_final_model.py                       # saves the model and honest LOSO predictions
python notebooks/06_trial_level_test.py

streamlit run app/app.py
```

Optional: `07_peripheral_features.py` and `08_multimodal_evaluation.py` test body signals and the quadrant target. The app needs the DEAP files and the files generated above, so run the scripts first.

---

## 🗂️ Project structure

```text
EEG-Emotion-Recognition/
├── app/app.py          # Streamlit dashboard
├── data/               # music_catalog.csv (DEAP files go here, not included)
├── notebooks/          # 01-08: exploration, features, evaluation, final model
├── src/                # loaders, preprocessing, features, recommender
├── tests/              # recommender unit tests
├── reports/            # result tables, figures, predictions
├── requirements.txt
└── LICENSE
```

---

## ⚠️ Limitations

- **Small sample:** 12 of 32 subjects, with strong individual differences.
- **Not significant for unseen people** (Wilcoxon p = 0.53); all subjects watched the same 40 videos.
- **No delta band:** the DEAP files are band-passed at 4-45 Hz.
- **Music demo:** the catalog values in `data/music_catalog.csv` are illustrative, arousal is not predicted (energy is chosen by the user), and no user study was done.
- **Self-reported labels;** not clinically validated and not for diagnosis.

---

## 📚 Citation, licence and team

Koelstra, S. et al. (2012). *DEAP: A Database for Emotion Analysis Using Physiological Signals.* IEEE Transactions on Affective Computing, 3(1), 18-31. https://doi.org/10.1109/T-AFFC.2011.15

Code licensed under **Apache-2.0** (see [LICENSE](LICENSE)); the DEAP dataset has its own licence.
