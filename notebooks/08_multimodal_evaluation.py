"""
08_multimodal_evaluation.py
---------------------------
Multimodal evaluation script evaluating EEG and peripheral physiological features
for emotion recognition across valence_binary, arousal_binary, and quadrant.
"""

import sys, time, warnings, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent

# ---- CLI ARGS ----
# Target: valence_binary | arousal_binary | quadrant
# Feature set: eeg | auto | all_periph | eeg+auto | eeg+all
TARGET = sys.argv[1] if len(sys.argv) > 1 else "valence_binary"
FEATS = sys.argv[2] if len(sys.argv) > 2 else "eeg"

valid_targets = ["valence_binary", "arousal_binary", "quadrant"]
valid_feats = ["eeg", "auto", "all_periph", "eeg+auto", "eeg+all"]

assert TARGET in valid_targets, f"Invalid target '{TARGET}'. Must be one of {valid_targets}"
assert FEATS in valid_feats, f"Invalid feature set '{FEATS}'. Must be one of {valid_feats}"

SEED = 42
SUBJ, TRIAL = "subject_id", "trial_id"

# ---- LOAD & MERGE DATA ----
eeg_path = ROOT / "data" / "features.parquet"
per_path = ROOT / "data" / "peripheral_features.parquet"

eeg_df = pd.read_parquet(eeg_path)
per_df = pd.read_parquet(per_path)

df = eeg_df.merge(
    per_df,
    on=["subject_id", "trial_id", "window_id"],
    how="inner",
    validate="one_to_one",
)
assert len(df) == len(eeg_df), f"Row count mismatch after merge: {len(df)} vs {len(eeg_df)}"

# ---- SMOKE MODE CHECK ----
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    smoke_subjs = sorted(df[SUBJ].unique())[:3]
    df = df[df[SUBJ].isin(smoke_subjs)].copy().reset_index(drop=True)
    print(f"SMOKE mode active: using first 3 subjects: {smoke_subjs}")

# ---- FEATURE SETS ----
eeg_meta = ["subject_id", "trial_id", "window_id", "valence_3class", "valence_binary", "arousal_binary"]
eeg_cols = [c for c in eeg_df.columns if c not in eeg_meta]

periph_meta = ["subject_id", "trial_id", "window_id"]
all_periph_cols = [c for c in per_df.columns if c not in periph_meta]
auto_cols = [c for c in all_periph_cols if c.split("_")[0] in ["GSR", "RESP", "PLETH", "TEMP"]]

if FEATS == "eeg":
    feat_cols = eeg_cols
elif FEATS == "auto":
    feat_cols = auto_cols
elif FEATS == "all_periph":
    feat_cols = all_periph_cols
elif FEATS == "eeg+auto":
    feat_cols = eeg_cols + auto_cols
elif FEATS == "eeg+all":
    feat_cols = eeg_cols + all_periph_cols
else:
    raise ValueError(f"Unknown feature set: {FEATS}")

LABEL_OR_ID = {
    "subject_id", "trial_id", "window_id",
    "valence_3class", "valence_binary", "arousal_binary", "quadrant",
}
assert not any(c in LABEL_OR_ID for c in feat_cols), "Label or ID column leaked into feature set"
print("target:", TARGET, "| feature set:", FEATS, "->", len(feat_cols), "features")

# ---- TARGET ----
if TARGET == "quadrant":
    df["quadrant"] = 2 * df["valence_binary"].values.astype(int) + df["arousal_binary"].values.astype(int)

y = df[TARGET].values.astype(int)
print("classes:", np.unique(y), "| balance:", np.round(np.bincount(y) / len(y), 3))
print("windows:", len(df), "| subjects:", df[SUBJ].nunique())

# ---- PER-SUBJECT FEATURE STANDARDIZATION ----
X = df.groupby(SUBJ)[feat_cols].transform(
    lambda c: (c - c.mean()) / (c.std() + 1e-8)
).values
subj = df[SUBJ].values
trial_grp = (df[SUBJ].astype(str) + "_" + df[TRIAL].astype(str)).values

# ---- MODELS ----
k_param = "all" if len(feat_cols) <= 100 else 100


def make_models():
    sel = lambda: [
        VarianceThreshold(1e-6),
        StandardScaler(),
        SelectKBest(f_classif, k=k_param),
    ]
    return {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": make_pipeline(*sel(), LogisticRegression(max_iter=2000, C=0.1)),
        "SVM (RBF)": make_pipeline(*sel(), SVC(C=1.0, kernel="rbf")),
        "Random Forest": make_pipeline(
            *sel(),
            RandomForestClassifier(100, n_jobs=-1, random_state=SEED),
        ),
        "XGBoost": make_pipeline(
            *sel(),
            XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.1,
                n_jobs=-1,
                random_state=SEED,
                eval_metric="mlogloss",
            ),
        ),
    }


def score(y_true, y_pred):
    return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="macro")


# Fallback tracker
fallback_count = 0


def fit_and_predict(model, X_tr, y_tr, X_te):
    global fallback_count
    try:
        model.fit(X_tr, y_tr)
        return model.predict(X_te)
    except ValueError:
        fallback_count += 1
        vals, counts = np.unique(y_tr, return_counts=True)
        maj_class = vals[np.argmax(counts)]
        return np.full(len(X_te), maj_class)


# %% Protocol A: subject-dependent (group split by TRIAL, no window leakage)
rows_dep = []
t0 = time.time()
for s in np.unique(subj):
    m = subj == s
    Xs, ys, gs = X[m], y[m], trial_grp[m]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    preds = {n: np.empty_like(ys) for n in make_models()}
    for tr, te in cv.split(Xs, ys, gs):
        for name, model in make_models().items():
            preds[name][te] = fit_and_predict(model, Xs[tr], ys[tr], Xs[te])
    for name, p in preds.items():
        acc, f1 = score(ys, p)
        rows_dep.append(
            dict(
                protocol="subject-dependent",
                model=name,
                subject=s,
                accuracy=acc,
                macro_f1=f1,
            )
        )
    print(f"subject {s} done ({time.time()-t0:.0f}s)")
res_dep = pd.DataFrame(rows_dep)
print("\n=== SUBJECT-DEPENDENT ===")
print(res_dep.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(3))

# %% Protocol B: leave-one-subject-out
rows_loso = []
t0 = time.time()
for tr, te in LeaveOneGroupOut().split(X, y, subj):
    for name, model in make_models().items():
        p = fit_and_predict(model, X[tr], y[tr], X[te])
        acc, f1 = score(y[te], p)
        rows_loso.append(
            dict(
                protocol="LOSO",
                model=name,
                subject=subj[te][0],
                accuracy=acc,
                macro_f1=f1,
            )
        )
    print(f"held out subject {subj[te][0]} ({time.time()-t0:.0f}s)")
res_loso = pd.DataFrame(rows_loso)
print("\n=== LOSO ===")
print(res_loso.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(3))

print(f"\nTotal fallbacks: {fallback_count}")

# %% Save (skipped in smoke mode)
res_all = pd.concat([res_dep, res_loso], ignore_index=True)
if not SMOKE:
    os.makedirs(ROOT / "reports", exist_ok=True)
    safe_set = FEATS.replace("+", "_plus_")
    out = ROOT / "reports" / f"phase3_results_{TARGET}_{safe_set}.csv"
    res_all.to_csv(out, index=False)
    print("saved", out)
else:
    print("SMOKE mode: skipped saving CSV.")
