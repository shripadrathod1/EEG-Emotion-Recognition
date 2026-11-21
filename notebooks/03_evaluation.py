# %% Setup
import sys, time, warnings, os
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

# ---- CONFIG (matched to your features.parquet) ----
SUBJ, TRIAL = "subject_id", "trial_id"
META = ["subject_id", "trial_id", "window_id",
        "valence_3class", "valence_binary", "arousal_binary"]

# Usage: python notebooks\03_evaluation.py <target> <featureset>
#   target:     valence_3class | valence_binary | arousal_binary
#   featureset: all | freq
TARGET = sys.argv[1] if len(sys.argv) > 1 else "valence_3class"
FEATS = sys.argv[2] if len(sys.argv) > 2 else "all"
K_FEATURES = 100
SEED = 42

df = pd.read_parquet("data/features.parquet")
feat_cols = [c for c in df.columns if c not in META]
if FEATS == "freq":
    feat_cols = [c for c in feat_cols
                 if ("logpower" in c or "ratio" in c or "asymmetry" in c)]
assert not any(c in feat_cols for c in META), "meta column leaked into features"
print("target:", TARGET, "| feature set:", FEATS, "->", len(feat_cols), "features")

y = df[TARGET].values.astype(int)
print("classes:", np.unique(y), "| balance:", np.round(np.bincount(y) / len(y), 3))
print("windows:", len(df), "| subjects:", df[SUBJ].nunique())

# Per-subject feature standardization (removes subject-specific offsets)
X = df.groupby(SUBJ)[feat_cols].transform(
    lambda c: (c - c.mean()) / (c.std() + 1e-8)).values
subj = df[SUBJ].values
trial_grp = (df[SUBJ].astype(str) + "_" + df[TRIAL].astype(str)).values

# %% Models
def make_models():
    sel = lambda: [VarianceThreshold(1e-6), StandardScaler(),
                   SelectKBest(f_classif, k=min(K_FEATURES, len(feat_cols)))]
    return {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": make_pipeline(*sel(), LogisticRegression(max_iter=2000, C=0.1)),
        "SVM (RBF)": make_pipeline(*sel(), SVC(C=1.0, kernel="rbf")),
        "Random Forest": make_pipeline(*sel(), RandomForestClassifier(100, n_jobs=-1, random_state=SEED)),
        "XGBoost": make_pipeline(*sel(), XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1,
            n_jobs=-1, random_state=SEED, eval_metric="mlogloss")),
    }

def score(y_true, y_pred):
    return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="macro")

# %% Protocol A: subject-dependent (group split by TRIAL, no window leakage)
rows = []
t0 = time.time()
for s in np.unique(subj):
    m = subj == s
    Xs, ys, gs = X[m], y[m], trial_grp[m]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    preds = {n: np.empty_like(ys) for n in make_models()}
    for tr, te in cv.split(Xs, ys, gs):
        for name, model in make_models().items():
            preds[name][te] = model.fit(Xs[tr], ys[tr]).predict(Xs[te])
    for name, p in preds.items():
        acc, f1 = score(ys, p)
        rows.append(dict(protocol="subject-dependent", model=name,
                         subject=s, accuracy=acc, macro_f1=f1))
    print(f"subject {s} done ({time.time()-t0:.0f}s)")
res_dep = pd.DataFrame(rows)
print("\n=== SUBJECT-DEPENDENT ===")
print(res_dep.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(3))

# %% Protocol B: leave-one-subject-out
rows = []
t0 = time.time()
for tr, te in LeaveOneGroupOut().split(X, y, subj):
    for name, model in make_models().items():
        p = model.fit(X[tr], y[tr]).predict(X[te])
        acc, f1 = score(y[te], p)
        rows.append(dict(protocol="LOSO", model=name,
                         subject=subj[te][0], accuracy=acc, macro_f1=f1))
    print(f"held out subject {subj[te][0]} ({time.time()-t0:.0f}s)")
res_loso = pd.DataFrame(rows)
print("\n=== LOSO ===")
print(res_loso.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(3))

# %% Save
os.makedirs("reports", exist_ok=True)
out = f"reports/phase3_results_{TARGET}_{FEATS}.csv"
pd.concat([res_dep, res_loso]).to_csv(out, index=False)
print("saved", out)