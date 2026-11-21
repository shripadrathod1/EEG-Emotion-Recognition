# %% Setup
import os, warnings, joblib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
warnings.filterwarnings("ignore")

SUBJ, TRIAL = "subject_id", "trial_id"
META = ["subject_id", "trial_id", "window_id",
        "valence_3class", "valence_binary", "arousal_binary"]
TARGET = "valence_binary"
CLASSES = ["Negative/Low", "Positive/High"]
K, SEED = 100, 42
os.makedirs("reports/figures", exist_ok=True)
os.makedirs("models", exist_ok=True)

df = pd.read_parquet("data/features.parquet")
feat_cols = [c for c in df.columns if c not in META]
y = df[TARGET].values.astype(int)
subj = df[SUBJ].values
key = (df[SUBJ].astype(str) + "_" + df[TRIAL].astype(str)).values

# per-subject statistics (saved so the app can normalise a new sample the same way)
stats = {s: (g[feat_cols].mean(), g[feat_cols].std() + 1e-8) for s, g in df.groupby(SUBJ)}
X = df.groupby(SUBJ)[feat_cols].transform(lambda c: (c - c.mean()) / (c.std() + 1e-8)).values

def make_model():
    return make_pipeline(VarianceThreshold(1e-6), StandardScaler(),
                         SelectKBest(f_classif, k=K),
                         LogisticRegression(max_iter=2000, C=0.1))

def trial_vote(keys, ys, proba):
    t = (pd.DataFrame({"k": keys, "y": ys, "p": proba})
           .groupby("k").agg(y=("y", "first"), p=("p", "mean")))
    return t.index.values, t["y"].values, (t["p"].values > 0.5).astype(int)

def report(name, keys, ys, proba):
    pred_w = (proba > 0.5).astype(int)
    k_t, y_t, p_t = trial_vote(keys, ys, proba)
    base = max(np.mean(y_t), 1 - np.mean(y_t))
    n, hits = len(y_t), int((y_t == p_t).sum())
    pv = binomtest(hits, n, base, alternative="greater").pvalue
    print(f"{name:18s} window acc {accuracy_score(ys, pred_w):.3f} | "
          f"TRIAL acc {hits/n:.3f} (n={n}) | majority baseline {base:.3f} | p={pv:.3f}")
    return y_t, p_t, ys, pred_w

# %% Subject-dependent out-of-fold probabilities
proba_dep = np.zeros(len(y))
for s in np.unique(subj):
    m = np.where(subj == s)[0]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, te in cv.split(X[m], y[m], key[m]):
        mdl = make_model().fit(X[m][tr], y[m][tr])
        proba_dep[m[te]] = mdl.predict_proba(X[m][te])[:, 1]
print("\n=== Logistic Regression, valence binary ===")
report("subject-dependent", key, y, proba_dep)

# %% LOSO out-of-fold probabilities
proba_loso = np.zeros(len(y))
for tr, te in LeaveOneGroupOut().split(X, y, subj):
    mdl = make_model().fit(X[tr], y[tr])
    proba_loso[te] = mdl.predict_proba(X[te])[:, 1]
yt, pt, yw, pw = report("LOSO", key, y, proba_loso)

# %% Confusion matrices (LOSO, pooled over all held-out subjects)
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, (yy, pp, title) in zip(ax, [(yw, pw, "Window level"), (yt, pt, "Trial level (voting)")]):
    ConfusionMatrixDisplay(confusion_matrix(yy, pp, normalize="true"),
                           display_labels=CLASSES).plot(ax=a, colorbar=False, values_format=".2f")
    a.set_title(f"LOSO - {title}")
plt.tight_layout()
plt.savefig("reports/figures/confusion_matrix_valence_binary.png", dpi=150)
plt.close()

# %% Final model on ALL subjects + feature importance
final = make_model().fit(X, y)
vt, skb, lr = (final.named_steps[n] for n in ["variancethreshold", "selectkbest", "logisticregression"])
names = np.array(feat_cols)[vt.get_support()][skb.get_support()]
imp = pd.Series(lr.coef_[0], index=names).sort_values(key=np.abs, ascending=False)
print("\nTop 15 features (LR coefficient, standardized):\n", imp.head(15).round(3))
top = imp.head(15)[::-1]
plt.figure(figsize=(7, 5))
plt.barh(top.index, top.values, color=["tab:green" if v > 0 else "tab:red" for v in top.values])
plt.xlabel("Coefficient (positive -> Positive/High valence)")
plt.title("Top 15 features - Logistic Regression")
plt.tight_layout()
plt.savefig("reports/figures/feature_importance_valence_binary.png", dpi=150)
plt.close()

# %% Save model bundle for the Streamlit app
joblib.dump({"pipeline": final, "feat_cols": feat_cols, "subject_stats": stats,
             "classes": CLASSES, "target": TARGET},
            "models/final_valence_binary_lr.joblib")
print("\nsaved models/final_valence_binary_lr.joblib and figures in reports/figures/")

# %% Save out-of-fold LOSO predictions (used by the app and the test)
pd.DataFrame({"key": key, "subject": subj, "y": y, "proba": proba_loso}).to_csv(
    "reports/loso_predictions_valence_binary.csv", index=False)
print("saved reports/loso_predictions_valence_binary.csv")