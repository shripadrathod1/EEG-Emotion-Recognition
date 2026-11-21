"""
train.py
--------
Training pipelines for subject-dependent and LOSO evaluation.
Feature selection + model fitting happen ONLY inside training folds (no leakage).

Pipelines: StandardScaler → VarianceThreshold → SelectKBest(f_classif, k=100) → Classifier
Models: Logistic Regression, SVM (RBF), Random Forest, XGBoost
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_validate, ParameterGrid
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import warnings
import random

# Fix seeds globally
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


def make_pipelines() -> dict:
    """
    Build one sklearn Pipeline per classifier.
    All hyper-parameter candidates are defined here; grid search runs inside cv folds.
    """
    base_steps = [
        ("scaler",    StandardScaler()),
        ("var_thresh", VarianceThreshold(threshold=0.0)),
        ("selector",  SelectKBest(f_classif, k=100)),
    ]

    pipelines = {
        "LogisticRegression": Pipeline(base_steps + [
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED,
                                       class_weight="balanced")),
        ]),
        "SVM": Pipeline(base_steps + [
            ("clf", SVC(kernel="rbf", probability=True, random_state=RANDOM_SEED,
                        class_weight="balanced")),
        ]),
        "RandomForest": Pipeline(base_steps + [
            ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED,
                                            class_weight="balanced")),
        ]),
        "XGBoost": Pipeline(base_steps + [
            ("clf", XGBClassifier(n_estimators=200, random_state=RANDOM_SEED,
                                   eval_metric="mlogloss", verbosity=0,
                                   use_label_encoder=False)),
        ]),
    }
    return pipelines


def majority_baseline(y: np.ndarray) -> float:
    """Fraction of samples that belong to the most frequent class."""
    _, counts = np.unique(y, return_counts=True)
    return counts.max() / len(y)


def subject_dependent_cv(
    features_df: pd.DataFrame,
    label_col: str = "valence_3class",
    n_splits: int = 5,
) -> pd.DataFrame:
    """
    Subject-dependent GroupKFold evaluation.
    Groups = trial_id so windows from the same trial are never split across folds.
    Averaged over all subjects.

    Returns a DataFrame with one row per (subject, model).
    """
    from sklearn.metrics import precision_score, recall_score, f1_score

    subjects = features_df["subject_id"].unique()
    records = []

    for subj in subjects:
        df_s = features_df[features_df["subject_id"] == subj].copy()
        X = df_s.drop(columns=["subject_id", "trial_id", "window_id",
                                "valence_3class", "arousal_binary", "valence_binary"],
                      errors="ignore").values
        y = df_s[label_col].values
        groups = df_s["trial_id"].values

        baseline = majority_baseline(y)

        gkf = GroupKFold(n_splits=n_splits)
        pipelines = make_pipelines()

        for model_name, pipe in pipelines.items():
            accs, precs, recs, f1s = [], [], [], []
            for train_idx, test_idx in gkf.split(X, y, groups):
                X_tr, X_te = X[train_idx], X[test_idx]
                y_tr, y_te = y[train_idx], y[test_idx]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pipe.fit(X_tr, y_tr)
                y_pred = pipe.predict(X_te)
                accs.append(accuracy_score(y_te, y_pred))
                precs.append(precision_score(y_te, y_pred, average="macro", zero_division=0))
                recs.append(recall_score(y_te, y_pred, average="macro", zero_division=0))
                f1s.append(f1_score(y_te, y_pred, average="macro", zero_division=0))

            records.append({
                "subject_id": subj,
                "model": model_name,
                "accuracy": np.mean(accs),
                "macro_precision": np.mean(precs),
                "macro_recall": np.mean(recs),
                "macro_f1": np.mean(f1s),
                "majority_baseline": baseline,
            })

    return pd.DataFrame(records)


def loso_evaluation(
    features_df: pd.DataFrame,
    label_col: str = "valence_3class",
) -> pd.DataFrame:
    """
    Leave-One-Subject-Out cross-validation.
    Train on all-but-one subjects, test on the held-out subject.
    Each fold's training data is standardised independently (fitted on train only).

    Returns a DataFrame with one row per (left-out subject, model).
    """
    from sklearn.metrics import precision_score, recall_score, f1_score

    subjects = sorted(features_df["subject_id"].unique())
    meta_cols = ["subject_id", "trial_id", "window_id",
                 "valence_3class", "arousal_binary", "valence_binary"]
    feature_cols = [c for c in features_df.columns if c not in meta_cols]

    records = []
    pipelines_template = make_pipelines()

    for left_out in subjects:
        train_df = features_df[features_df["subject_id"] != left_out]
        test_df  = features_df[features_df["subject_id"] == left_out]

        X_train = train_df[feature_cols].values
        y_train = train_df[label_col].values
        X_test  = test_df[feature_cols].values
        y_test  = test_df[label_col].values

        baseline = majority_baseline(y_test)

        for model_name, pipe in pipelines_template.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)

            records.append({
                "left_out_subject": left_out,
                "model": model_name,
                "accuracy": accuracy_score(y_test, y_pred),
                "macro_precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
                "macro_recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
                "macro_f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
                "majority_baseline": baseline,
            })

        # Re-create fresh pipelines for the next fold (avoid state bleed)
        pipelines_template = make_pipelines()

    return pd.DataFrame(records)
