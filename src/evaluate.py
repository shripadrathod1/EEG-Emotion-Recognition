"""
evaluate.py
-----------
Reporting helpers: confusion matrices, classification reports,
feature importance, and saving artefacts to reports/figures/.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless backend for saving
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.inspection import permutation_importance

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")


def _ensure_figures_dir():
    os.makedirs(FIGURES_DIR, exist_ok=True)


def plot_confusion_matrix(y_true, y_pred, class_names, title, save_name):
    """Plot and save a normalised confusion matrix."""
    _ensure_figures_dir()
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, save_name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def print_classification_report(y_true, y_pred, class_names, title=""):
    """Print a classification report with a header."""
    print(f"\n{'='*60}")
    print(f"Classification Report: {title}")
    print('='*60)
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))


def plot_feature_importance(feature_names, importances, top_n=30, title="", save_name="feat_imp.png"):
    """Bar chart of top-N feature importances."""
    _ensure_figures_dir()
    idx = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh([feature_names[i] for i in idx[::-1]],
            importances[idx[::-1]])
    ax.set_xlabel("Importance")
    ax.set_title(title)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, save_name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_comparison_table(df: pd.DataFrame, filename: str = "model_comparison.csv"):
    """Save the model comparison DataFrame to reports/figures/."""
    _ensure_figures_dir()
    path = os.path.join(FIGURES_DIR, filename)
    df.to_csv(path, index=False)
    print(f"Saved comparison table → {path}")
    return path


def summarise_results(results_df: pd.DataFrame, protocol: str = "subject_dependent"):
    """Print mean ± std of metrics across subjects/folds for each model."""
    group_col = "subject_id" if "subject_id" in results_df.columns else "left_out_subject"
    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "majority_baseline"]
    print(f"\n{'='*60}")
    print(f"Summary — {protocol}")
    print('='*60)
    summary = (results_df.groupby("model")[metrics]
               .agg(["mean", "std"])
               .round(4))
    print(summary.to_string())
    return summary
