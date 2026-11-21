import pandas as pd
from scipy.stats import wilcoxon

p = pd.read_csv("reports/loso_predictions_valence_binary.csv")
t = p.groupby(["subject", "key"]).agg(y=("y", "first"), p=("proba", "mean")).reset_index()
t["hit"] = ((t["p"] > 0.5).astype(int) == t["y"])
acc = t.groupby("subject")["hit"].mean()
base = t.groupby("subject")["y"].apply(lambda v: max(v.mean(), 1 - v.mean()))
d = acc - base
print(pd.DataFrame({"trial_acc": acc, "baseline": base, "diff": d}).round(3))
print(f"\nmean diff {d.mean():+.3f} | better in {(d > 0).sum()}/{len(d)} subjects | "
      f"Wilcoxon p={wilcoxon(d).pvalue:.3f}")