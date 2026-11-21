import glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

for f in sorted(glob.glob("reports/phase3_results_*.csv")):
    d = pd.read_csv(f)
    print("\n###", f)
    for proto in d["protocol"].unique():
        p = d[d["protocol"] == proto].pivot(index="subject", columns="model", values="accuracy")
        for m in p.columns:
            if m == "Majority baseline":
                continue
            diff = p[m] - p["Majority baseline"]
            try:
                pv = wilcoxon(diff).pvalue
            except ValueError:
                pv = float("nan")
            print(f"{proto:18s} {m:20s} mean diff {diff.mean():+.3f} | "
                  f"better in {int((diff > 0).sum())}/{len(diff)} subjects | p={pv:.3f}")