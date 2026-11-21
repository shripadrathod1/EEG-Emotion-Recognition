import pandas as pd
a = pd.read_csv("reports/phase3_results_valence_binary_all.csv")
b = pd.read_csv("reports/phase3_results_valence_binary_eeg.csv")
m = a.merge(b, on=["protocol", "model", "subject"], suffixes=("_old", "_new"))
print("regression: rows", len(m),
      "| max acc diff", (m.accuracy_old - m.accuracy_new).abs().max(),
      "| max f1 diff", (m.macro_f1_old - m.macro_f1_new).abs().max())