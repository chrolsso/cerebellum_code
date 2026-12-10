import pandas as pd

ev = pd.read_csv("<run-01 events.tsv>", sep="\t")
p = ev[ev["trial_type"] == "prediction"].copy()
p["correct"] = pd.to_numeric(p["correct"], errors="coerce")
p = p.dropna(subset=["correct"]).reset_index(drop=True)
p["quarter"] = pd.qcut(p.index, 4, labels=False)
print(len(p), "predictions, overall accuracy", round(p["correct"].mean(), 2))
print(p.groupby("quarter")["correct"].agg(["mean", "count"]))
print(ev["trial_type"].value_counts())