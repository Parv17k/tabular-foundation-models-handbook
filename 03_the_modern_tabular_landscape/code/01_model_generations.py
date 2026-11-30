# %% [markdown]
# # 01 · Three generations of one model family, side by side
#
# TabICL publishes every checkpoint openly (BSD-3-Clause), which lets you see
# the progress between generations on your own machine:
#
#   v1   (Feb 2025, ICML 2025)    tabicl-classifier-v1-20250208.ckpt
#   v1.1 (May 2025, no paper)     tabicl-classifier-v1.1-20250506.ckpt
#   v2   (Feb 2026, ICML 2026)    tabicl-classifier-v2-20260212.ckpt
#
# Checkpoint names are taken from the TabICL README (Nov 2026). Each is
# compared with an early-stopped HistGradientBoosting baseline using repeated
# stratified cross-validation and log loss (lower is better).
#
# This is a small illustration on three datasets, not a benchmark. Use the
# TabArena leaderboard for population-level conclusions.

# %%
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer, make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

try:
    from tabicl import TabICLClassifier
except ImportError:
    raise SystemExit("pip install tabicl")

CHECKPOINTS = {
    "TabICL v1": "tabicl-classifier-v1-20250208.ckpt",
    "TabICL v1.1": "tabicl-classifier-v1.1-20250506.ckpt",
    "TabICL v2": "tabicl-classifier-v2-20260212.ckpt",
}


def load_datasets():
    out = {"breast_cancer": load_breast_cancer(return_X_y=True)}
    out["synthetic_hard"] = make_classification(
        n_samples=1500, n_features=30, n_informative=10, n_redundant=5,
        n_clusters_per_class=4, flip_y=0.05, random_state=0)
    try:  # a real-world table from OpenML (cached after the first download)
        d = fetch_openml("credit-g", version=1, as_frame=True)
        X = d.data.copy()
        for c in X.select_dtypes(["category", "object"]).columns:
            X[c] = X[c].cat.codes if hasattr(X[c], "cat") else X[c].astype("category").cat.codes
        out["credit-g"] = (X.to_numpy(float), (d.target == "bad").astype(int).to_numpy())
    except Exception as e:  # offline: skip gracefully
        print(f"(skipping credit-g: {e.__class__.__name__})")
    return out


models = {name: TabICLClassifier(checkpoint_version=ckpt, n_estimators=4)
          for name, ckpt in CHECKPOINTS.items()}
models["HistGBDT"] = HistGradientBoostingClassifier(
    learning_rate=0.05, max_iter=500, early_stopping=True, random_state=0)

rows = []
for dname, (X, y) in load_datasets().items():
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=0)
    for mname, model in models.items():
        t0 = time.perf_counter()
        s = -cross_val_score(model, X, y, cv=cv, scoring="neg_log_loss")
        rows.append({"dataset": dname, "model": mname, "logloss": s.mean(),
                     "std": s.std(), "seconds": time.perf_counter() - t0})
        print(f"{dname:<15} {mname:<12} log loss {s.mean():.4f} ± {s.std():.4f}"
              f"  ({rows[-1]['seconds']:.0f}s)")

df = pd.DataFrame(rows)
print("\nLog loss by dataset (lower is better):")
print(df.pivot(index="dataset", columns="model", values="logloss").round(4).to_string())
df["rank"] = df.groupby("dataset")["logloss"].rank()
print("\nAverage rank:")
print(df.groupby("model")["rank"].mean().sort_values().to_string())
