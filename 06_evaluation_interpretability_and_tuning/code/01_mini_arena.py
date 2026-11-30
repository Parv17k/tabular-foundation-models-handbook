# %% [markdown]
# # 01 · Mini-arena: compare models the way benchmarks do
#
# Several datasets × several models × repeated stratified CV. We report
# per-dataset mean ± std and the **average rank** across datasets (lower is
# better). That is a simplified version of the multi-dataset comparisons
# recommended by Demšar (JMLR 2006) and used by TabArena (which uses Elo).
#
# All datasets ship with scikit-learn, so this runs offline. Expect ~5-15
# minutes on a laptop CPU, mostly spent in the TFM. Use --fast for a quicker run.

# %%
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, load_wine, make_classification
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.utils import get_tfm_classifier

parser = argparse.ArgumentParser()
parser.add_argument("--fast", action="store_true", help="1 repeat instead of 3")
args, _ = parser.parse_known_args()
N_REPEATS = 1 if args.fast else 3

datasets = {
    "breast_cancer": load_breast_cancer(return_X_y=True),
    "wine": load_wine(return_X_y=True),
    "digits(1k)": tuple(a[:1000] for a in load_digits(return_X_y=True)),
    "synthetic": make_classification(n_samples=1500, n_features=25, n_informative=8,
                                     n_clusters_per_class=3, flip_y=0.03, random_state=0),
}

# Note: LightGBM is deliberately NOT included here. On macOS we observed a
# deadlock when LightGBM and a PyTorch model run in the same process (each
# ships its own OpenMP runtime). HistGradientBoosting covers the GBDT family.
# To compare LightGBM/XGBoost with a TFM, run them in separate processes.
tfm_name, tfm = get_tfm_classifier(n_estimators=4)
models = {
    tfm_name: tfm,
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0),
    "HistGBDT": HistGradientBoostingClassifier(random_state=0),
}

# %%
rows = []
for dname, (X, y) in datasets.items():
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=0)
    for mname, model in models.items():
        # neg_log_loss is a proper scoring rule and works for binary and multiclass
        s = -cross_val_score(model, X, y, cv=cv, scoring="neg_log_loss")
        rows.append({"dataset": dname, "model": mname, "logloss_mean": s.mean(), "logloss_std": s.std()})
        print(f"{dname:<14} {mname:<13} log loss = {s.mean():.4f} ± {s.std():.4f}")

df = pd.DataFrame(rows)
df["rank"] = df.groupby("dataset")["logloss_mean"].rank()
print("\nAverage rank across datasets (lower is better):")
print(df.groupby("model")["rank"].mean().sort_values().round(2).to_string())
# Friedman test (Demšar, JMLR 2006): are the models' ranks different at all?
from scipy.stats import friedmanchisquare

table = df.pivot(index="dataset", columns="model", values="logloss_mean")
stat, p = friedmanchisquare(*[table[c] for c in table.columns])
print(f"\nFriedman test over {len(table)} datasets: chi2={stat:.2f}, p={p:.3f}")
print("p < 0.05 suggests the models differ; a post-hoc test (e.g. Nemenyi) then says which pairs.")
print("\nCaution: even a significant result on 4 hand-picked, small datasets says nothing")
print("about other data regimes. Real comparisons use dozens of representative datasets")
print("and confidence intervals (see TabArena).")
