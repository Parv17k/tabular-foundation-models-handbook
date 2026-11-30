# %% [markdown]
# # 01 · An honest GBDT baseline
#
# Before trying any foundation model, build a baseline that is **hard to beat**:
# cross-validated, early-stopped, and reported with its spread.
#
# Run: `python 01_tabular_foundations/code/01_gbdt_baseline.py`

# %%
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# %% [markdown]
# ## 1. Data and a held-out test set
# The test set is touched **once**, at the very end. All model selection uses CV
# on the training portion.

# %%
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
print(f"train={X_train.shape}, test={X_test.shape}, positive rate={y.mean():.2f}")

# %% [markdown]
# ## 2. Candidate models
# * Logistic regression: the linear sanity check. Scaling lives *inside* the
#   pipeline so it is re-fit on each CV fold (no leakage).
# * Random forest: robust, almost tuning-free.
# * HistGradientBoosting: scikit-learn's LightGBM-style GBDT with early stopping.
# * LightGBM: optional, used only if installed.

# %%
models = {
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "RandomForest": RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=0),
    "HistGBDT": HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=50,
        random_state=0,
    ),
}
try:
    from lightgbm import LGBMClassifier

    models["LightGBM"] = LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=31,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=0, verbose=-1,
    )
except ImportError:
    print("LightGBM not installed - skipping (pip install lightgbm)")

# %% [markdown]
# ## 3. Cross-validate on the training set only

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
print(f"\n{'model':<14}{'ROC AUC':>18}{'log loss':>18}{'fit s/fold':>12}")
for name, model in models.items():
    res = cross_validate(
        model, X_train, y_train, cv=cv,
        scoring={"auc": "roc_auc", "nll": "neg_log_loss"},
    )
    auc, nll = res["test_auc"], -res["test_nll"]
    print(f"{name:<14}{auc.mean():>10.4f} ± {auc.std():.4f}"
          f"{nll.mean():>10.4f} ± {nll.std():.4f}{res['fit_time'].mean():>10.2f}")

# %% [markdown]
# ## 4. One final test-set evaluation of the chosen model
# Pick the model by CV, *then* look at the test set exactly once.

# %%
from sklearn.metrics import log_loss, roc_auc_score

final = models["HistGBDT"]
t0 = time.perf_counter()
final.fit(X_train, y_train)
proba = final.predict_proba(X_test)[:, 1]
print(f"\nHistGBDT test ROC AUC={roc_auc_score(y_test, proba):.4f} "
      f"log loss={log_loss(y_test, proba):.4f} ({time.perf_counter()-t0:.2f}s)")
print("Keep these numbers: Chapter 02 compares a foundation model against them.")
