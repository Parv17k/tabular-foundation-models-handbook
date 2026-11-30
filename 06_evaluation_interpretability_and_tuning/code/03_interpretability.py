# %% [markdown]
# # 03 · Model-agnostic interpretability for a TFM vs a GBDT
#
# Permutation importance (Breiman 2001; sklearn.inspection) works for any
# fitted model, TFMs included. Each repeat × feature is one predict call on
# the evaluation set, so keep the evaluation set modest for TFMs on CPU.
#
# For per-prediction SHAP on TFMs, see tabpfn-extensions (interpretability)
# or `pip install "tabicl[shap]"`.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from common.utils import get_tfm_classifier

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

name, tfm = get_tfm_classifier(n_estimators=4)
models = {"HistGBDT": HistGradientBoostingClassifier(random_state=0), name: tfm}

imps = {}
for label, m in models.items():
    m.fit(X_tr.to_numpy(), y_tr.to_numpy())
    r = permutation_importance(m, X_te.to_numpy(), y_te.to_numpy(), scoring="roc_auc",
                               n_repeats=5, random_state=0)
    imps[label] = pd.Series(r.importances_mean, index=X.columns)

table = pd.DataFrame(imps)
table["mean"] = table.mean(axis=1)
print("Top-10 features by permutation importance (drop in ROC AUC):")
print(table.sort_values("mean", ascending=False).head(10).round(4).to_string())
rho = table[list(models)].rank().corr(method="pearson").iloc[0, 1]
print(f"\nSpearman rank correlation of importances between models: {rho:.2f}")
print("Breast-cancer features are highly correlated, so permutation importance is")
print("spread across correlated groups; differences between models are expected.")
