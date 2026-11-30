# %% [markdown]
# # 01 · Your first tabular foundation model
#
# Same data and split as Chapter 01. We compare a strong GBDT against a
# tabular foundation model (TFM) used **with default settings and no tuning**.
#
# By default this uses TabICL (`pip install tabicl`): BSD-3-Clause, and the
# weights download automatically. To use TabPFN instead, set `HANDBOOK_TFM=tabpfn`
# (one-time license acceptance; see the chapter README).
#
# Run: `python 02_tabpfn_and_in_context_learning/code/01_first_tfm.py`

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from common.utils import expected_calibration_error, get_tfm_classifier, timer

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# %% [markdown]
# ## GBDT baseline (from Chapter 01)

# %%
times = {}
gbdt = HistGradientBoostingClassifier(
    learning_rate=0.05, max_iter=1000, early_stopping=True,
    validation_fraction=0.15, n_iter_no_change=50, random_state=0,
)
with timer("GBDT fit+predict", times):
    gbdt.fit(X_train, y_train)
    p_gbdt = gbdt.predict_proba(X_test)[:, 1]

# %% [markdown]
# ## Tabular foundation model
# `fit` does **not** run gradient descent. It validates and preprocesses the
# data and stores it as the *context*. `predict_proba` runs the transformer
# forward pass, with test rows attending to the stored training rows.

# %%
name, tfm = get_tfm_classifier()
with timer(f"{name} fit+predict", times):
    tfm.fit(X_train, y_train)
    p_tfm = tfm.predict_proba(X_test)[:, 1]

# %% [markdown]
# ## Compare: discrimination (AUC), probabilistic quality (log loss), calibration (ECE)

# %%
print(f"\n{'model':<10}{'ROC AUC':>10}{'log loss':>10}{'ECE':>8}")
for label, p in [("GBDT", p_gbdt), (name, p_tfm)]:
    print(f"{label:<10}{roc_auc_score(y_test, p):>10.4f}{log_loss(y_test, p):>10.4f}"
          f"{expected_calibration_error(y_test, p):>8.4f}")

print("\nNote: one split of one small dataset proves nothing in general. "
      "Chapter 06 shows how to compare models properly.")
