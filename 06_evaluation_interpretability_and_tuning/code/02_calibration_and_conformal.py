# %% [markdown]
# # 02 · Calibration check + split conformal prediction sets
#
# 1. Compare ECE / Brier / log loss of a GBDT and a TFM.
# 2. Wrap the TFM in split conformal prediction (Angelopoulos & Bates,
#    arXiv:2107.07511) and check that empirical coverage ≈ the target 1 - α.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split

from common.utils import expected_calibration_error, get_tfm_classifier

X, y = make_classification(n_samples=6000, n_features=15, n_informative=6, n_classes=3,
                           n_clusters_per_class=2, flip_y=0.08, random_state=0)
# train | calibration | test
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, train_size=2000, stratify=y, random_state=0)
X_cal, X_te, y_cal, y_te = train_test_split(X_tmp, y_tmp, test_size=2000, stratify=y_tmp, random_state=0)

# %% [markdown]
# ## 1. Calibration

# %%
name, tfm = get_tfm_classifier()
models = {"HistGBDT": HistGradientBoostingClassifier(random_state=0), name: tfm}
probas = {}
print(f"{'model':<10}{'log loss':>10}{'Brier(1-vs-rest)':>18}{'ECE':>8}")
for label, m in models.items():
    m.fit(X_tr, y_tr)
    p = m.predict_proba(X_te)
    probas[label] = (m, p)
    brier = np.mean([brier_score_loss(y_te == k, p[:, k]) for k in range(p.shape[1])])
    print(f"{label:<10}{log_loss(y_te, p):>10.4f}{brier:>18.4f}{expected_calibration_error(y_te, p):>8.4f}")

# %% [markdown]
# ## 2. Split conformal prediction (classification, "LAC" score)
# score = 1 - p̂(true class). q̂ = ⌈(n+1)(1-α)⌉/n quantile of calibration scores.
# Prediction set = all classes with 1 - p̂(c) ≤ q̂.

# %%
alpha = 0.10
model, _ = probas[name]
p_cal = model.predict_proba(X_cal)
scores = 1.0 - p_cal[np.arange(len(y_cal)), y_cal]
n = len(scores)
q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
q_hat = np.quantile(scores, q_level, method="higher")

p_te = model.predict_proba(X_te)
pred_sets = (1.0 - p_te) <= q_hat                     # boolean (n_test, n_classes)
coverage = pred_sets[np.arange(len(y_te)), y_te].mean()
avg_size = pred_sets.sum(axis=1).mean()
print(f"\nConformal ({name}), target coverage {1 - alpha:.0%}:")
print(f"  empirical coverage = {coverage:.3f}   average set size = {avg_size:.2f} classes")
print("  Coverage holds marginally if calibration and test data are exchangeable.")
