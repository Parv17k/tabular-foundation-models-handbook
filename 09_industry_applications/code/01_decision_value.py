# %% [markdown]
# # 01 · From AUC to money: evaluating a retention campaign
#
# A churn model is only valuable through the customers it selects for an
# offer. We simulate a telecom-style churn problem and compute the expected
# campaign profit of each model, following the decision-focused evaluation
# idea of Polas (2026, arXiv:2611.12942). All business numbers are
# illustrative assumptions, set at the top.
#
# Profit per targeted customer (expected value):
#   p * ACCEPT * (VALUE - COST_OFFER)  -  (1 - p * ACCEPT) * COST_OFFER
# where p is the TRUE churn probability. A customer is targeted when the
# model's predicted probability exceeds a threshold. The threshold is either
#   (a) the break-even threshold implied by the business numbers, which is
#       only correct if probabilities are calibrated, or
#   (b) tuned on validation data, which also absorbs miscalibration.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common.utils import expected_calibration_error, get_tfm_classifier

VALUE, COST_OFFER, ACCEPT = 200.0, 20.0, 0.30     # € saved per retained churner, € per offer, P(accept)

rng = np.random.default_rng(0)
n = 9000
X = rng.normal(size=(n, 10))
logit = -2.0 + 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.9 * X[:, 2] * X[:, 3] + 0.6 * np.sin(2 * X[:, 4])
p_true = 1 / (1 + np.exp(-logit))
y = (rng.random(n) < p_true).astype(int)
idx = np.arange(n)
tr, rest = train_test_split(idx, train_size=2000, stratify=y, random_state=0)
va, te = train_test_split(rest, train_size=2000, stratify=y[rest], random_state=0)


def profit(p_hat, p_real, thr):
    target = p_hat >= thr
    gain = p_real * ACCEPT * VALUE - COST_OFFER          # expected € per targeted customer
    return float(np.sum(gain[target]))


break_even = COST_OFFER / (ACCEPT * VALUE)            # target if P(churn) exceeds this
grid = np.linspace(0.01, 0.9, 90)
oracle = profit(p_true[te], p_true[te], break_even)

name, tfm = get_tfm_classifier(n_estimators=4)
gbdt = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=300, random_state=0)
models = {name: tfm, "HistGBDT": gbdt,
          "HistGBDT + isotonic": CalibratedClassifierCV(
              HistGradientBoostingClassifier(learning_rate=0.1, max_iter=300, random_state=0),
              method="isotonic", cv=5)}

print(f"Break-even threshold = {break_even:.3f}; oracle profit on test = €{oracle:,.0f}\n")
print(f"{'model':<22}{'AUC':>7}{'ECE':>7}{'profit @ break-even':>22}{'profit @ tuned thr':>20}")
for label, m in models.items():
    m.fit(X[tr], y[tr])
    p_va, p_te = m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
    thr = grid[np.argmax([profit(p_va, y[va], t) for t in grid])]   # tune on realised labels
    print(f"{label:<22}{roc_auc_score(y[te], p_te):>7.3f}{expected_calibration_error(y[te], p_te):>7.3f}"
          f"{profit(p_te, p_true[te], break_even):>21,.0f}€{profit(p_te, p_true[te], thr):>19,.0f}€")

print("\nRead across a row: AUC alone does not determine profit. Calibration decides whether")
print("the business-derived threshold works without tuning.")
