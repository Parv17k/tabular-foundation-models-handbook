# %% [markdown]
# # 04 · Regression with uncertainty: quantiles, pinball loss, coverage, CQR
#
# 1. A TFM regressor returns predictive quantiles directly
#    (TabICL: output_type="quantiles"; TabPFN: output_type="quantiles").
# 2. We score them with pinball loss and check the coverage and width of the
#    nominal 80% interval [q0.1, q0.9].
# 3. We apply conformalized quantile regression (CQR; see Angelopoulos &
#    Bates, arXiv:2107.07511) to guarantee coverage on exchangeable data.
#
# Dataset: scikit-learn's California housing (downloaded once, then cached).

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_pinball_loss
from sklearn.model_selection import train_test_split

try:
    from tabicl import TabICLRegressor
except ImportError:
    raise SystemExit("pip install tabicl")

X, y = fetch_california_housing(return_X_y=True)
X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, train_size=2000, random_state=0)
X_cal, X_te, y_cal, y_te = train_test_split(X_rest, y_rest, train_size=1000, test_size=2000, random_state=0)
LO, HI = 0.1, 0.9                                     # nominal 80% interval


def report(name, lo, hi, med):
    cover = np.mean((y_te >= lo) & (y_te <= hi))
    width = np.mean(hi - lo)
    pin = np.mean([mean_pinball_loss(y_te, q, alpha=a) for q, a in [(lo, LO), (med, 0.5), (hi, HI)]])
    print(f"{name:<34} coverage={cover:.3f} (target 0.80)  mean width={width:.3f}  pinball={pin:.4f}")


# %% TFM: native quantiles
tfm = TabICLRegressor(n_estimators=4).fit(X_tr, y_tr)
q_te = tfm.predict(X_te, output_type="quantiles", alphas=[LO, 0.5, HI])
report("TabICL native quantiles", q_te[:, 0], q_te[:, 2], q_te[:, 1])

# %% GBDT baseline: one quantile model per level
gb = {a: HistGradientBoostingRegressor(loss="quantile", quantile=a, random_state=0).fit(X_tr, y_tr)
      for a in (LO, 0.5, HI)}
report("HistGBDT quantile regression", gb[LO].predict(X_te), gb[HI].predict(X_te), gb[0.5].predict(X_te))

# %% CQR: widen (or shrink) the TFM interval using a calibration set
q_cal = tfm.predict(X_cal, output_type="quantiles", alphas=[LO, HI])
scores = np.maximum(q_cal[:, 0] - y_cal, y_cal - q_cal[:, 1])   # how far outside the interval
n, alpha = len(scores), LO + (1 - HI)
q_hat = np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
report("TabICL + conformal (CQR)", q_te[:, 0] - q_hat, q_te[:, 2] + q_hat, q_te[:, 1])
print(f"\nCQR adjustment q_hat = {q_hat:+.3f} (positive widens, negative narrows the interval)")
