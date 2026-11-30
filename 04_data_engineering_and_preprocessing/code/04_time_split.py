# %% [markdown]
# # 04 · Random split vs time-based split on drifting data
#
# Customer behaviour drifts over 24 months: the relationship between one
# feature and the target slowly changes. A random split mixes future rows into
# the context, so it measures interpolation. A forward-chaining time split
# (scikit-learn `TimeSeriesSplit`) uses only the past as context, which is what
# production does.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score

from common.utils import get_tfm_classifier

rng = np.random.default_rng(0)
n, months = 3000, 24
month = np.sort(rng.integers(0, months, n))          # rows are ordered in time
X = rng.normal(size=(n, 6))
drift = month / (months - 1)                          # 0 -> 1 over two years
# the effect of feature 0 fades and the effect of feature 1 grows over time
logit = (1.5 * (1 - drift)) * X[:, 0] + (1.5 * drift) * X[:, 1] + 0.5 * X[:, 2]
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
X = np.column_stack([X, month])                      # the model may use the month

name, tfm = get_tfm_classifier(n_estimators=2)
models = {name: tfm, "HistGBDT": HistGradientBoostingClassifier(random_state=0)}
splits = {
    "random 5-fold (wrong)": KFold(5, shuffle=True, random_state=0),
    "time-based, past -> future": TimeSeriesSplit(n_splits=5),
}

print(f"{'model':<10}" + "".join(f"{s:>30}" for s in splits))
for mname, model in models.items():
    scores = [cross_val_score(model, X, y, cv=cv, scoring="roc_auc").mean() for cv in splits.values()]
    print(f"{mname:<10}" + "".join(f"{s:>30.3f}" for s in scores))
print("\nThe time-based score is the honest estimate of next month's performance.")
