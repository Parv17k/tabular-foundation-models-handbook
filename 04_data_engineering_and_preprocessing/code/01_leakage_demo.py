# %% [markdown]
# # 01 · Leakage demo: target encoding fitted outside cross-validation
#
# The target is **pure noise**: no feature can predict it, so an honest
# pipeline must score ROC AUC ≈ 0.5. We show how fitting a target encoder on
# all rows *before* cross-validation produces an impressive and completely fake
# score.

# %%
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder

rng = np.random.default_rng(0)
n = 2000
# a high-cardinality ID-like column: ~2 rows per level
X = pd.DataFrame({"customer_id": rng.integers(0, 1000, n).astype(str)})
y = rng.integers(0, 2, n)                          # pure noise target

cv = StratifiedKFold(5, shuffle=True, random_state=0)
gbdt = HistGradientBoostingClassifier(random_state=0)


def naive_target_encode(col: pd.Series, target: np.ndarray) -> pd.DataFrame:
    """Per-level mean of the target, computed on ALL rows (the leak)."""
    means = pd.Series(target).groupby(col.values).mean()
    return col.map(means).to_frame("te")


# %% [markdown]
# ## Leaky: encode with all labels, then cross-validate

# %%
X_leaky = naive_target_encode(X["customer_id"], y)
leaky = cross_val_score(gbdt, X_leaky, y, cv=cv, scoring="roc_auc").mean()

# %% [markdown]
# ## Honest: the encoder lives inside the pipeline and is re-fit per fold
# scikit-learn's `TargetEncoder` also uses internal cross-fitting in
# `fit_transform` to limit leakage within the training fold.

# %%
honest_pipe = make_pipeline(TargetEncoder(random_state=0), gbdt)
honest = cross_val_score(honest_pipe, X, y, cv=cv, scoring="roc_auc").mean()

print(f"Leaky  ROC AUC on a pure-noise target: {leaky:.3f}   <-- fake signal")
print(f"Honest ROC AUC on a pure-noise target: {honest:.3f}   <-- the truth (~0.5)")
