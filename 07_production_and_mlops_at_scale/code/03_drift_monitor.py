# %% [markdown]
# # 03 · A simple, honest drift monitor
#
# Two complementary checks, in the spirit of "Failing Loudly" (Rabanser,
# Günnemann & Lipton, NeurIPS 2019, arXiv:1810.11953). That study found that
# simple univariate two-sample tests, especially on a model's *predictions*
# (black-box shift detection), are strong baselines.
#
#   1. Per-feature two-sample Kolmogorov-Smirnov tests with a Bonferroni
#      correction (input drift).
#   2. KS test on the model's predicted probabilities (prediction drift).
#   3. PSI (population stability index): a common industry summary of how
#      much a distribution moved. Bands such as 0.1 / 0.25 are rules of thumb,
#      not statistical tests.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.stats import ks_2samp
from sklearn.datasets import make_classification

from common.utils import get_tfm_classifier


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population stability index using reference-quantile bins."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-6, None), np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(X_ref, X_cur, p_ref, p_cur, alpha=0.01, names=None):
    d = X_ref.shape[1]
    names = names or [f"f{j}" for j in range(d)]
    flagged = []
    for j in range(d):
        stat, pval = ks_2samp(X_ref[:, j], X_cur[:, j])
        if pval < alpha / d:                                   # Bonferroni
            flagged.append((names[j], round(float(stat), 3), round(psi(X_ref[:, j], X_cur[:, j]), 3)))
    pred_stat, pred_p = ks_2samp(p_ref, p_cur)
    return flagged, (pred_stat, pred_p, psi(p_ref, p_cur))


# %%
X, y = make_classification(n_samples=6000, n_features=10, n_informative=5, random_state=0)
X_ctx, y_ctx = X[:2000], y[:2000]
X_ref = X[2000:4000]                     # reference traffic (e.g. last month)
X_new = X[4000:].copy()                  # new traffic ...
X_new[:, 3] += 0.8                       # ... with a shifted feature
X_new[:, 7] *= 1.5                       # ... and a scaled one

name, model = get_tfm_classifier(n_estimators=2)
model.fit(X_ctx, y_ctx)
p_ref = model.predict_proba(X_ref)[:, 1]

for label, X_cur in [("no drift (held-out reference-like data)", X[4000:]),
                     ("drifted traffic", X_new)]:
    p_cur = model.predict_proba(X_cur)[:, 1]
    flagged, (ks, pv, ps) = drift_report(X_ref, X_cur, p_ref, p_cur)
    print(f"\n== {label}")
    print(f"  input features flagged (name, KS, PSI): {flagged or 'none'}")
    print(f"  prediction drift: KS={ks:.3f} p={pv:.2g} PSI={ps:.3f}")
print("\nInput drift does not always move predictions: if the shifted features carry")
print("little weight in the model, prediction drift stays flat (compare both signals).")
print("Drift ≠ degradation: confirm with delayed labels before refreshing the context.")
