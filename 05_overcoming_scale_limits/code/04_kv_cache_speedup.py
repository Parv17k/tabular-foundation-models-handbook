# %% [markdown]
# # 04 · What a KV cache buys you
#
# An online service calls `predict_proba` many times on the SAME context
# (training rows). With a KV cache, the context's attention keys and values
# are computed once at `fit` time and reused, so each later call only
# processes the new query rows.
#
# This script fits TabICL with and without `kv_cache=True` and times ten
# small prediction batches, the pattern of an online service. TabPFN's
# equivalent is `fit_mode="fit_with_cache"`.

# %%
import time

import numpy as np
from sklearn.datasets import make_classification

try:
    from tabicl import TabICLClassifier
except ImportError:
    raise SystemExit("pip install tabicl")

X, y = make_classification(n_samples=6000, n_features=20, n_informative=10, random_state=0)
X_ctx, y_ctx, X_stream = X[:5000], y[:5000], X[5000:]
batches = np.array_split(X_stream, 10)                 # ten "requests" of 100 rows

results = {}
for label, kwargs in [("no cache", {}), ("kv_cache=True", {"kv_cache": True})]:
    model = TabICLClassifier(n_estimators=2, **kwargs)
    t0 = time.perf_counter()
    model.fit(X_ctx, y_ctx)
    fit_s = time.perf_counter() - t0
    model.predict_proba(batches[0][:5])                # warm-up
    t0 = time.perf_counter()
    probas = [model.predict_proba(b) for b in batches]
    pred_s = time.perf_counter() - t0
    results[label] = (fit_s, pred_s, np.vstack(probas))
    print(f"{label:<14} fit {fit_s:6.2f}s | 10 request batches {pred_s:6.2f}s "
          f"({pred_s / 10 * 1000:6.0f} ms per batch)")

diff = np.abs(results["no cache"][2] - results["kv_cache=True"][2]).max()
print(f"\nmax |difference| between cached and uncached probabilities: {diff:.2e}")
print("Caching moves work from every predict call into fit, at the cost of memory.")
