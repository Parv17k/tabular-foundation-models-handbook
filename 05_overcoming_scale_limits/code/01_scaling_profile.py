# %% [markdown]
# # 01 · How does inference time grow with context size?
#
# We time predict_proba for a fixed set of 500 query rows while growing the
# context (training rows). Look at the ratio column. At small context sizes,
# fixed overheads and linear terms dominate (ratio ≈ 1-2×); the quadratic
# attention term shows up as contexts grow (ratio drifts toward 4×). The
# crossover depends on model, hardware and attention kernels.

# %%
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.datasets import make_classification

from common.utils import get_tfm_classifier

X, y = make_classification(n_samples=9000, n_features=20, n_informative=10, random_state=0)
X_query = X[-500:]
sizes = [500, 1000, 2000, 4000, 8000]

name, model = get_tfm_classifier(n_estimators=1)   # 1 member: isolate the core cost
model.fit(X[:200], y[:200]); model.predict_proba(X_query[:10])      # warm-up

print(f"{name}: predict time for 500 queries vs context size")
print(f"{'context rows':>12} {'seconds':>9} {'× prev':>7}")
prev = None
for n in sizes:
    model.fit(X[:n], y[:n])
    t0 = time.perf_counter()
    model.predict_proba(X_query)
    dt = time.perf_counter() - t0
    ratio = f"{dt / prev:.2f}" if prev else "-"
    print(f"{n:>12} {dt:>9.2f} {ratio:>7}")
    prev = dt
