# %% [markdown]
# # 02 · One model, many small datasets (the multi-tenant pattern)
#
# A software platform serves 20 tenants. Each has its own small labelled table
# (150-600 rows) with a related but different relationship between features
# and outcome. Three strategies:
#
#   A. One GBDT per tenant              - many models to train, tune and monitor
#   B. One global GBDT on pooled data   - one model, tenant ID as a feature
#   C. One pretrained TFM, a context per tenant - one model, no training
#
# We report mean and worst-tenant ROC AUC on each tenant's own held-out rows.

# %%
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common.utils import get_tfm_classifier

rng = np.random.default_rng(0)
N_TENANTS, N_FEAT = 20, 8
shared_w = rng.normal(size=N_FEAT)                    # structure common to all tenants
tenants = []
for t in range(N_TENANTS):
    n = int(rng.integers(150, 600))
    w = shared_w + rng.normal(scale=0.8, size=N_FEAT)  # tenant-specific deviation
    X = rng.normal(size=(n, N_FEAT))
    logit = X @ w * 0.6 + 0.8 * np.tanh(X[:, 0] * X[:, 1]) + rng.normal(0, 0.5)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    tenants.append(train_test_split(X, y, test_size=0.4, stratify=y, random_state=t))

gbdt = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
name, tfm = get_tfm_classifier(n_estimators=2)
results, timing = {}, {}

# A. one GBDT per tenant
t0 = time.perf_counter()
results["A. GBDT per tenant"] = [roc_auc_score(yte, clone(gbdt).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
                                 for Xtr, Xte, ytr, yte in tenants]
timing["A. GBDT per tenant"] = time.perf_counter() - t0

# B. one global GBDT, tenant ID appended as a categorical feature
t0 = time.perf_counter()
Xg = np.vstack([np.column_stack([Xtr, np.full(len(Xtr), i)]) for i, (Xtr, _, _, _) in enumerate(tenants)])
yg = np.concatenate([ytr for _, _, ytr, _ in tenants])
glob = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0,
                                      categorical_features=[N_FEAT]).fit(Xg, yg)
results["B. global GBDT + tenant ID"] = [
    roc_auc_score(yte, glob.predict_proba(np.column_stack([Xte, np.full(len(Xte), i)]))[:, 1])
    for i, (_, Xte, _, yte) in enumerate(tenants)]
timing["B. global GBDT + tenant ID"] = time.perf_counter() - t0

# C. one TFM, the tenant's rows as context
t0 = time.perf_counter()
results[f"C. {name}, context per tenant"] = [
    roc_auc_score(yte, clone(tfm).fit(Xtr, ytr).predict_proba(Xte)[:, 1]) for Xtr, Xte, ytr, yte in tenants]
timing[f"C. {name}, context per tenant"] = time.perf_counter() - t0

print(f"{'strategy':<32}{'mean AUC':>10}{'worst tenant':>14}{'models to maintain':>20}{'seconds':>9}")
for k, v in results.items():
    n_models = N_TENANTS if k.startswith("A") else 1
    print(f"{k:<32}{np.mean(v):>10.3f}{np.min(v):>14.3f}{n_models:>20}{timing[k]:>9.1f}")
