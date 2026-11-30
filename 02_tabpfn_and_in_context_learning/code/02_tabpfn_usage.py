# %% [markdown]
# # 02 · TabPFN usage patterns (tabpfn package, Nov 2026)
#
# API verified against the official repository README and source
# (github.com/PriorLabs/TabPFN, Nov 2026). If something fails, check the
# README; the package changes quickly.
#
# Setup:
#   pip install tabpfn
#   First run opens a browser to log in and accept the model license.
#   Headless/CI: accept the license on the vendor's website, then
#   `export TABPFN_TOKEN=...` (see README).
#
# A GPU is recommended. On CPU the package caps the dataset size:
#   - 5,000 samples for v3 / v3.5 / v3.5-Fast
#   - 1,000 samples for older versions
#   Override with TABPFN_ALLOW_CPU_LARGE_DATASET=true.

# %%
import sys

try:
    from tabpfn import TabPFNClassifier, TabPFNRegressor
except ImportError:
    sys.exit("pip install tabpfn  (then re-run)")

from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split

# %% [markdown]
# ## 1. Classification: the default model version

# %%
X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

clf = TabPFNClassifier()              # device="auto"
clf.fit(X_tr, y_tr)                   # downloads the checkpoint on first use
print("AUC:", roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))

# %% [markdown]
# ## 2. Regression, on a CPU-friendly subsample

# %%
Xr, yr = fetch_california_housing(return_X_y=True)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, train_size=2000, test_size=1000, random_state=0)
reg = TabPFNRegressor()
reg.fit(Xr_tr, yr_tr)
print("RMSE:", mean_squared_error(yr_te, reg.predict(Xr_te)) ** 0.5)

# %% [markdown]
# ## 3. Pinning a model version (do this in production!)
# Versions available in Nov 2026: v2, v2.5, v2.6, v3, v3.5 (default) and
# v3.5-fast. Pin one explicitly so a package upgrade can't silently change
# your model. You can also set the env var TABPFN_MODEL_VERSION before import.

# %%
from tabpfn.constants import ModelVersion

clf_v2 = TabPFNClassifier.create_default_for_version(ModelVersion.V2)
# V2 weights: custom license (Apache-2.0 plus an attribution requirement).
# 2.5+ weights: non-commercial license; a commercial license is available from the vendor.

# %% [markdown]
# ## 4. Fast repeated prediction: cache the context
# `fit_mode` options (from the source docstring):
#   - "low_memory": preprocess on demand at predict time
#   - "fit_preprocessors" (default): cache preprocessing at fit
#   - "fit_with_cache": also build the transformer KV cache. Much faster
#     repeated predict() calls on the same training data, at a large memory cost
#   - "batched": used internally for fine-tuning

# %%
fast = TabPFNClassifier(fit_mode="fit_with_cache")
fast.fit(X_tr, y_tr)
for _ in range(3):                    # e.g. a stream of request batches
    fast.predict_proba(X_te)

# %% [markdown]
# ## 5. Always predict in batches
# The README warns that predicting one row per call is "almost 100 times
# slower" than passing the whole test set at once.

# %%
proba_batch = clf.predict_proba(X_te)             # one call
# proba_slow = [clf.predict_proba(row[None]) for row in X_te]   # avoid

# %% [markdown]
# ## 6. Save / load a *fitted* estimator
# The saved archive stores the fitted state but omits the large foundation
# weights. **The fitted state includes your training data.** Treat the file
# as sensitive data (Chapter 07).

# %%
from tabpfn import load_fitted_tabpfn_model, save_fitted_tabpfn_model

save_fitted_tabpfn_model(clf, "clf.tabpfn_fit")
clf_loaded = load_fitted_tabpfn_model("clf.tabpfn_fit", device="auto")
print("reloaded AUC:", roc_auc_score(y_te, clf_loaded.predict_proba(X_te)[:, 1]))
