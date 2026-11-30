# %% [markdown]
# # 03 · Retrieval: give each query a *local* context
#
# Idea (cf. LoCalPFN, Thomas et al. 2024, arXiv:2406.05207; that paper also
# fine-tunes, we only retrieve): for a chunk of query rows, gather the k
# nearest training rows of each query, take the union as the context, fit the
# TFM on that context and predict the chunk.
#
# Distances are computed on **standardized** features (retrieval only); the
# TFM still receives the raw features.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from common.utils import get_tfm_classifier, timer


class RetrievalContextClassifier(ClassifierMixin, BaseEstimator):
    """Fit ``estimator`` on the union of each query chunk's k nearest neighbours."""

    def __init__(self, estimator, k=100, chunk_size=128, max_context=3000):
        self.estimator = estimator
        self.k = k
        self.chunk_size = chunk_size
        self.max_context = max_context

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(self.y_)
        self.scaler_ = StandardScaler().fit(self.X_)
        self.nn_ = NearestNeighbors(n_neighbors=self.k).fit(self.scaler_.transform(self.X_))
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        out = np.zeros((len(X), len(self.classes_)))
        for s in range(0, len(X), self.chunk_size):
            chunk = X[s:s + self.chunk_size]
            _, nbrs = self.nn_.kneighbors(self.scaler_.transform(chunk))
            ctx = np.unique(nbrs.ravel())[: self.max_context]
            y_ctx = self.y_[ctx]
            if len(np.unique(y_ctx)) == 1:                 # pure neighbourhood
                out[s:s + len(chunk), np.searchsorted(self.classes_, y_ctx[0])] = 1.0
                continue
            m = clone(self.estimator).fit(self.X_[ctx], y_ctx)
            p = m.predict_proba(chunk)
            for j, c in enumerate(m.classes_):
                out[s:s + len(chunk), np.searchsorted(self.classes_, c)] = p[:, j]
        return out

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# %%
if __name__ == "__main__":
    # many local clusters: a problem where *local* context should help
    X, y = make_classification(n_samples=31000, n_features=10, n_informative=8,
                               n_clusters_per_class=20, class_sep=1.5, random_state=3)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=1000, stratify=y, random_state=0)
    name, tfm = get_tfm_classifier(n_estimators=2)

    rng = np.random.default_rng(0)
    rand_idx = rng.choice(len(X_tr), 3000, replace=False)
    with timer(f"{name} global random 3K context"):
        p_global = clone(tfm).fit(X_tr[rand_idx], y_tr[rand_idx]).predict_proba(X_te)[:, 1]
    with timer(f"{name} retrieval (k=100, ≤3K per chunk)"):
        p_local = RetrievalContextClassifier(tfm, k=100).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]

    print(f"\nglobal random context AUC = {roc_auc_score(y_te, p_global):.4f}")
    print(f"retrieved local context AUC = {roc_auc_score(y_te, p_local):.4f}")
    print("Same context budget; retrieval chooses *which* rows the model sees.")
