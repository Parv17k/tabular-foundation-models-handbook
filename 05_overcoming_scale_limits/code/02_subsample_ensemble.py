# %% [markdown]
# # 02 · Subsample-ensemble: a TFM on more rows than its comfortable context
#
# `SubsampleEnsembleClassifier` fits K copies of any classifier, each on a
# different **stratified** subsample of the training data, and averages their
# probabilities. It is plain bagging, applied to the context.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common.utils import get_tfm_classifier, timer


class SubsampleEnsembleClassifier(ClassifierMixin, BaseEstimator):
    """Average K copies of ``estimator`` fitted on stratified subsamples.

    Parameters
    ----------
    estimator : sklearn-style classifier (TFM or anything else)
    n_members : number of subsamples / members
    max_rows : context rows per member
    min_per_class : guarantee rare classes appear in every member's context
    """

    def __init__(self, estimator, n_members=4, max_rows=2000, min_per_class=10, random_state=0):
        self.estimator = estimator
        self.n_members = n_members
        self.max_rows = max_rows
        self.min_per_class = min_per_class
        self.random_state = random_state

    def _stratified_idx(self, y, rng):
        idx = []
        classes, counts = np.unique(y, return_counts=True)
        frac = min(1.0, self.max_rows / len(y))
        for c, cnt in zip(classes, counts):
            pool = np.flatnonzero(y == c)
            k = min(cnt, max(self.min_per_class, int(round(frac * cnt))))
            idx.append(rng.choice(pool, size=k, replace=False))
        return np.concatenate(idx)

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        self.members_ = []
        for _ in range(self.n_members):
            idx = self._stratified_idx(y, rng)
            self.members_.append(clone(self.estimator).fit(X[idx], y[idx]))
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        out = np.zeros((len(X), len(self.classes_)))
        for m in self.members_:
            p = m.predict_proba(X)
            # align member classes with ensemble classes (a member may miss one)
            for j, c in enumerate(m.classes_):
                out[:, np.searchsorted(self.classes_, c)] += p[:, j]
        return out / out.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# %%
if __name__ == "__main__":
    X, y = make_classification(n_samples=42000, n_features=20, n_informative=12,
                               n_clusters_per_class=4, flip_y=0.02, random_state=1)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=2000, stratify=y, random_state=0)
    name, tfm = get_tfm_classifier(n_estimators=2)

    candidates = {
        f"HistGBDT (all {len(X_tr)} rows)": HistGradientBoostingClassifier(max_iter=500, random_state=0),
        f"{name} single 2K subsample": SubsampleEnsembleClassifier(tfm, n_members=1, max_rows=2000),
        f"{name} 4×2K subsample-ensemble": SubsampleEnsembleClassifier(tfm, n_members=4, max_rows=2000),
    }
    for label, model in candidates.items():
        with timer(label):
            model.fit(X_tr, y_tr)
            p = model.predict_proba(X_te)[:, 1]
        print(f"   AUC = {roc_auc_score(y_te, p):.4f}")
    print("\nQuestions to ask: does a small context already match the full-data GBDT?\n"
          "Does ensembling subsamples add accuracy, and is it worth the extra compute?")
