"""Release tests for a tabular foundation model (run with: pytest -q).

Each test encodes a property a production TFM should have before release,
in the spirit of "The ML Test Score" (Breck et al., IEEE Big Data 2017):

1. Determinism        - same inputs twice give the same outputs.
2. Batch independence - a row's prediction does not depend on its batch mates
                        (up to floating-point tolerance).
3. Context-order      - shuffling the order of context rows barely changes
   robustness           predictions (TFMs are designed to be order-invariant;
                        ensembling and numerics allow small differences).
4. Quality gate       - performance on a frozen hold-out set stays above a floor.
5. Golden set         - predictions on a frozen "golden" input set match the
                        last approved release within tolerance. Catches silent
                        changes from package or checkpoint upgrades.

Tolerances are deliberately explicit: agree on them with the model owners.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.utils import get_tfm_classifier  # noqa: E402

GOLDEN = Path(__file__).with_name("golden_predictions.json")
TOL_EXACT, TOL_BATCH, TOL_ORDER = 1e-6, 1e-3, 1e-3


@pytest.fixture(scope="module")
def data():
    X, y = load_breast_cancer(return_X_y=True)
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)


@pytest.fixture(scope="module")
def model(data):
    X_tr, _, y_tr, _ = data
    _, m = get_tfm_classifier(n_estimators=4)
    return m.fit(X_tr, y_tr)


def test_determinism(model, data):
    X_te = data[1]
    a, b = model.predict_proba(X_te), model.predict_proba(X_te)
    assert np.max(np.abs(a - b)) <= TOL_EXACT


def test_batch_independence(model, data):
    X_te = data[1]
    full = model.predict_proba(X_te)[:5]
    alone = np.vstack([model.predict_proba(X_te[i:i + 1]) for i in range(5)])
    assert np.max(np.abs(full - alone)) <= TOL_BATCH


def test_context_order_robustness(data):
    X_tr, X_te, y_tr, _ = data
    perm = np.random.default_rng(1).permutation(len(X_tr))
    _, m1 = get_tfm_classifier(n_estimators=4)
    _, m2 = get_tfm_classifier(n_estimators=4)
    p1 = m1.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    p2 = m2.fit(X_tr[perm], y_tr[perm]).predict_proba(X_te)[:, 1]
    assert np.max(np.abs(p1 - p2)) <= TOL_ORDER


def test_quality_gate(model, data):
    _, X_te, _, y_te = data
    assert roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]) >= 0.97


def test_golden_set(model, data):
    X_golden = data[1][:20]
    current = model.predict_proba(X_golden)[:, 1].round(6).tolist()
    if not GOLDEN.exists():  # first run: record the approved release
        GOLDEN.write_text(json.dumps(current))
        pytest.skip("golden predictions recorded; re-run to compare")
    approved = np.array(json.loads(GOLDEN.read_text()))
    assert np.max(np.abs(np.array(current) - approved)) <= TOL_BATCH
