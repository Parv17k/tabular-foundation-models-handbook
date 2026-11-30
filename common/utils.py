"""Small, dependency-light helpers shared by chapter scripts.

Every chapter script adds the repo root to ``sys.path`` and then does
``from common.utils import ...``. That keeps the scripts runnable from any
working directory without installing the repo as a package.
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from typing import Iterator

import numpy as np


def get_tfm_classifier(prefer: str | None = None, **kwargs):
    """Return a tabular-foundation-model classifier with the sklearn API.

    Order of preference (overridable with env var ``HANDBOOK_TFM``):
      1. ``tabicl``  - TabICL (BSD-3-Clause, weights auto-download from Hugging Face).
      2. ``tabpfn``  - TabPFN (needs a one-time license acceptance, see Ch. 02).

    Returns ``(name, estimator)``. Raises ImportError if neither is installed.
    """
    prefer = (prefer or os.environ.get("HANDBOOK_TFM", "tabicl")).lower()
    order = [prefer] + [m for m in ("tabicl", "tabpfn") if m != prefer]
    errors = []
    for name in order:
        try:
            if name == "tabicl":
                from tabicl import TabICLClassifier

                return "TabICL", TabICLClassifier(**kwargs)
            if name == "tabpfn":
                from tabpfn import TabPFNClassifier

                return "TabPFN", TabPFNClassifier(**kwargs)
        except ImportError as e:  # pragma: no cover - depends on the environment
            errors.append(f"{name}: {e}")
    raise ImportError(
        "No tabular foundation model installed. Run `pip install tabicl` "
        "or `pip install tabpfn`.\n" + "\n".join(errors)
    )


def get_tfm_regressor(prefer: str | None = None, **kwargs):
    """Regression counterpart of :func:`get_tfm_classifier`."""
    prefer = (prefer or os.environ.get("HANDBOOK_TFM", "tabicl")).lower()
    order = [prefer] + [m for m in ("tabicl", "tabpfn") if m != prefer]
    for name in order:
        try:
            if name == "tabicl":
                from tabicl import TabICLRegressor

                return "TabICL", TabICLRegressor(**kwargs)
            if name == "tabpfn":
                from tabpfn import TabPFNRegressor

                return "TabPFN", TabPFNRegressor(**kwargs)
        except ImportError:
            continue
    raise ImportError("Run `pip install tabicl` or `pip install tabpfn`.")


@contextmanager
def timer(label: str, store: dict | None = None) -> Iterator[None]:
    """Print (and optionally store) wall-clock time of a block."""
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    if store is not None:
        store[label] = dt
    print(f"[time] {label}: {dt:.2f}s")


def expected_calibration_error(y_true, proba, n_bins: int = 15) -> float:
    """Binary / top-label ECE with equal-width bins (Guo et al., ICML 2017).

    ``proba`` may be shape (n,) for the positive class or (n, k) for k classes;
    in the multiclass case the top-label confidence is used.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    if proba.ndim == 1:
        proba = np.column_stack([1 - proba, proba])
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)
