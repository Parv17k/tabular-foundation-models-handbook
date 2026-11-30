"""Minimal production-style serving for a tabular foundation model.

Design choices (see Chapter 07):
  * The context is loaded ONCE at startup from a versioned snapshot, and the
    model is "fit" once. Requests never trigger a re-fit.
  * Endpoints accept BATCHES of rows. Per-row calls are much slower for TFMs.
  * Every response carries the model card (weights version, context hash), so
    a prediction can always be traced to exactly what produced it.
  * /health reports readiness; the container can be warmed before traffic.

Run locally:
    pip install fastapi uvicorn
    CONTEXT_PATH=context.parquet uvicorn --app-dir 07_production_and_mlops_at_scale/code 02_serve_fastapi:app
    # or simply: python 07_production_and_mlops_at_scale/code/02_serve_fastapi.py  (self-test)

Without CONTEXT_PATH, a demo context (breast cancer) is used.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from common.utils import get_tfm_classifier

STATE: dict = {}
MAX_ROWS_PER_REQUEST = int(os.environ.get("MAX_ROWS_PER_REQUEST", "10000"))


def load_context() -> tuple[pd.DataFrame, np.ndarray]:
    path = os.environ.get("CONTEXT_PATH")
    if path:
        df = pd.read_parquet(path)
        target = os.environ.get("TARGET_COL", "target")
        return df.drop(columns=[target]), df[target].to_numpy()
    from sklearn.datasets import load_breast_cancer

    d = load_breast_cancer(as_frame=True)
    return d.data, d.target.to_numpy()


def context_fingerprint(X: pd.DataFrame, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(X, index=False).values.tobytes())
    h.update(np.ascontiguousarray(y).tobytes())
    return h.hexdigest()[:16]


@asynccontextmanager
async def lifespan(_: FastAPI):
    X, y = load_context()
    name, model = get_tfm_classifier()
    t0 = time.perf_counter()
    model.fit(X.to_numpy(), y)
    model.predict_proba(X.to_numpy()[:2])                     # warm-up
    STATE.update(
        model=model,
        features=list(X.columns),
        card={
            "model_family": name,
            "package_version": _pkg_version(name),
            "context_rows": int(len(X)),
            "context_sha256_16": context_fingerprint(X, y),
            "fit_seconds": round(time.perf_counter() - t0, 3),
        },
    )
    yield
    STATE.clear()


def _pkg_version(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name.lower())
    except PackageNotFoundError:
        return "unknown"


app = FastAPI(title="TFM inference service", lifespan=lifespan)


class PredictRequest(BaseModel):
    rows: list[dict[str, float | None]] = Field(..., description="Batch of feature dicts")


class PredictResponse(BaseModel):
    probabilities: list[list[float]]
    model_card: dict


@app.get("/health")
def health():
    return {"ready": "model" in STATE, **STATE.get("card", {})}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if "model" not in STATE:
        raise HTTPException(503, "model not ready")
    if not req.rows or len(req.rows) > MAX_ROWS_PER_REQUEST:
        raise HTTPException(422, f"send 1..{MAX_ROWS_PER_REQUEST} rows per request")
    df = pd.DataFrame(req.rows)
    missing = set(STATE["features"]) - set(df.columns)
    if missing:
        raise HTTPException(422, f"missing features: {sorted(missing)[:5]}")
    X = df[STATE["features"]].astype(float).to_numpy()           # enforce training column order
    proba = STATE["model"].predict_proba(X)
    return PredictResponse(probabilities=proba.round(6).tolist(), model_card=STATE["card"])


if __name__ == "__main__":
    # Self-test with FastAPI's TestClient (pip install httpx)
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        print("health:", client.get("/health").json())
        X, _ = load_context()
        body = {"rows": X.head(5).to_dict(orient="records")}
        t0 = time.perf_counter()
        r = client.post("/predict", json=body)
        print("status:", r.status_code, f"({(time.perf_counter()-t0)*1e3:.0f} ms for 5 rows)")
        print("first prediction:", r.json()["probabilities"][0])
        bad = client.post("/predict", json={"rows": [{"foo": 1.0}]})
        print("schema check:", bad.status_code, bad.json()["detail"][:40])
