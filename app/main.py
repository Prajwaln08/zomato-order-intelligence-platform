"""FastAPI service: ETA and cancellation-risk predictions from the saved Part B pipelines and the Part D support assistant.

Run from the repository root:  uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from app.assistant import THRESHOLD, ask
from app.llm import MODEL_ID, MODEL_REVISION
from app.retrieval import EMBED_ID, MATCH_ID, RERANK_ID
from mlops.monitoring import Monitor
from src.cleaning import CITIES
from src.features import distance_band


class OrderRequest(BaseModel):
    """The raw order fields known when the order is placed (prep_time_min is excluded by the leakage register)."""
    restaurant_id: int = Field(ge=1)
    order_ts: datetime
    city: Literal[tuple(CITIES)]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    rider_load: int = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the models, the threshold and their metadata once, at start-up."""
    app.state.eta = joblib.load("models/eta_pipeline.joblib")
    app.state.cancel = joblib.load("models/cancel_pipeline.joblib")
    app.state.threshold = json.loads(Path("models/cancel_threshold.json").read_text())
    app.state.meta = json.loads(Path("models/model_meta.json").read_text())
    app.state.monitor = Monitor()
    yield


app = FastAPI(title="Zomato Order Intelligence API", lifespan=lifespan)


@app.middleware("http")
async def count_errors(request: Request, call_next):
    path, started = request.url.path, time.perf_counter()
    counted = path.startswith(("/predict", "/support"))
    meta = request.app.state.meta
    version = {"/predict/eta": meta["eta"]["version"], "/predict/cancel-risk": meta["cancel"]["version"],
               "/support/ask": MODEL_REVISION[:12]}.get(path)
    try:
        response = await call_next(request)
    except Exception:                                        # an unhandled error is a failed request too
        if counted:
            request.app.state.monitor.record_error(path, version, 500, started)
        raise
    if counted and response.status_code >= 400:              # only the path and status are logged, never the body
        request.app.state.monitor.record_error(path, version, response.status_code, started)
    return response


def _frame(order: OrderRequest) -> pd.DataFrame:
    return pd.DataFrame([order.model_dump()])


@app.get("/")
def root() -> dict:
    return {"message": "Welcome to the Zomato Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/info")
def info(request: Request) -> dict:
    meta, thr = request.app.state.meta, request.app.state.threshold
    return {"models": {key: {k: meta[key][k] for k in ("name", "version", "raw_inputs", "features")} for key in ("eta", "cancel")}
            | {"cancel_threshold": thr["threshold"], "oversight_bands": thr["bands"]},
            "assistant": {"llm": f"{MODEL_ID}@{MODEL_REVISION[:12]}", "embedder": EMBED_ID, "example_matcher": MATCH_ID,
                          "reranker": RERANK_ID,
                          "similarity_threshold": THRESHOLD}}


@app.post("/predict/eta")
def predict_eta(order: OrderRequest, request: Request) -> dict:
    started, state = time.perf_counter(), request.app.state
    eta = float(state.eta.predict(_frame(order))[0])
    band_rmse = state.meta["eta"]["val_rmse_by_band"][str(distance_band(pd.Series([order.distance_km]))[0])]
    version = state.meta["eta"]["version"]
    state.monitor.record("/predict/eta", version, round(eta, 3), band_rmse, started)
    return {"eta_minutes": eta, "model_version": version}


@app.post("/predict/cancel-risk")
def predict_cancel(order: OrderRequest, request: Request) -> dict:
    started, state = time.perf_counter(), request.app.state
    p = float(state.cancel.predict_proba(_frame(order))[0, 1])
    threshold = state.threshold["threshold"]
    flag = int(p >= threshold)
    version = state.meta["cancel"]["version"]
    state.monitor.record("/predict/cancel-risk", version, flag, max(p, 1 - p), started, flagged=bool(flag))
    return {"cancel_probability": p, "flag": flag, "threshold": threshold, "model_version": version}


@app.post("/support/ask")
def support_ask(body: Question, request: Request) -> dict:
    started = time.perf_counter()
    result = ask(body.question)
    request.app.state.monitor.record("/support/ask", MODEL_REVISION[:12], "refused" if result["refused"] else "answered",
                                     result["guardrails"].get("similarity", 0.0), started)
    return result
