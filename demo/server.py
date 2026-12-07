"""Showcase server: the platform's models, assistant and monitoring behind one API, plus the web front end.

Run from the repository root:  PYTHONPATH=. uvicorn demo.server:app --port 7860
"""
import json
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from app.assistant import THRESHOLD, ask
from app.llm import MODEL_ID
from app.retrieval import DOCS, EMBED_ID, RERANK_ID, STORE, build_index
from mlops.drift import drift_table, shift_test
from mlops.monitoring import Monitor
from src.cleaning import CITIES, SEED
from src.features import RESTAURANTS, TARGET, distance_band
from src.metrics import CALL_COST, FN_COST, FP_COST, business_cost
from src.recommender import ItemCF

BEHAVIOUR = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
LABELS = {  # model feature -> words a person reads in the "why" panel
    "items": "Number of items", "distance_km": "Distance", "rider_load": "Rider workload", "promo_used": "Promo code",
    "log_order_value": "Order value", "avg_prep_min": "Kitchen prep time", "rating": "Restaurant rating",
    "price_tier": "Price tier", "hour_sin": "Time of day", "hour_cos": "Time of day", "is_peak": "Dinner peak (7–9 pm)",
    "restaurant_freq": "Restaurant popularity", "dist_x_rain": "Distance in rain",
}
ACTIONS = {"low": "No action", "medium": "Proactive confirmation message", "high": "Human support call"}


class Order(BaseModel):
    restaurant_id: int = Field(ge=1, le=len(RESTAURANTS))
    order_ts: datetime
    city: Literal[tuple(CITIES)]
    items: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0, le=50_000)
    distance_km: float = Field(gt=0, le=30)
    rider_load: int = Field(ge=0, le=10)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def _label(name: str) -> str:
    for prefix in ("city_", "weather_", "payment_mode_", "cuisine_", "distance_band_"):
        if name.startswith(prefix):
            value = name.removeprefix(prefix)
            value = {"cod": "cash on delivery", "upi": "UPI"}.get(value, value.replace("_", " "))
            return {"payment_mode_": "Payment: ", "weather_": "Weather: ", "city_": "City: ", "cuisine_": "Cuisine: ",
                    "distance_band_": "Distance band: "}[prefix] + value
    return LABELS.get(name, name)


def _warm_assistant(state) -> None:
    """Build the policy index and load the language model in the background, so the site is usable at once."""
    try:
        if not Path(STORE).exists():
            build_index()
        ask("How do refunds work?")
        state.assistant = "ready"
    except Exception as exc:  # the rest of the site keeps working without the assistant
        state.assistant = f"unavailable ({type(exc).__name__})"


def _headline(test: pd.DataFrame, train: pd.DataFrame, eta, cancel, thr: float) -> dict:
    p = cancel.predict_proba(test)[:, 1]
    rmse = root_mean_squared_error(test[TARGET], eta.predict(test))
    base = root_mean_squared_error(test[TARGET], np.full(len(test), train[TARGET].mean()))
    return {"eta_rmse": rmse, "eta_baseline_rmse": base, "eta_improvement": 1 - rmse / base,
            "pr_auc": average_precision_score(test.cancelled, p), "roc_auc": roc_auc_score(test.cancelled, p),
            "no_skill": float(test.cancelled.mean()), "cost_at_threshold": business_cost(test.cancelled, p >= thr),
            "cost_at_half": business_cost(test.cancelled, p >= 0.5), "test_orders": len(test)}


def _segments(customers: pd.DataFrame) -> dict:
    X = StandardScaler().fit_transform(customers[BEHAVIOUR])
    km = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit(X)
    prof = customers.assign(segment=km.labels_).groupby("segment")[BEHAVIOUR].mean()
    late, budget = prof.late_night_share.idxmax(), prof.monthly_orders.idxmin()
    names = {late: ("Late-night premium diners", "Secure rider and kitchen capacity after 10 pm; premium late-night menus."),
             budget: ("Occasional budget diners", "A 'second order this month' nudge with a low free-delivery threshold.")}
    deal = ({0, 1, 2} - set(names)).pop()
    names[deal] = ("Frequent deal-seekers", "Move from blanket discounts to a monthly free-delivery membership.")
    xy = PCA(2).fit_transform(X)
    return {"segments": [{"id": int(s), "name": names[s][0], "action": names[s][1], "customers": int((km.labels_ == s).sum())}
                         | {c: float(prof.loc[s, c]) for c in BEHAVIOUR} for s in range(3)],
            "points": [[round(float(a), 3), round(float(b), 3), int(s)] for (a, b), s in zip(xy, km.labels_, strict=True)]}


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = app.state
    s.eta, s.cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
    s.thr = json.loads(Path("models/cancel_threshold.json").read_text())
    s.meta = json.loads(Path("models/model_meta.json").read_text())
    s.train, s.test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    s.p_test = s.cancel.predict_proba(s.test)[:, 1]
    s.headline = _headline(s.test, s.train, s.eta, s.cancel, s.thr["threshold"])
    s.segments = _segments(pd.read_csv("data/customers.csv"))
    ratings = pd.read_csv("data/interactions.csv")
    s.cf = ItemCF(int(ratings.user_id.max()), len(RESTAURANTS)).fit(ratings)
    s.drift_cache, s.monitor, s.lock, s.assistant = {}, Monitor(), threading.Lock(), "warming up"
    threading.Thread(target=_warm_assistant, args=(s,), daemon=True).start()
    yield


app = FastAPI(title="Zomato Order Intelligence: case study", lifespan=lifespan, docs_url="/api/docs", redoc_url=None)


@app.get("/api/meta")
def meta(request: Request) -> dict:
    s = request.app.state
    rest = RESTAURANTS.reset_index()
    return {"cities": CITIES, "threshold": s.thr["threshold"], "bands": s.thr["bands"],
            "costs": {"missed": FN_COST, "message": FP_COST, "call": CALL_COST}, "headline": s.headline,
            "models": {k: {"name": s.meta[k]["name"], "version": s.meta[k]["version"]} for k in ("eta", "cancel")},
            "assistant": {"status": s.assistant, "llm": MODEL_ID, "embedder": EMBED_ID, "reranker": RERANK_ID,
                          "threshold": THRESHOLD},
            "restaurants": rest[["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]].to_dict("records")}


@app.post("/api/order")
def order(o: Order, request: Request) -> dict:
    s, started = request.app.state, time.perf_counter()
    frame = pd.DataFrame([o.model_dump()])
    eta = float(s.eta.predict(frame)[0])
    p = float(s.cancel.predict_proba(frame)[0, 1])
    band = "low" if p < s.thr["bands"]["confirm"] else "medium" if p < s.thr["bands"]["call"] else "high"
    x = s.cancel[:-1].transform(frame)[0]                     # the row as the logistic regression sees it
    model = s.cancel.named_steps["model"]
    contrib = pd.Series(x * model.coef_[0], index=s.cancel.named_steps["prep"].get_feature_names_out())
    contrib = contrib.groupby(contrib.index.map(_label)).sum()
    drivers = contrib[contrib.abs() > 0.02].sort_values(key=abs, ascending=False).head(6)
    rmse = s.meta["eta"]["val_rmse_by_band"][str(distance_band(pd.Series([o.distance_km]))[0])]
    s.monitor.record("/api/order", s.meta["cancel"]["version"], int(p >= s.thr["threshold"]), max(p, 1 - p), started,
                     flagged=bool(p >= s.thr["threshold"]))
    return {"eta_minutes": eta, "eta_range": [max(eta - rmse, 1.0), eta + rmse], "cancel_probability": p,
            "baseline_probability": float(1 / (1 + np.exp(-model.intercept_[0]))), "band": band, "action": ACTIONS[band],
            "action_cost": {"low": 0, "medium": FP_COST, "high": CALL_COST}[band],
            "drivers": [{"feature": k, "effect": round(float(v), 3)} for k, v in drivers.items()],
            "versions": {k: s.meta[k]["version"] for k in ("eta", "cancel")}}


@app.post("/api/ask")
def support(q: Question, request: Request) -> dict:
    s, started = request.app.state, time.perf_counter()
    if s.assistant != "ready":
        raise HTTPException(503, f"The assistant is {s.assistant}; try again in a minute.")
    with s.lock:                                              # one generation at a time on a small CPU
        result = ask(q.question)
    s.monitor.record("/api/ask", MODEL_ID, "refused" if result["refused"] else "answered",
                     result["guardrails"].get("similarity", 0.0), started)
    texts = {d["doc_id"]: d["text"] for d in DOCS}
    return result | {"source_texts": {d: texts[d] for d in result["sources"]}, "latency_ms": (time.perf_counter() - started) * 1000}


@app.get("/api/drift")
def drift(request: Request, km: float = 0.0, heavy: float = 0.08) -> dict:
    s = request.app.state
    km, heavy = round(min(max(km, 0.0), 8.0), 1), round(min(max(heavy, 0.08), 0.6), 2)
    if (km, heavy) not in s.drift_cache:
        cur = s.test.assign(distance_km=s.test.distance_km + km)
        if heavy > 0.08:
            cur, _ = shift_test(cur, SEED, heavy_share=heavy, km=0.0)
        t = drift_table(s.train, cur)
        s.drift_cache[(km, heavy)] = [{"input": r.input, "model_feature": r.model_feature != "not a model feature",
                                       "psi": float(r.psi), "flag": r.flag} for r in t.itertuples()]
    return {"km": km, "heavy": heavy, "rows": s.drift_cache[(km, heavy)]}


@app.get("/api/fairness")
def fairness(request: Request, threshold: float = 0.13) -> dict:
    s = request.app.state
    t = min(max(threshold, 0.05), 0.95)
    y, flag = s.test.cancelled.to_numpy(), s.p_test >= t
    rows = []
    for city in CITIES:
        m = (s.test.city == city).to_numpy()
        yc, fc = y[m], flag[m]
        rows.append({"city": city, "orders": int(m.sum()), "cancellations": int(yc.sum()), "selection_rate": float(fc.mean()),
                     "tpr": float(fc[yc == 1].mean()), "precision": float(yc[fc].mean()) if fc.any() else 0.0})
    sel = [r["selection_rate"] for r in rows]
    return {"threshold": t, "cities": rows, "selection_ratio": min(sel) / max(sel) if max(sel) else 1.0,
            "cost_per_1000": business_cost(y, flag), "recall": float(flag[y == 1].mean()), "flagged_share": float(flag.mean())}


@app.get("/api/segments")
def segments(request: Request) -> dict:
    return request.app.state.segments


@app.get("/api/recommend")
def recommend(request: Request, user_id: int = 1) -> dict:
    s = request.app.state
    if not 1 <= user_id <= s.cf.n_users:
        raise HTTPException(422, f"user_id must be between 1 and {s.cf.n_users}")
    top = s.cf.top_n(user_id, 5).merge(RESTAURANTS.reset_index(), on="restaurant_id")
    history = int(s.cf.rated[user_id - 1].sum())
    return {"user_id": user_id, "rated": history, "recommendations": top.to_dict("records")}


@app.get("/api/ops")
def ops(request: Request) -> dict:
    m = request.app.state.monitor
    return {"predictions": m.total_predictions, "errors": m.total_errors, "flagged_share": m.flagged_share,
            "latency": m.latency_percentiles() if m.latencies_ms else None, "assistant": request.app.state.assistant}


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse("demo/web/index.html")


app.mount("/", StaticFiles(directory="demo/web"), name="web")
