"""Prediction logging (one JSON line per request) and in-process metrics: counter, gauge and latency distribution."""
import json
import time
import uuid
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

LOG_PATH = Path("logs/predictions.jsonl")


class Monitor:
    """Counter (predictions, errors), gauge (flagged share of the last 100 cancel-risk predictions), latency distribution."""

    def __init__(self):
        self.total_predictions = 0
        self.total_errors = 0
        self.recent_flags = deque(maxlen=100)
        self.latencies_ms: list[float] = []

    def record(self, endpoint: str, model_version: str, prediction, confidence: float, started: float, flagged: bool | None = None) -> None:
        """Count, time and log one successful prediction; the request body is never passed in, so it cannot be logged."""
        latency = (time.perf_counter() - started) * 1000
        self.total_predictions += 1
        self.latencies_ms.append(latency)
        if flagged is not None:
            self.recent_flags.append(flagged)
        LOG_PATH.parent.mkdir(exist_ok=True)
        with LOG_PATH.open("a") as f:
            f.write(json.dumps({"timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"), "request_id": uuid.uuid4().hex[:12],
                                "endpoint": endpoint, "model_version": model_version, "prediction": prediction,
                                "confidence": round(confidence, 4), "latency_ms": round(latency, 3)}) + "\n")

    def record_error(self) -> None:
        self.total_errors += 1

    @property
    def flagged_share(self) -> float:
        return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def latency_percentiles(self) -> dict:
        return {f"p{q}": float(np.percentile(self.latencies_ms, q)) for q in (50, 95, 99)}
