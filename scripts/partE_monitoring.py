"""Part E task 4: 200 simulated prediction requests through the test client, latency percentiles, metrics and sample
log lines.

Run from the repository root (after partD_build_index.py):  PYTHONPATH=. python scripts/partE_monitoring.py
"""

import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import LOG_PATH
from src.features import RAW_INPUTS
from src.report import md_table, write_section

P99 = (
    "Why P99 rather than the mean: the slowest 1% of requests are the ones customers notice and every frequent "
    "user meets several times a day, so a healthy-looking average can hide a tail that times out the checkout."
)
REPORT, VLOG = "reports/partE_serving_and_responsible_ai.md", "docs/verification_log.md"
LOG_PATH.unlink(missing_ok=True)  # start from an empty log for this run

test = pd.read_csv("data/test.csv").dropna(subset=RAW_INPUTS)
bodies = [{**r, "rider_load": int(r["rider_load"])} for r in test[RAW_INPUTS].head(100).to_dict("records")]
questions = [q["question"] for q in json.loads(Path("data/golden_set.json").read_text())[:5]]

with TestClient(app) as client:
    monitor = app.state.monitor
    for i in range(200):  # alternate the two prediction endpoints, 100 requests each
        path = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
        assert client.post(path, json=bodies[i // 2]).status_code == 200
    model_latency = monitor.latency_percentiles()
    assert client.post("/predict/eta", json={**bodies[0], "items": 0}).status_code == 422  # one counted error
    for q in questions:
        assert client.post("/support/ask", json={"question": q}).status_code == 200
    assistant_ms = monitor.latencies_ms[200:]
    summary = {
        "total_predictions": monitor.total_predictions,
        "total_errors": monitor.total_errors,
        "flagged_share_last_100_cancel_risk": monitor.flagged_share,
    }

lines = LOG_PATH.read_text().splitlines()
latency = pd.DataFrame(
    [
        {"requests": "200 prediction requests (100 ETA + 100 cancel-risk)"} | model_latency,
        {"requests": f"{len(questions)} support questions (local LLM)"}
        | {f"p{q}": float(pd.Series(assistant_ms).quantile(q / 100)) for q in (50, 95, 99)},
    ]
)
print(latency.round(3).to_string(index=False))
print(summary)
print(f"log lines written: {len(lines)}")
errors = [l for l in lines if json.loads(l).get("status_code")]
assert len(lines) == 206 and len(errors) == 1, "every request, the failed one included, must write exactly one line"
assert all("order_id" not in l and "customer_id" not in l and "question" not in l for l in lines), (
    "log contains a request field"
)
text = (
    "**Latency in milliseconds, measured inside the service** (from the request reaching the endpoint to the "
    "response)\n\n"
    + md_table(latency, 3)
    + f"\n\n{P99}\n\n**Metrics after the run**\n\n"
    + md_table(pd.DataFrame([summary]), 4)
)
write_section(REPORT, "monitoring", text)
write_section(
    VLOG,
    "monitoring",
    "Command: `PYTHONPATH=. python scripts/partE_monitoring.py`\n\n"
    + text
    + f"\n\n**20 sample lines of `logs/predictions.jsonl`** ({len(lines)} lines written, one per request including the "
    "rejected one; no request body, customer or order identifier, or personal data)\n\n```json\n"
    + "\n".join(lines[:10] + lines[-10:])  # the last ten include the rejected request
    + "\n```",
)
print(f"report updated: {REPORT}, {VLOG}")
