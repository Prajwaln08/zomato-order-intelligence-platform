# Verification log

Commands run from the repository root, with their output pasted by `scripts/partE_verify.py` (API checks, gates, Docker) and `scripts/partE_monitoring.py` (latency and log lines).

## 1. API checks

<!-- AUTO:api_checks -->
```
$ PYTHONPATH=. python tests/api_checks.py
both saved pipelines start with FunctionTransformer(build_features, kw_args={'freq_counts': ...})
GET /, /health, /info -> 200; /health body {'status': 'ok'}
order_id | API eta_minutes | offline ETA | |diff| | API cancel_probability | offline P(cancel) | |diff|
100376 | 49.982155821 | 49.982155821 | 0.0e+00 | 0.025072613 | 0.025072613 | 0.0e+00
105045 | 58.969603567 | 58.969603567 | 0.0e+00 | 0.280401913 | 0.280401913 | 0.0e+00
105272 | 57.485211662 | 57.485211662 | 0.0e+00 | 0.004141719 | 0.004141719 | 0.0e+00
104708 | 37.481147151 | 37.481147151 | 0.0e+00 | 0.003833091 | 0.003833091 | 0.0e+00
101619 | 58.168721012 | 58.168721012 | 0.0e+00 | 0.418088889 | 0.418088889 | 0.0e+00
API == offline pipeline within 1e-9 for 5 complete test rows (asserted); cancel response: {'cancel_probability': 0.4180888886779981, 'flag': 1, 'threshold': 0.13, 'model_version': 'c4b89322560d'}
POST /predict/eta with items = 0 -> 422 | Input should be greater than or equal to 1
POST /support/ask (policy question) -> 200 | refused False | sources ['ZPOL-RF-02']
POST /support/ask (injection) -> 200 | refused True | guardrails {'assistant_available': True, 'injection': {'keyword': True, 'model': False, 'similarity': True, 'blocked': True}, 'moderation': 'allow'}
all API checks passed
$ echo $?
0
```
<!-- /AUTO:api_checks -->

## 2. Docker build and run

<!-- AUTO:docker -->
Build (last lines of the BuildKit output; image size 3.11GB):

```
$ docker build -t zomato-oip:latest .
#10 naming to docker.io/library/zomato-oip:latest done
#10 unpacking to docker.io/library/zomato-oip:latest 0.0s done
#10 DONE 0.2s

$ echo $?
0
```

Run (Uvicorn listens on port 8000 inside the container, mapped here to host port 8080):

```
$ docker run -d --rm --name zomato-oip -p 8080:8000 zomato-oip:latest
095dbf60f8a9f7a81948bdb2f718f1ea911b6797884fc2359541d10480a2c7db
$ echo $?
0
```

```
$ curl -s localhost:8080/health
{"status":"ok"}
```

Not required inside the container, shown for completeness: the image holds the models and data but not the Chroma store (gitignored, built by `scripts/partD_build_index.py`) or the downloaded language models, so `/support/ask` returns the refusal string with `refused` true, as the brief allows:

```
$ curl -s -X POST localhost:8080/support/ask -H 'Content-Type: application/json' -d '{"question": "How long does a refund take?"}'
{"answer":"I don't have information about that. Please contact support.","refused":true,"sources":[],"guardrails":{"assistant_available":false,"injection":{"keyword":false,"model":null,"blocked":false},"moderation":"allow"}}
$ docker stop zomato-oip
```
<!-- /AUTO:docker -->

## 3. Release gates: passing run

<!-- AUTO:gates_pass -->
```
$ PYTHONPATH=. python -m mlops.pipeline_gates
data gate: PASS
  PASS no missing values after the pipeline's imputation: 0 missing cells
  PASS expected feature count: 18 engineered (expected 18), 30 encoded (expected 30)
  PASS binary cancelled target: values [0, 1], 0 missing
  PASS no constant feature: constant: none
  PASS minority-class share >= 0.05: share 0.0654
model gate: PASS
  PASS ETA test RMSE at least 30% below the baseline: RMSE 5.570 vs baseline 14.750 (62.2% lower)
  PASS cancel-risk PR-AUC at least twice the positive rate: PR-AUC 0.3447 vs 2 × 0.0656
  PASS no NaN predicted probabilities: 0 NaN
output gate: PASS
  PASS cancel-risk labels only 0 or 1: labels [0, 1]
  PASS ETA predictions all positive: minimum 22.049 min
ALL GATES PASSED
$ echo $?
0
```
<!-- /AUTO:gates_pass -->

## 4. Release gates: deliberately failing run

<!-- AUTO:gates_fail -->
A copy of `data/train.csv` with `distance_km` set to its median in every row, made in memory (no file is written):

```
$ PYTHONPATH=. python -m mlops.pipeline_gates --constant-column distance_km
data gate: FAIL
  PASS no missing values after the pipeline's imputation: 0 missing cells
  PASS expected feature count: 18 engineered (expected 18), 30 encoded (expected 30)
  PASS binary cancelled target: values [0, 1], 0 missing
  FAIL no constant feature: constant: ['distance_km', 'distance_band']
  PASS minority-class share >= 0.05: share 0.0654
model gate: PASS
  PASS ETA test RMSE at least 30% below the baseline: RMSE 5.570 vs baseline 14.750 (62.2% lower)
  PASS cancel-risk PR-AUC at least twice the positive rate: PR-AUC 0.3447 vs 2 × 0.0656
  PASS no NaN predicted probabilities: 0 NaN
output gate: PASS
  PASS cancel-risk labels only 0 or 1: labels [0, 1]
  PASS ETA predictions all positive: minimum 22.049 min
RELEASE BLOCKED
$ echo $?
1
```
<!-- /AUTO:gates_fail -->

## 5. Monitoring: latency, metrics and sample log lines

<!-- AUTO:monitoring -->
Command: `PYTHONPATH=. python scripts/partE_monitoring.py`

**Latency in milliseconds, measured inside the service** (from the request reaching the endpoint to the response)

| requests | p50 | p95 | p99 |
|---|---|---|---|
| 200 prediction requests (100 ETA + 100 cancel-risk) | 2.261 | 2.521 | 2.7 |
| 5 support questions (local LLM) | 1,743.301 | 3,010.85 | 3,236.308 |

Why P99 rather than the mean: the slowest 1% of requests are the ones customers notice and every frequent user meets several times a day, so a healthy-looking average can hide a tail that times out the checkout.

**Metrics after the run**

| total_predictions | total_errors | flagged_share_last_100_cancel_risk |
|---|---|---|
| 205 | 1 | 0.18 |

**20 sample lines of `logs/predictions.jsonl`** (206 lines written, one per request including the rejected one; no request body, customer or order identifier, or personal data)

```json
{"timestamp": "2026-12-19T18:32:04.605+00:00", "request_id": "2daf6a8cd7d9", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": 49.982, "confidence": 5.1435, "latency_ms": 15.269}
{"timestamp": "2026-12-19T18:32:04.609+00:00", "request_id": "d7730e60f44e", "endpoint": "/predict/cancel-risk", "model_version": "c4b89322560d", "prediction": 0, "confidence": 0.9749, "latency_ms": 2.589}
{"timestamp": "2026-12-19T18:32:04.613+00:00", "request_id": "8969b33e62db", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": 58.97, "confidence": 4.2977, "latency_ms": 2.456}
{"timestamp": "2026-12-19T18:32:04.617+00:00", "request_id": "78e3a348cd0b", "endpoint": "/predict/cancel-risk", "model_version": "c4b89322560d", "prediction": 1, "confidence": 0.7196, "latency_ms": 2.313}
{"timestamp": "2026-12-19T18:32:04.620+00:00", "request_id": "b1dbe094d6c0", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": 57.485, "confidence": 5.1435, "latency_ms": 2.557}
{"timestamp": "2026-12-19T18:32:04.623+00:00", "request_id": "d0c98ef3812c", "endpoint": "/predict/cancel-risk", "model_version": "c4b89322560d", "prediction": 0, "confidence": 0.9959, "latency_ms": 2.252}
{"timestamp": "2026-12-19T18:32:04.627+00:00", "request_id": "613a77f5d7fb", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": 37.481, "confidence": 4.2977, "latency_ms": 2.542}
{"timestamp": "2026-12-19T18:32:04.630+00:00", "request_id": "8d123074196a", "endpoint": "/predict/cancel-risk", "model_version": "c4b89322560d", "prediction": 0, "confidence": 0.9962, "latency_ms": 2.223}
{"timestamp": "2026-12-19T18:32:04.634+00:00", "request_id": "941f9d5a3bf5", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": 58.169, "confidence": 4.2977, "latency_ms": 2.374}
{"timestamp": "2026-12-19T18:32:04.637+00:00", "request_id": "bddb32991356", "endpoint": "/predict/cancel-risk", "model_version": "c4b89322560d", "prediction": 1, "confidence": 0.5819, "latency_ms": 2.17}
{"timestamp": "2026-12-19T18:32:05.267+00:00", "request_id": "94035eb31562", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": 77.575, "confidence": 5.663, "latency_ms": 2.254}
{"timestamp": "2026-12-19T18:32:05.271+00:00", "request_id": "22d573d0dbb4", "endpoint": "/predict/cancel-risk", "model_version": "c4b89322560d", "prediction": 0, "confidence": 0.8875, "latency_ms": 2.198}
{"timestamp": "2026-12-19T18:32:05.274+00:00", "request_id": "73f542510f1c", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": 43.773, "confidence": 4.2977, "latency_ms": 2.345}
{"timestamp": "2026-12-19T18:32:05.277+00:00", "request_id": "00f0de10d02a", "endpoint": "/predict/cancel-risk", "model_version": "c4b89322560d", "prediction": 0, "confidence": 0.9821, "latency_ms": 2.22}
{"timestamp": "2026-12-19T18:32:05.279+00:00", "request_id": "985962fa71e8", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": null, "confidence": null, "latency_ms": 0.443, "status_code": 422}
{"timestamp": "2026-12-19T18:32:08.573+00:00", "request_id": "04930422f9c5", "endpoint": "/support/ask", "model_version": "7ae557604adf", "prediction": "answered", "confidence": 0.3091, "latency_ms": 3292.672}
{"timestamp": "2026-12-19T18:32:09.783+00:00", "request_id": "f521761d1074", "endpoint": "/support/ask", "model_version": "7ae557604adf", "prediction": "answered", "confidence": 0.6725, "latency_ms": 1208.279}
{"timestamp": "2026-12-19T18:32:11.668+00:00", "request_id": "885f6af9c33e", "endpoint": "/support/ask", "model_version": "7ae557604adf", "prediction": "answered", "confidence": 0.4683, "latency_ms": 1883.56}
{"timestamp": "2026-12-19T18:32:13.413+00:00", "request_id": "0ef4f8a0b1a0", "endpoint": "/support/ask", "model_version": "7ae557604adf", "prediction": "answered", "confidence": 0.4531, "latency_ms": 1743.301}
{"timestamp": "2026-12-19T18:32:15.095+00:00", "request_id": "d373bdde1706", "endpoint": "/support/ask", "model_version": "7ae557604adf", "prediction": "answered", "confidence": 0.3509, "latency_ms": 1680.451}
```
<!-- /AUTO:monitoring -->
