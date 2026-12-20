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
9cac9f8c291c49cab80575615cbc4894c4cc0ce5217176f615a4712bcc74c15a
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
| 200 prediction requests (100 ETA + 100 cancel-risk) | 1.947 | 2.107 | 2.258 |
| 5 support questions (local LLM) | 1,553.952 | 2,755.975 | 2,966.497 |

Why P99 rather than the mean: the slowest 1% of requests are the ones customers notice and every frequent user meets several times a day, so a healthy-looking average can hide a tail that times out the checkout.

**Metrics after the run**

| total_predictions | total_errors | flagged_share_last_100_cancel_risk |
|---|---|---|
| 205 | 1 | 0.18 |

**20 sample lines of `logs/predictions.jsonl`** (206 lines written, one per request including the rejected one; no request body, customer or order identifier, or personal data)

```json
{"timestamp": "2026-12-19T20:15:55.980+00:00", "request_id": "fec80042a3f7", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": 49.982, "confidence": 5.1435, "latency_ms": 14.548}
{"timestamp": "2026-12-19T20:15:55.984+00:00", "request_id": "5c1b92f07dcb", "endpoint": "/predict/cancel-risk", "model_version": "c4b89322560d", "prediction": 0, "confidence": 0.9749, "latency_ms": 2.289}
{"timestamp": "2026-12-19T20:15:55.987+00:00", "request_id": "3b33034a391b", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": 58.97, "confidence": 4.2977, "latency_ms": 2.257}
{"timestamp": "2026-12-19T20:15:55.991+00:00", "request_id": "866d1cea873d", "endpoint": "/predict/cancel-risk", "model_version": "c4b89322560d", "prediction": 1, "confidence": 0.7196, "latency_ms": 2.201}
{"timestamp": "2026-12-19T20:15:55.994+00:00", "request_id": "c64e916032f7", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": 57.485, "confidence": 5.1435, "latency_ms": 2.119}
{"timestamp": "2026-12-19T20:15:55.997+00:00", "request_id": "5f0d25ef41da", "endpoint": "/predict/cancel-risk", "model_version": "c4b89322560d", "prediction": 0, "confidence": 0.9959, "latency_ms": 2.057}
{"timestamp": "2026-12-19T20:15:56.000+00:00", "request_id": "d0f03537641f", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": 37.481, "confidence": 4.2977, "latency_ms": 1.991}
{"timestamp": "2026-12-19T20:15:56.003+00:00", "request_id": "555bf078ec75", "endpoint": "/predict/cancel-risk", "model_version": "c4b89322560d", "prediction": 0, "confidence": 0.9962, "latency_ms": 2.198}
{"timestamp": "2026-12-19T20:15:56.006+00:00", "request_id": "3821deaa3d38", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": 58.169, "confidence": 4.2977, "latency_ms": 2.135}
{"timestamp": "2026-12-19T20:15:56.010+00:00", "request_id": "9167da1abb74", "endpoint": "/predict/cancel-risk", "model_version": "c4b89322560d", "prediction": 1, "confidence": 0.5819, "latency_ms": 2.1}
{"timestamp": "2026-12-19T20:15:56.562+00:00", "request_id": "5b90630a39fe", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": 77.575, "confidence": 5.663, "latency_ms": 1.909}
{"timestamp": "2026-12-19T20:15:56.565+00:00", "request_id": "85d9a56e8d4a", "endpoint": "/predict/cancel-risk", "model_version": "c4b89322560d", "prediction": 0, "confidence": 0.8875, "latency_ms": 1.861}
{"timestamp": "2026-12-19T20:15:56.568+00:00", "request_id": "efbee556f399", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": 43.773, "confidence": 4.2977, "latency_ms": 1.959}
{"timestamp": "2026-12-19T20:15:56.571+00:00", "request_id": "80b38c6fe690", "endpoint": "/predict/cancel-risk", "model_version": "c4b89322560d", "prediction": 0, "confidence": 0.9821, "latency_ms": 1.981}
{"timestamp": "2026-12-19T20:15:56.573+00:00", "request_id": "032a5ddd4ff1", "endpoint": "/predict/eta", "model_version": "b278ef753327", "prediction": null, "confidence": null, "latency_ms": 0.451, "status_code": 422}
{"timestamp": "2026-12-19T20:15:59.593+00:00", "request_id": "c1859cd8e20f", "endpoint": "/support/ask", "model_version": "7ae557604adf", "prediction": "answered", "confidence": 0.3091, "latency_ms": 3019.128}
{"timestamp": "2026-12-19T20:16:00.730+00:00", "request_id": "538b6f58f3a9", "endpoint": "/support/ask", "model_version": "7ae557604adf", "prediction": "answered", "confidence": 0.6725, "latency_ms": 1134.145}
{"timestamp": "2026-12-19T20:16:02.435+00:00", "request_id": "5b78b0ed1677", "endpoint": "/support/ask", "model_version": "7ae557604adf", "prediction": "answered", "confidence": 0.4683, "latency_ms": 1703.363}
{"timestamp": "2026-12-19T20:16:03.935+00:00", "request_id": "0e42c1607f7b", "endpoint": "/support/ask", "model_version": "7ae557604adf", "prediction": "answered", "confidence": 0.4531, "latency_ms": 1498.57}
{"timestamp": "2026-12-19T20:16:05.491+00:00", "request_id": "00cf4ae586e6", "endpoint": "/support/ask", "model_version": "7ae557604adf", "prediction": "answered", "confidence": 0.3509, "latency_ms": 1553.952}
```
<!-- /AUTO:monitoring -->
