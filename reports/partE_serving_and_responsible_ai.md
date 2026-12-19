# Part E: Serving, MLOps, monitoring and responsible AI

Run from the repository root, after Parts A–D (the support endpoint needs the Chroma index from `scripts/partD_build_index.py`). Command outputs are pasted into `docs/verification_log.md`.

```
PYTHONPATH=. python tests/api_checks.py
PYTHONPATH=. python -m mlops.pipeline_gates
PYTHONPATH=. python -m mlops.pipeline_gates --constant-column distance_km     # deliberate failure, exit 1
PYTHONPATH=. python scripts/partE_monitoring.py
PYTHONPATH=. python scripts/partE_drift.py
PYTHONPATH=. python scripts/partE_responsible_ai.py
PYTHONPATH=. python scripts/partE_verify.py                                    # re-pastes checks, gates and Docker evidence
```

## 1. API

`app/main.py` is a FastAPI application that loads both pipelines, the threshold file and the model metadata once, at start-up, in its lifespan handler.

| Endpoint | Returns |
|---|---|
| `GET /` | welcome message pointing to the interactive endpoint list at `/docs` |
| `GET /health` | `{"status": "ok"}` |
| `GET /info` | model names, versions (SHA-256 of each `.joblib`, first 12 characters), raw inputs and the 18 features, threshold, oversight bands, assistant models |
| `POST /predict/eta` | `eta_minutes`, `model_version` |
| `POST /predict/cancel-risk` | `cancel_probability`, `flag` (probability ≥ saved threshold), `threshold`, `model_version` |
| `POST /support/ask` | `answer`, `refused`, `sources`, `guardrails`: input guard (injection check, moderation), then retrieval and the similarity-threshold guard, then generation and the output guard |

**Request validation.** Pydantic models enforce:

- `items` ≥ 1, and `order_value_inr` and `distance_km` > 0;
- `rider_load` is a non-negative integer;
- `weather`, `payment_mode` and `city` are restricted to their known values;
- `promo_used` is 0 or 1;
- a question has 1 to 1,000 characters.

**No training-serving skew.** The endpoints pass the validated raw fields to the loaded pipeline, whose first step is `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`: the same function and the same training-set restaurant counts as in Part B. `tests/api_checks.py` checks three things:

- the first step of both saved pipelines;
- every endpoint;
- the 422 case and the refused injection.

It also shows that, for five complete test rows, the API and the offline pipeline give identical ETA and probability. The printed difference is 0.0, inside the required 1e-9.

## 2. Packaging

- **Dependencies.** `requirements.txt` pins every package the code imports. torch is installed from the CPU wheel index, so the image does not pull in CUDA.
- **Dockerfile.** It:
  - starts from `python:3.12-slim` with `WORKDIR /app`;
  - copies and installs `requirements.txt` before copying the code, so the dependency layer is cached;
  - starts Uvicorn on `0.0.0.0:8000`.
- **Build context.** `.dockerignore` keeps the virtual environment, caches, the Chroma store, logs and git history out of it.
- **Inside the container.** The image has the models and data but neither the Chroma store nor the downloaded language models, so `/support/ask` there returns the refusal string with `refused` true. The build, run and `/health` evidence is in the verification log.

## 3. Release gates

`mlops/pipeline_gates.py` runs three gates and exits with status 1 if any check fails.

- **Data gate** on `data/train.csv`, passed through the saved pipeline's own feature and imputation steps:
  - no missing values after imputation;
  - exactly 18 engineered features and the expected number of encoded columns;
  - a binary `cancelled` target;
  - no constant feature;
  - a minority-class share of at least 5%.
- **Model gate:**
  - ETA test RMSE at least 30% below the training-mean baseline;
  - cancel-risk PR-AUC at least twice the positive rate;
  - no NaN probability.
- **Output gate:**
  - labels only 0 or 1;
  - every ETA positive.

The verification log shows a passing run and a failing run. The failing run uses `--constant-column distance_km`, which makes the column constant in an in-memory copy of the training data; the gate names the reason and exits with status 1.

The 5% minority-share threshold is a parameter (`--min-minority`, default `MIN_MINORITY = 0.05`) because, for an event that is rare by nature (fraud, or a safety incident at 1%), a fixed 5% floor would block every honest release, so the team lowers it to that event's known base rate instead of oversampling the data to pass the gate.

## 4. Structured logging and monitoring

**What each log line holds.** Every prediction request appends one JSON line to `logs/predictions.jsonl` (gitignored) with:

- timestamp;
- a random `request_id`;
- endpoint;
- model version;
- prediction;
- a confidence value;
- latency in milliseconds.

**Confidence value by endpoint:**

- cancel risk: max(p, 1 − p);
- ETA: the validation RMSE of the order's distance band, an error bar in minutes;
- support: the top retrieval similarity.

A rejected or failed request (status 400 or above) also writes one line with the same fields: its prediction and confidence are null and a `status_code` field is added, so the log has exactly one line per request.

No request body, customer or order identifier, question text or key is written; the `request_id` is random and links to nothing.

**Metrics.** `mlops/monitoring.py` keeps:

- a counter of predictions and errors (responses with status 400 or above on the prediction and support endpoints);
- a gauge, the share flagged among the last 100 cancel-risk predictions;
- the latency distribution.

The run below sent 200 prediction requests (alternating ETA and cancel risk on 100 complete test rows), one invalid request and five support questions. The support latency is reported separately because the local language model dominates it.

<!-- AUTO:monitoring -->
**Latency in milliseconds, measured inside the service** (from the request reaching the endpoint to the response)

| requests | p50 | p95 | p99 |
|---|---|---|---|
| 200 prediction requests (100 ETA + 100 cancel-risk) | 2.479 | 2.736 | 2.938 |
| 5 support questions (local LLM) | 1,635.212 | 2,100.056 | 2,187.255 |

Why P99 rather than the mean: the slowest 1% of requests are the ones customers notice and every frequent user meets several times a day, so a healthy-looking average can hide a tail that times out the checkout.

**Metrics after the run**

| total_predictions | total_errors | flagged_share_last_100_cancel_risk |
|---|---|---|
| 205 | 1 | 0.18 |
<!-- /AUTO:monitoring -->

## 5. Drift detection

<!-- AUTO:drift -->
Reference: `data/train.csv` (9,568 rows; weather missing in 193). Missing numeric values are ignored. PSI uses 10 bins whose edges are the reference deciles, duplicate edges dropped (the `bins` column is the number actually used) and the outer edges left open so values beyond the training range are still counted; 1e-4 replaces an empty bin's share. Flags: PSI < 0.1 no drift, 0.1–0.2 monitor, > 0.2 significant drift. Shifted copy: `distance_km` + 4 and 414 randomly chosen rows (seed 42) of the other weather values, missing included, relabelled `heavy_rain`, taking it from 184 to 598 of 2,392 rows (25%).

**(a) data/test.csv**

| input | model_feature | bins | ks_statistic | ks_p_value | psi | flag |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.008 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.003 | no drift |
| rider_load | yes | 5 | 0.0048 | 1 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.008 | 0.9996 | 0 | no drift |
| weather (4 categories incl. missing) | yes | 4 | n/a (categorical) | n/a | 0.0007 | no drift |

**(b) shifted test (distance + 4 km, heavy_rain 25%)**

| input | model_feature | bins | ks_statistic | ks_p_value | psi | flag |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.008 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.6178 | 0 | 4.8945 | significant drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.003 | no drift |
| rider_load | yes | 5 | 0.0048 | 1 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.008 | 0.9996 | 0 | no drift |
| weather (4 categories incl. missing) | yes | 4 | n/a (categorical) | n/a | 0.2326 | significant drift |
<!-- /AUTO:drift -->

**Reading the tables.**

- **Unshifted test set.** It shows no drift on any input: every PSI is far below 0.1 and no KS test is significant, as expected for a random split.
- **Shifted copy.** `distance_km` drifts massively, and weather crosses the 0.2 line because heavy rain rises from about 8% to 25%. The other inputs are unchanged, so their PSI equals the unshifted values.
- **Monitored but not a model feature.** `prep_time_min` is monitored even though no model uses it, because a change in kitchen times would still move real delivery times.

**Retraining rule.** We retrain both models when any model-feature input shows PSI above 0.2 on a week of production requests, or when the weekly ETA RMSE or cancel-risk PR-AUC measured on newly labelled orders is more than 10% worse than the test figure in the model card. A PSI between 0.1 and 0.2 triggers a closer look at that input instead of a retrain, and every retrained model must pass the release gates before it replaces the served one.

## 6. Responsible AI

### 6.1 Fairness of the cancel-risk flag across cities

<!-- AUTO:fairness -->
Cancel-risk model on `data/test.csv` (2,392 orders) at the served threshold **0.13**: flag = 1 when P(cancel) ≥ 0.13. Selection rate = flagged / orders; TPR = flagged cancellations / cancellations (with its binomial standard error, sqrt(TPR(1 − TPR) / cancellations)); FPR = flagged non-cancellations / non-cancellations; precision = cancellations among flagged. `train_cancellation_rate` is the city's cancellation rate in `data/train.csv`, which the model's city coefficient learned.

**By city**

| city | orders | cancellations | flagged | selection_rate | tpr | tpr_std_error | fpr | precision | train_cancellation_rate |
|---|---|---|---|---|---|---|---|---|---|
| all | 2,392 | 157 | 326 | 0.1363 | 0.5159 | 0.0399 | 0.1096 | 0.2485 | 0.0654 |
| Bengaluru | 518 | 33 | 68 | 0.1313 | 0.3636 | 0.0837 | 0.1155 | 0.1765 | 0.0655 |
| Delhi | 450 | 25 | 46 | 0.1022 | 0.48 | 0.0999 | 0.08 | 0.2609 | 0.0575 |
| Hyderabad | 426 | 29 | 60 | 0.1408 | 0.6552 | 0.0883 | 0.1033 | 0.3167 | 0.0623 |
| Mumbai | 525 | 29 | 96 | 0.1829 | 0.6207 | 0.0901 | 0.1573 | 0.1875 | 0.0788 |
| Pune | 473 | 41 | 56 | 0.1184 | 0.4878 | 0.0781 | 0.0833 | 0.3571 | 0.0612 |

**Fairness measures across the five cities**

| measure | value | rule |
|---|---|---|
| demographic parity difference (max - min selection rate) | 0.0806 | reported |
| equal-opportunity difference (max - min TPR) | 0.2915 | reported |
| that TPR gap (Hyderabad - Bengaluru) in standard errors of the difference | 2.3962 | about 2 or more: unlikely from noise alone, but it is the largest of 10 city pairs |
| selection ratio (min / max selection rate) | 0.559 | FLAGGED (below 0.80) |

**Proxy check: the same rates by payment mode** (cash on delivery may correlate with income)

| payment_mode | orders | cancellations | flagged | selection_rate | tpr | tpr_std_error | fpr | precision |
|---|---|---|---|---|---|---|---|---|
| all | 2,392 | 157 | 326 | 0.1363 | 0.5159 | 0.0399 | 0.1096 | 0.2485 |
| card | 466 | 23 | 47 | 0.1009 | 0.4348 | 0.1034 | 0.0835 | 0.2128 |
| cod | 482 | 63 | 171 | 0.3548 | 0.7302 | 0.0559 | 0.2983 | 0.269 |
| upi | 1,227 | 62 | 97 | 0.0791 | 0.3548 | 0.0608 | 0.0644 | 0.2268 |
| wallet | 217 | 9 | 11 | 0.0507 | 0.3333 | 0.1571 | 0.0385 | 0.2727 |
<!-- /AUTO:fairness -->

**Interpretation.**

- **The measures.** The selection ratio is below 0.80, so the four-fifths rule flags the model: Mumbai's orders are flagged far more often than Delhi's. Recall also differs widely between cities.
- **Read with caution.** Each city has only 25 to 41 test cancellations, so each city's TPR has a standard error of about 0.08 to 0.10. The largest TPR gap is about 2.4 standard errors of the difference, but it is the most extreme of 10 city pairs, so it is weak evidence of a real difference. Every other pair is closer.
- **Why Mumbai is flagged most.** The model has a city term, and Mumbai had the highest cancellation rate in the training data. Its test orders kept that higher probability even though Mumbai's test cancellation rate came out below the overall rate, so Mumbai has the most flags (96) and the second-lowest precision, after Bengaluru. This is a base-rate difference learned from a few hundred training orders per city, not evidence of a structural bias.
- **Payment mode as a proxy.** The proxy table shows a much larger gap than city: cash-on-delivery orders are flagged at several times the rate of UPI or wallet orders. That gap tracks a real difference in cancellation rates, but it is the dimension most likely to stand in for income.

**Mitigation and its trade-off.**

- **What we do.** Keep one model and one threshold, and restrict the flag to supportive actions only: a confirmation message or a helpful call, never a restriction on payment or service. Repeat the fairness table every quarter at the served threshold.
- **The trade-off.** It costs no accuracy and no money, but it relies on the policy being followed rather than on a technical guarantee. If the gap persists over two quarters, the next step is per-city thresholds that equalise selection rates.
- **Why not per-city thresholds now.** They would close the measured gap, but they would raise the expected cost in the cities whose threshold moves away from the cost optimum, and they would be fitted to very few positives per city.

### 6.2 Privacy

<!-- AUTO:privacy -->
38 columns and keys of the six generated CSV files and two generated JSON files (asserted against the files on disk), plus the files later parts derive from them.

| file | column or key | class | reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | unique per order and, in a real system, looked up to one customer's account |
| orders.csv | customer_id | direct identifier | points to one customer account on its own |
| orders.csv | restaurant_id | quasi-identifier | with order_ts and city it narrows down where and when one person ate |
| orders.csv | order_ts | quasi-identifier | exact time; with city and value it can single out an order |
| orders.csv | city | quasi-identifier | coarse location; identifying only in combination |
| orders.csv | items | non-identifying | basket size shared by many orders |
| orders.csv | order_value_inr | quasi-identifier | exact amount; matches a payment record when combined with time |
| orders.csv | distance_km | quasi-identifier | distance from the restaurant hints at the delivery address |
| orders.csv | prep_time_min | non-identifying | kitchen attribute, says nothing about the customer |
| orders.csv | rider_load | non-identifying | operational load of the rider fleet |
| orders.csv | weather | non-identifying | public condition shared by everyone in the city |
| orders.csv | payment_mode | non-identifying | four values shared by many customers (a fairness proxy, not an identifier) |
| orders.csv | promo_used | non-identifying | binary flag shared by many orders |
| orders.csv | delivery_time_min | non-identifying | outcome of the delivery, not of the person |
| orders.csv | cancelled | non-identifying | outcome flag; does not point to anyone |
| orders.csv | refund_issued | non-identifying | outcome flag; does not point to anyone |
| customers.csv | customer_id | direct identifier | points to one customer account on its own |
| customers.csv | city | quasi-identifier | coarse location; identifying only in combination |
| customers.csv | monthly_orders | quasi-identifier | behavioural profile; with the other shares it can be a fingerprint |
| customers.csv | avg_order_value_inr | quasi-identifier | spending profile; identifying in combination |
| customers.csv | promo_share | quasi-identifier | behavioural profile; identifying in combination |
| customers.csv | late_night_share | quasi-identifier | behavioural habit; identifying in combination |
| restaurants.csv | restaurant_id | non-identifying | attribute of a business, not of a person |
| restaurants.csv | cuisine | non-identifying | attribute of a business, not of a person |
| restaurants.csv | rating | non-identifying | attribute of a business, not of a person |
| restaurants.csv | avg_prep_min | non-identifying | attribute of a business, not of a person |
| restaurants.csv | price_tier | non-identifying | attribute of a business, not of a person |
| interactions.csv | user_id | direct identifier | points to one user account on its own |
| interactions.csv | restaurant_id | quasi-identifier | a user's set of restaurants is a taste fingerprint |
| interactions.csv | rating | quasi-identifier | rating histories re-identify people when matched to public reviews |
| tickets.csv | ticket_id | direct identifier | in a real system each ticket is tied to the account that raised it |
| tickets.csv | text | quasi-identifier | free text can contain a name, phone, address or order number |
| tickets.csv | category | non-identifying | one of six labels |
| anomaly_truth.csv | order_id | direct identifier | same order_id as orders.csv |
| help_center.json | doc_id | non-identifying | policy document id |
| help_center.json | text | non-identifying | public policy text |
| golden_set.json | question | non-identifying | evaluation question written for the corpus |
| golden_set.json | expected_doc_id | non-identifying | policy document id |
| train.csv, test.csv, train_imputed.csv, test_imputed.csv | the 16 orders.csv columns | as in orders.csv | Part A copies of orders.csv rows |
| train.csv, test.csv, train_imputed.csv, test_imputed.csv | is_value_outlier | non-identifying | Part A audit flag on the order value |
| oos_questions.json (Part D) | question, type | non-identifying | hand-written out-of-scope test questions |
<!-- /AUTO:privacy -->

**Definitions.**

- **Pseudonymisation** replaces identifiers with tokens that can be linked back to the person with a separately held key, so the data is still personal data.
- **Anonymisation** removes the link to the person irreversibly, so that no one, including the data holder, can re-identify them.

**Decision: prediction logs store no identifiers at all, not even pseudonymised ones.**

- Monitoring and drift detection need only predictions, confidence, versions and latency, so a customer or order token would add re-identification risk (through joins with timestamps and amounts) without serving any purpose.
- Each line carries a random `request_id` for debugging. It is generated per request and links to nothing.
- Support questions are not logged because their free text may contain personal data.
- The output guard masks emails, phone numbers and card numbers in every assistant answer.

### 6.3 Documentation

- `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md`: intended and out-of-scope use, training data, test metrics overall and by city and distance band, limitations, and ethical considerations.
- `docs/decisions.md`: five decision records (context, decision, consequence) and a risk register with likelihood, impact, mitigation and owner.

### 6.4 Human oversight

<!-- AUTO:oversight -->
Cut-offs from the Part B Stage 2 out-of-fold cost sweep on the training set (`models/cancel_threshold.json`: confirm at 0.13, call at 0.31; costs INR 15 per message and INR 40 per call). Volumes and rates are from the 2,392 test orders.

| band | probability range | action | orders per 1,000 | cancellation rate in band | cost per action (INR) | action cost per 1,000 orders (INR) |
|---|---|---|---|---|---|---|
| low | p < 0.13 | no action | 863.71 | 0.04 | 0 | 0 |
| medium | 0.13 ≤ p < 0.31 | proactive confirmation message | 101.59 | 0.17 | 15 | 1,523.83 |
| high | p ≥ 0.31 | human support call | 34.7 | 0.47 | 40 | 1,387.96 |
| total |  |  | 1,000 | 0.07 |  | 2,911.79 |

Cost implication: the two action bands cost INR 2,912 per 1,000 orders, INR 867 more than sending only the confirmation message to every flagged order (INR 2,044); the extra goes to the high band, where 47% of orders cancel. The low band still holds 31.8 cancellations per 1,000 orders that no action reaches (INR 3,813 at INR 120 each).
<!-- /AUTO:oversight -->

**What each band means.**

- **Low band.** Most orders need nothing.
- **Medium band.** About one order in ten gets an automated message, which the customer can simply confirm.
- **High band.** Only the riskiest few per hundred, where close to half really cancel, reach a person.

Human time therefore goes where it is most likely to save an order. No band takes an automatic action against the customer.
