# Decision records and risk register

The main design decisions behind the served system, each with its context, the decision and the consequence that was accepted. The full working log has 47 entries and is kept locally; these are the records that shape what is deployed.

## DR-1: Exclude `prep_time_min` and keep `rider_load`

- **Context.** The ETA is shown when the order is placed. `prep_time_min` is the kitchen's actual preparation time for that order, known only once the food is ready. `rider_load`, the number of orders already assigned to the rider, is known at order time.
- **Decision.**
  - Both models exclude `prep_time_min` and use the restaurant's average prep time instead.
  - `rider_load` is kept.
  - The serving schema follows the same list: the API does not accept `prep_time_min`.
- **Consequence.**
  - Some accuracy is given up in exchange for an estimate that can actually be computed in production.
  - `prep_time_min` is still monitored for drift as a data input, marked "not a model feature".

## DR-2: Choose the cancel-risk threshold by business cost, not at 0.5

- **Context.**
  - Only about 6.5% of orders cancel.
  - At the default 0.5 cut the model catches few cancellations.
  - A missed cancellation (assumed INR 120) costs far more than a confirmation message (INR 15).
- **Decision.**
  - The threshold is the one with the lowest out-of-fold cost on the training set: 0.13.
  - A second sweep, with the false-positive cost set to a human call (INR 40), gives the call cut-off of 0.31.
  - Both are saved in `models/cancel_threshold.json` and read by the API.
  - The test set was not used to choose them.
- **Consequence.**
  - About one order in seven is flagged, and roughly half of the cancellations are caught.
  - Cost per 1,000 test orders falls by about INR 1,800 compared with 0.5.
  - The threshold depends on assumed costs and on the training base rate, so it must be re-derived when either changes.

## DR-3: Embed `build_features` and the restaurant counts inside each saved pipeline

- **Context.** Training and serving code that compute features separately drift apart silently (training-serving skew). The restaurant frequency counts must come from the training set, never from request data.
- **Decision.**
  - Each saved pipeline starts with `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`.
  - The API passes the raw request fields to the loaded pipeline and computes nothing itself.
- **Consequence.**
  - `tests/api_checks.py` shows API and offline predictions identical; the difference printed is 0.0.
  - Changing a feature means retraining and re-saving both pipelines, and the model version (SHA-256 of the file) then changes automatically.

## DR-4: Store no identifiers in prediction logs

- **Context.** Monitoring needs predictions, confidence, versions and latency, not identities. A pseudonymised id would still be personal data and would add a re-identification risk.
- **Decision.** Each log line holds:
  - timestamp;
  - a random request id;
  - endpoint;
  - model version;
  - prediction;
  - confidence;
  - latency.

  It holds no request body, no customer, order or user id, and no support question text.
- **Consequence.**
  - Individual predictions cannot be joined back to outcomes for per-customer analysis.
  - Model performance is therefore re-measured on new labelled batches rather than from the logs.

## DR-5: Serve the logistic regression, keep the neural network as a challenger

- **Context.** The MLP challenger (Part B Stage 3) had a lower test PR-AUC (0.323 against 0.345) and a higher cost per 1,000 orders.
- **Decision.** Serve the logistic regression. The MLP stays a reported challenger and is not loaded by the API.
- **Consequence.**
  - The served model is simpler to explain: its coefficients can be read directly.
  - The image needs torch only because of the support assistant.

## Risk register

| # | Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|---|
| R1 | Input drift (longer distances, more heavy rain) makes ETAs too optimistic | medium | high | PSI and KS checks against the training data; retraining rule in the Part E report | ML engineer |
| R2 | Cancel flag used to penalise customers (for example refusing cash on delivery) | low | high | Model card restricts use to supportive actions; oversight policy names the allowed actions | Product owner |
| R3 | Selection rate differs across cities (ratio below 0.80) | measured | medium | Quarterly fairness table at the served threshold; review if a gap persists over two quarters | ML engineer |
| R4 | Support assistant answers outside policy or leaks data | low | high | Input guard, similarity threshold, grounded prompt, output guard (PII masking, link filter) | Support lead |
| R5 | A broken model or data file is released | low | high | Release gates block the release with a non-zero exit code | ML engineer |
| R6 | Tail latency degrades the checkout experience | medium | medium | P50/P95/P99 tracked; the assistant's LLM latency is kept off the prediction path | Platform engineer |
| R7 | Assumed costs (INR 120 / 15 / 40) differ from the real ones | high | medium | Re-run the Part B cost sweep when real costs are known; threshold and bands are read from one file | Product owner |
