# Model card: cancellation risk

| | |
|---|---|
| Artefact | `models/cancel_pipeline.joblib`, version = first 12 characters of its SHA-256; threshold and bands in `models/cancel_threshold.json` |
| Model | Logistic regression on the leak-free features, chosen by mean stratified 5-fold CV PR-AUC among five imbalance approaches (Part B Stage 2) |
| Threshold | 0.13, the lowest out-of-fold business cost on the training set (missed cancellation INR 120, confirmation message INR 15) |
| Served at | `POST /predict/cancel-risk` → `cancel_probability`, `flag`, `threshold`, `model_version` |

## Intended use

- Decide which orders get a **supportive** intervention before they cancel, following the Part E oversight policy:
  - no action below 0.13;
  - an automated confirmation message from 0.13;
  - a human support call from 0.31.
- **Out of scope, and not to be built on this model:**
  - refusing cash on delivery to flagged customers;
  - charging them more;
  - lowering their priority;
  - any other action that penalises the customer.

## Training data

- **Source.** `data/train.csv`: 9,568 synthetic orders, 626 of them cancelled (6.5%).
- **Same pipeline as the ETA model.** It has the same 18 features and the same `build_features` first step.
- **Excluded inputs.** `refund_issued` is excluded because it is recorded after a cancellation and would leak the label (Part B Stage 2 leakage demonstration). `prep_time_min` is excluded because it is not known at order time.

## Metrics

- **Headline.** The no-skill PR-AUC equals the cancellation rate. The model reaches about five times that.
- **At the threshold** it flags about one order in seven and catches about half of the cancellations.

<!-- AUTO:metrics -->
Test set, 2,392 orders, threshold 0.13. PR-AUC no-skill level = cancellation rate (0.0656).

**By city**

| city | orders | cancellations | pr_auc | roc_auc | recall | precision | flagged_share |
|---|---|---|---|---|---|---|---|
| all | 2,392 | 157 | 0.3447 | 0.8086 | 0.5159 | 0.2485 | 0.1363 |
| Bengaluru | 518 | 33 | 0.2363 | 0.7873 | 0.3636 | 0.1765 | 0.1313 |
| Delhi | 450 | 25 | 0.4116 | 0.8183 | 0.48 | 0.2609 | 0.1022 |
| Hyderabad | 426 | 29 | 0.4393 | 0.8604 | 0.6552 | 0.3167 | 0.1408 |
| Mumbai | 525 | 29 | 0.3102 | 0.7932 | 0.6207 | 0.1875 | 0.1829 |
| Pune | 473 | 41 | 0.4534 | 0.8073 | 0.4878 | 0.3571 | 0.1184 |

**By distance band** (unknown = distance missing)

| distance_band | orders | cancellations | pr_auc | roc_auc | recall | precision | flagged_share |
|---|---|---|---|---|---|---|---|
| all | 2,392 | 157 | 0.3447 | 0.8086 | 0.5159 | 0.2485 | 0.1363 |
| long | 330 | 60 | 0.5282 | 0.7627 | 0.7167 | 0.2792 | 0.4667 |
| medium | 1,021 | 61 | 0.2528 | 0.7566 | 0.3934 | 0.2222 | 0.1058 |
| short | 950 | 30 | 0.1964 | 0.7995 | 0.4333 | 0.2241 | 0.0611 |
| unknown | 91 | 6 | 0.2429 | 0.8255 | 0.1667 | 0.1667 | 0.0659 |
<!-- /AUTO:metrics -->

## Limitations

- **Small numbers per segment.** Each city has only 25 to 41 test cancellations, so per-city recall moves by 3 to 4 points per order. Its standard error is about 0.08 to 0.10.
- **City effect.** The city coefficient carries each city's training cancellation rate. When a city's rate changes, as Mumbai's did between the training and test sets, that city is over- or under-flagged until the model is retrained.
- **Probabilities assume the training base rate** of about 6.5%. A large change in the real cancellation rate makes the threshold and bands stale, so they must be re-derived from a new cost sweep.
- **Assumed costs.** The INR costs are assumptions. Different real costs move the threshold.

## Ethical considerations

- **Fairness.** At the served threshold the selection ratio across cities is below the four-fifths line (Part E report, fairness section). The cause and the chosen mitigation are explained there: actions stay supportive only, and fairness is monitored.
- **Proxy risk.** `payment_mode = cod` is among the strongest drivers of risk (third by mean |SHAP| in Part B). Cash-on-delivery orders are flagged at several times the rate of UPI orders (Part E proxy table), and cash on delivery can correlate with income. Because a flag only triggers a confirmation or a helpful call, being flagged costs the customer little. Turning the flag into a restriction would turn this proxy into discrimination, which is why that use is out of scope.
- **Human oversight.** No automated decision is final. The high band goes to a person, and the confirmation message lets the customer simply confirm.
- **Personal data.** No personal identifier is an input. Each log line stores only the timestamp, a random request id, the endpoint, the model version, the flag (as the prediction), the confidence max(p, 1 − p) and the latency.
