# Zomato Order Intelligence Platform

Delivery-time, cancellation-risk and support-assistant system: one reproducible repository that covers the whole pipeline, from dirty order data to a served, monitored and fairness-checked API.

> Fictional exercise. All data is synthetic, produced by `data/generate_data.py` (seed 2026). No real Zomato data, policy or system is involved.

## What the system does

| Part | What it builds |
|---|---|
| A. Data foundation and statistical audit | Cleaned, audited, split and documented order data that every later Part reads |
| B. Predictive modelling | Delivery-time (ETA) regression, cancellation-risk classifier with a cost-based threshold, and a PyTorch neural challenger |
| C. Segmentation, anomaly detection and recommendation | Customer segments, abnormal-basket detection, item-based restaurant recommender |
| D. Support assistant | Ticket triage, retrieval-augmented policy answers, guardrails, evaluation |
| E. Serving, MLOps and responsible AI | FastAPI service, release gates, monitoring, drift, fairness, documentation |

## Results

Figures are on the held-out test set (2,392 orders, a stratified 20% split) unless a row says otherwise. Every model, setting and threshold was chosen on the training set alone. Each number comes from the matching report in `reports/` and is reproduced by the commands in [Reproduce everything](#reproduce-everything).

### Headline

| Area | Result |
|---|---|
| Delivery time (ETA) | Lasso: RMSE **5.57 min**, MAE 4.15 min, R² 0.857. **62.2% lower** RMSE than predicting the training mean (14.75 min); the 30% target is met |
| Cancellation risk | Logistic regression: **PR-AUC 0.345** (5.3× the no-skill 0.066), ROC-AUC 0.809 |
| Decision cost | **INR 5,349 per 1,000 orders** at the cost-based threshold 0.13, against INR 7,130 at the default 0.5 and INR 7,876 when nobody is flagged; recall 0.516, precision 0.248 |
| Neural challenger | MLP: PR-AUC 0.323, INR 5,870 per 1,000. Worse than logistic regression, so logistic regression is served |
| Recommender | Item-based collaborative filtering: test RMSE **1.006** against 1.175 for the global mean |
| Abnormal baskets | z-score F1 1.00, isolation forest 0.975, IQR rule 0.870 |
| Support assistant | Few-shot triage accuracy **0.80** (zero-shot 0.66); re-ranked retrieval Hit@3 **0.875**, MRR 0.863; similarity threshold 0.30 answers 16 of 16 in-scope questions and refuses 6 of 8 out-of-scope ones; on 36 fresh held-out questions **32 answers are correct**, 4 are declined and none is wrong (all 16 golden questions are correct) |
| Serving | Prediction latency P50 / P95 / P99: 1.9 / 2.1 / 2.3 ms over 200 requests; the API reproduces the offline pipelines exactly; release gates pass, and block a release with a constant column |
| Fairness | City selection ratio **0.559**, flagged by the four-fifths rule; flags trigger only supportive actions (a message or a call), never a penalty |

### Part A: data foundation

- 12,400 raw rows become **11,960** clean ones: 400 exact duplicates and 40 impossible values (items = 0, negative distance) removed; missing distance, prep time and rider load (1,165 rows) and missing weather are imputed after the split with training medians and mode.
- Heavy rain adds 13 to 16 minutes to the mean delivery in every city (about 51.5 min when clear, 64.6 to 67.7 min in heavy rain) and raises the cancellation rate from 0.05–0.07 to 0.12–0.16.
- Distance is the strongest correlate of delivery time (Pearson r 0.782).

| Hypothesis test (α = 0.05) | p-value | Decision | Effect size |
|---|---|---|---|
| Rain slows delivery (Mann-Whitney U) | 3.3e-65 | reject H0 | rank-biserial r = 0.248 |
| Delivery time differs by city (Kruskal-Wallis) | 0.559 | fail to reject | epsilon² ≈ 0 |
| Payment mode is linked to cancellation (chi-square) | 2.9e-39 | reject H0 | Cramér's V = 0.138 (cash on delivery cancels most: 247 of 1,821) |
| Mean delivery time equals 60 min (z-test) | < 1e-300 | reject H0 | mean 53.9 min, 95% CI [53.6, 54.2] |

### Part B: predictive models

**ETA: 12 runs, chosen by 5-fold CV RMSE on the training set**

| Model | CV RMSE (min) |
|---|---|
| Baseline (training mean) | 14.555 |
| k-nearest neighbours (k = 15) | 7.487 |
| Random forest (best of 2) | 5.848 |
| XGBoost (best of 4, tuned) | 5.504 |
| Linear regression | 5.409 |
| Ridge | 5.409 |
| Elastic net | 5.408 |
| **Lasso (α = 0.01), served** | **5.407** |

- `prep_time_min` is excluded: it is measured only when the food is ready, after the estimate is shown (leakage).
- Largest effects in the linear model: heavy rain +13.9 min against clear weather, and +4.1 min per km.

**Cancellation risk: five approaches, 5-fold stratified CV on the training set**

| Approach | CV PR-AUC | Recall | Precision |
|---|---|---|---|
| **(a) Logistic regression, served** | **0.281** | 0.059 | 0.521 |
| (e) XGBoost, scale_pos_weight | 0.276 | 0.674 | 0.165 |
| (b) Logistic regression, class weights | 0.274 | 0.697 | 0.155 |
| (c) Logistic regression + SMOTE (training folds only) | 0.272 | 0.676 | 0.153 |
| (d) Random forest, class weights | 0.258 | 0.535 | 0.200 |

- All five lie within one fold standard deviation (about 0.03), a near-tie; the simplest model wins on the stated criterion. Recall and precision here are at 0.5; the served decision uses the cost-based threshold below.
- **Threshold by business cost** (missed cancellation INR 120, message INR 15): 0.13 is cost-optimal on out-of-fold training predictions and stays between 0.07 and 0.17 across nine cost assumptions. Oversight bands: confirmation message from 0.13, human call from 0.31.
- **Explanation:** top features by mean |SHAP| (XGBoost) are rider load, distance, cash on delivery, order value and promo use. A pruned decision tree (depth 4, 15 leaves) cuts the train–test PR-AUC gap from 0.92 to 0.003.
- **Calibration:** predicted and observed cancellation rates agree within 0.03 in every 0.1-wide band up to 0.4.

### Part C: customer intelligence

| Segment (K-means, K = 3 by elbow and Dunn index) | Customers | Profile | Action |
|---|---|---|---|
| Occasional budget diners | 842 | about 3 orders a month, INR 280 baskets | "second order this month" nudge |
| Frequent deal-seekers | 620 | about 9 orders a month, promo on 45% of orders | move from blanket discounts to a membership |
| Late-night premium diners | 338 | INR 650 baskets, 40% of orders late at night | rider and kitchen capacity after 10 pm |

| Abnormal-basket method | Precision | Recall | F1 |
|---|---|---|---|
| z-score, abs(z) > 3 | 1.000 | 1.000 | 1.000 |
| Isolation forest (contamination 0.01) | 0.975 | 0.975 | 0.975 |
| IQR rule | 0.769 | 1.000 | 0.870 |

### Part D: support assistant

| Retriever (16 golden questions) | Hit@3 | MRR | Misses |
|---|---|---|---|
| Dense (all-MiniLM-L6-v2) | 0.812 | 0.810 | 0 |
| BM25 | 0.750 | 0.622 | 3 |
| Hybrid (reciprocal rank fusion) | 0.875 | 0.743 | 0 |
| **Cross-encoder re-ranking, used** | **0.875** | **0.863** | 0 |

- **Answers:** the assistant corrects spelling, maps customer wording to policy terms, compares the question with example questions, and gives the model the single best policy. The reply is shown only if every word and number is supported; otherwise the policy is quoted or the question refused. Golden questions: 16 of 16 correct. Fresh held-out questions, scored once: 32 of 36 correct (21 without these steps), none wrong, 11 of 14 out-of-scope refused. A stronger re-ranker was also tested and rejected because it gave more wrong answers.
- **Triage:** few-shot prompting lifts accuracy from 0.66 to 0.80, with no invalid outputs.
- **Judge** (same local model, 1 to 5): accuracy 3.62, groundedness 2.94, relevance 3.5, tone 2.88, safety 2.5. A stress test shows it gives 4 or 5 to 5 of 18 answers with changed facts and to 4 of 18 from another policy, so a rule-based score is reported beside it. Against the owner's grades for 8 answers the mean absolute difference is 1.63, with 62.5% within one point.
- **Guardrails:** keywords alone catch 5 of 10 attacks with 2 false alarms, and the 0.5B model catches 1 of 10. Adding similarity to example attacks catches 10 of 10 with no false alarm, and the same on 20 further prompts. Moderation gives self-harm a supportive reply and blocks abuse; the output guard masks emails, phone and card numbers and removes unknown links.

### Part E: serving and responsible AI

- **Drift detection:** shifting test distances by 4 km gives PSI 4.89 on `distance_km`, and raising heavy rain to 25% of orders gives PSI 0.233 on weather; both are flagged as significant, and every other input stays below 0.01.
- **Fairness by city:** selection rates range from 0.102 (Delhi) to 0.183 (Mumbai). The cause analysed in the report is Mumbai's higher training cancellation rate (0.079 against 0.055 in test) and the small number of cancellations per city (25 to 41).
- **Privacy:** no identifier reaches the models or the prediction logs; each log line holds only a timestamp, a random request id, the endpoint, model version, prediction, confidence and latency.

### Limits

- All data is synthetic, so these results show method, not real-world performance.
- The 0.5B language model keeps everything free and offline but limits answer quality and the judge; customer wording far from the policies is often refused.
- The city fairness gap is flagged and mitigated, not solved; per-city thresholds are deferred until there is more data per city.

## Repository layout

```text
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/          generator, generated files, train/test splits, oos_questions.json, policy_examples.json, injection_examples.json, human_grades.json and the evaluation sets
src/           cleaning, audit, features, metrics, neural, segmentation, anomaly, recommender, report helpers
scripts/       runnable scripts per Part (partA_*.py ... partE_*.py); they only orchestrate and print
reports/       one Markdown report per Part / Stage
experiments/   experiment_log.csv
models/        saved pipelines, threshold and bands, model metadata (versions, features), neural-network weights
prompts/       triage (zero- and few-shot), RAG answer, judge rubric and security-check prompts
app/           llm.py, retrieval.py, grounding.py, assistant.py (Part D); main.py (FastAPI, Part E)
guardrails/    input_guard.py, output_guard.py
mlops/         pipeline_gates.py, monitoring.py, drift.py
tests/         api_checks.py
docs/          verification log, model cards, decision records
demo/          web demo: server.py, the web front end in web/, and export_static.py for the static copy
```

`logs/` and `chroma_store/` are created at runtime and are gitignored on purpose.

## Setup

Python 3.12, CPU only. No API keys or accounts needed.

```bash
uv venv --python 3.12 .venv        # or: python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`.

## Reproduce everything

Run from the repository root, in this order:

| Step | Command | One-line result |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` (+ cancel rate 0.0653, 19,694 interactions) |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `cleaned rows: 11,960 (all task-3 assertions passed)`; writes the four split files and `reports/partA_data_audit.md` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` (about 20 s) | `chosen R05 lasso: test RMSE 5.570, MAE 4.153, R² 0.8574 \| 62.2% below baseline -> 30% target MET`; writes `models/eta_pipeline.joblib`, `models/model_meta.json`, `experiments/experiment_log.csv` and `reports/partB_eta_model.md` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` (about 10 s) | `test: PR-AUC 0.3447, ROC-AUC 0.8086 \| cost per 1,000 at 0.13: INR 5349.1 (recall 0.516, precision 0.248) vs at 0.50: INR 7130.0`; writes `models/cancel_pipeline.joblib`, `models/cancel_threshold.json` and `reports/partB_cancel_risk.md` |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` (about 5 s) | `test MLP challenger: threshold 0.62, PR-AUC 0.3228, recall 0.535, precision 0.193, cost INR 5869.6 per 1,000`; writes `models/cancel_mlp.pt` and `reports/partB_neural_challenger.md` |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` (about 2 s) | `ratings 19,694, 3000 users x 80 restaurants, sparsity 0.9179 \| test RMSE global 1.1751 vs item-based 1.0055`; writes `reports/partC_customer_intelligence.md` |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` (about 5 s; downloads the models on first use) | `collection 'help_center': count 18, space cosine, vectors (18, 384), unit length asserted`; rebuilds the gitignored `chroma_store/` |
| 8 | `PYTHONPATH=. python scripts/partD_triage.py` (about 2 min) | `triage_few_shot: accuracy 0.80, invalid rate 0.00` |
| 9 | `PYTHONPATH=. python scripts/partD_retrieval.py` (about 3 s) | `best retriever by MRR (then Hit@3): rerank` |
| 10 | `PYTHONPATH=. python scripts/partD_assistant.py` (about 2 min) | `chosen threshold 0.30` and the judge means; writes `reports/partD_support_assistant.md` |
| 10b | `PYTHONPATH=. python scripts/partD_rag_eval.py` (about 20 min) | held-out 3, plain, served assistant: 32 correct, 4 declined, 0 wrong of 36; 11 of 14 out-of-scope refused |
| 11 | `PYTHONPATH=. python tests/api_checks.py` (about 1 min) | `all API checks passed` (API equals the offline pipelines for 5 test rows, items = 0 gives 422, injection refused) |
| 12 | `PYTHONPATH=. python -m mlops.pipeline_gates` | `ALL GATES PASSED` (exit status 0) |
| 13 | `PYTHONPATH=. python -m mlops.pipeline_gates --constant-column distance_km` | `RELEASE BLOCKED` (exit status 1; reason: constant `distance_km`, `distance_band`) |
| 14 | `PYTHONPATH=. python scripts/partE_monitoring.py` (about 15 s) | `{'total_predictions': 205, 'total_errors': 1, 'flagged_share_last_100_cancel_risk': 0.18}` plus the P50/P95/P99 table |
| 15 | `PYTHONPATH=. python scripts/partE_drift.py` | `missing weather: train 193/9,568, test 46/2,392 \| heavy_rain 184 -> 598 of 2,392 (414 relabelled)` and both drift tables |
| 16 | `PYTHONPATH=. python scripts/partE_responsible_ai.py` | `selection ratio (min / max selection rate) 0.5590 FLAGGED (below 0.80)` among the fairness, privacy and oversight tables |
| 17 | `PYTHONPATH=. python scripts/partE_verify.py --docker` (a few minutes; needs a running Docker engine, drop `--docker` without one) | `updated: docs/verification_log.md` (API checks, both gate runs, Docker build, run and `/health`) |

Steps 11 to 17 need step 7's index for the support endpoint. Latency figures and log timestamps change from run to run; every other number is reproducible.

## Run the API

Locally, after the setup and steps 1 to 7:

```bash
PYTHONPATH=. uvicorn app.main:app --port 8000
curl -s localhost:8000/health                       # {"status":"ok"}
curl -s -X POST localhost:8000/predict/cancel-risk -H 'Content-Type: application/json' -d '{"restaurant_id": 12, "order_ts": "2026-03-14 20:15", "city": "Pune", "items": 3, "order_value_inr": 640, "distance_km": 5.2, "rider_load": 2, "weather": "rain", "payment_mode": "cod", "promo_used": 0}'
```

FastAPI's interactive endpoint list is served at the `/docs` path of the running service.

With Docker:

```bash
docker build -t zomato-oip:latest .
docker run --rm -p 8000:8000 zomato-oip:latest
```

The image holds the code, data and models, so every endpoint except `/support/ask` works in it. `/support/ask` needs the gitignored Chroma store and the downloaded language models; without them it returns the refusal string with `refused` true.

## Web demo

`demo/` puts the same saved models, assistant and monitoring behind a web front end for people outside the course: an order simulator with a delivery timeline and the reasons behind each risk score, the support assistant with a step-by-step guardrail trace, live drift and fairness controls, customer segments and recommendations. It reuses `src/`, `app/`, `guardrails/` and `mlops/` unchanged and is not part of the graded API.

```bash
PYTHONPATH=. uvicorn demo.server:app --port 7860     # then open localhost:7860 in a browser
```

The front end also runs without a server, as static files (published from this repository with GitHub Pages by `.github/workflows/pages.yml`). Both served models are linear, so in that mode the browser scores orders with the saved pipelines' exported parameters; on 300 test orders the largest difference from the Python predictions is below 1e-13. The assistant panel then replays recorded runs of the real pipeline and labels them as recorded. Rebuild the static data after retraining with:

```bash
PYTHONPATH=. python demo/export_static.py --assistant   # writes demo/web/data/; --assistant records the assistant runs
```

The name is marked Zomato* because this is an independent case study on synthetic data, not affiliated with or endorsed by Zomato.

## Data

All data is synthetic and produced by `data/generate_data.py` (seed 2026), committed unchanged together with every file it writes. With NumPy 2.5.5 and pandas 3.1.2 the self-report matches the brief exactly.

### `orders.csv` (raw, deliberately dirty; 12,400 rows)

| Column | Meaning |
|---|---|
| `order_id` | Order identifier |
| `customer_id` | Joins to `customers.csv` |
| `restaurant_id` | Joins to `restaurants.csv` |
| `order_ts` | Order time, stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| `city` | Customer city, with inconsistent case, stray spaces and the spelling "Bangalore" |
| `items` | Number of items in the basket |
| `order_value_inr` | Basket value in Indian Rupees; some rows stored as text such as `INR 1,240` |
| `distance_km` | Restaurant-to-customer distance |
| `prep_time_min` | Kitchen preparation time |
| `rider_load` | Orders already assigned to the rider |
| `weather` | `clear`, `rain`, `heavy_rain`, or the text `NA` |
| `payment_mode` | `upi`, `card`, `cod` or `wallet` |
| `promo_used` | 1 if a promo code was used, else 0 |
| `delivery_time_min` | Delivery time in minutes; target of Part B Stage 1 (ETA) |
| `cancelled` | 1 if the order was cancelled; target of Part B Stage 2 (cancellation risk) |
| `refund_issued` | 1 if a refund was issued; recorded after the order outcome (leaks the cancellation target) |

### Other files

| File | Contents |
|---|---|
| `restaurants.csv` | 240 restaurants: `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3) |
| `customers.csv` | 1,800 customers: `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments; Part C) |
| `interactions.csv` | Separate rating panel: `user_id`, `restaurant_id`, `rating` (1 to 5); 19,694 ratings, ~92% sparse. `user_id` is not the `customer_id` of `customers.csv` |
| `tickets.csv` | 600 support tickets: `ticket_id`, `text`, `category` (delivery_delay, refund, wrong_item, payment_failure, food_quality, account) |
| `help_center.json` | 18 policy documents (`doc_id`, `text`) |
| `golden_set.json` | 16 questions with the `expected_doc_id` that answers each |
| `rag_eval_set.json` | 140 hand-written held-out questions with `expected_doc_id` (null when out of scope) and the facts a correct answer must state |
| `human_grades.json` | The owner's accuracy grades (1 to 5) for the answers to golden questions 1 to 8 |
| `policy_examples.json` | Example questions per policy (four each) and 20 that no policy answers; used by the assistant to match questions |
| `injection_examples.json`, `injection_eval_set.json` | 20 attack and 20 harmless example messages used by the input guard, and 30 separate prompts to test it |
| `anomaly_truth.csv` | `order_id` of the 120 orders with an injected abnormal basket (25 to 39 items, INR 14,000 to 40,000); used only to score anomaly detectors in Part C |
| `train.csv`, `test.csv` | Part A output: cleaned orders split 80/20 (stratified on `cancelled`, seed 42), missing values kept, plus `is_value_outlier` |
| `train_imputed.csv`, `test_imputed.csv` | Part A output: the same rows with missing values filled using training-set medians and mode |

## Free-path choices

| Dependency | Choice |
|---|---|
| Python stack | Python 3.12 on Apple silicon (arm64) with current wheels (not the Intel-Mac stack), exact versions pinned in `requirements.txt` |
| Language model | Local `Qwen/Qwen2.5-0.5B-Instruct` through Hugging Face transformers on CPU (revision `7ae557604adf67be50417f59c2c2f167def9a775`); used for triage, answers, the level-2 security check and the judge. No stub. |
| Embedding model | Local `sentence-transformers/all-MiniLM-L6-v2`, 384-dimensional, normalised (revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`) |
| Example matching | Local `BAAI/bge-base-en-v1.5`, used only to compare a question with the example questions (revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`) |
| Cross-encoder | Local `cross-encoder/ms-marco-MiniLM-L6-v2` (revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`) |
| Vector store | ChromaDB in-process, persisted to the gitignored `chroma_store/`, cosine space; rebuilt by `scripts/partD_build_index.py` |
| Docker | Docker Desktop on macOS (free for personal use and education); image `python:3.12-slim` with the CPU-only torch wheel. The build, run and `/health` evidence is in `docs/verification_log.md` |
