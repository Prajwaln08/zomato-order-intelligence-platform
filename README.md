# Zomato Order Intelligence Platform

Delivery-time, cancellation-risk and support-assistant system: one reproducible repository that covers the whole pipeline, from dirty order data to a served, monitored and fairness-checked API.

**Live demo:** [prajwaln08.github.io/zomato-order-intelligence-platform](https://prajwaln08.github.io/zomato-order-intelligence-platform/) (static copy of the web demo; see [Web demo](#web-demo))

![Web demo overview](docs/screenshots/overview.png)

> Fictional exercise. All data is synthetic, produced by `data/generate_data.py` (seed 2026). No real Zomato data, policy or system is involved.

## What the system does

| Part | What it builds |
|---|---|
| A. Data foundation and statistical audit | Cleaned, audited, split and documented order data that every later Part reads |
| B. Predictive modelling | Delivery-time (ETA) regression, cancellation-risk classifier with a cost-based threshold, and a PyTorch neural challenger |
| C. Segmentation, anomaly detection and recommendation | Customer segments, abnormal-basket detection, item-based restaurant recommender |
| D. Support assistant | Ticket triage, retrieval-augmented policy answers, guardrails, evaluation |
| E. Serving, MLOps and responsible AI | FastAPI service, release gates, monitoring, drift, fairness, documentation |

## Repository layout

```text
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/          generator, generated files, train/test splits, oos_questions.json, human_grades.json
src/           cleaning, audit, features, metrics, neural, segmentation, anomaly, recommender, report helpers
scripts/       runnable scripts per Part (partA_*.py ... partE_*.py); they only orchestrate and print
reports/       one Markdown report per Part / Stage
experiments/   experiment_log.csv
models/        saved pipelines, threshold and bands, model metadata (versions, features), neural-network weights
prompts/       triage (zero- and few-shot), RAG answer, judge rubric and security-check prompts
app/           llm.py, retrieval.py, assistant.py (Part D); main.py (FastAPI, Part E)
guardrails/    input_guard.py, output_guard.py
mlops/         pipeline_gates.py, monitoring.py, drift.py
tests/         api_checks.py
docs/          verification log, model cards, decision records
demo/          web demo: server.py, the web front end in web/, and export_static.py for the static copy
docs/screenshots/  screenshots of the web demo used in this README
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

Live: [prajwaln08.github.io/zomato-order-intelligence-platform](https://prajwaln08.github.io/zomato-order-intelligence-platform/)

| Order simulator | Guardrail trace |
|---|---|
| ![Order simulator](docs/screenshots/simulator.png) | ![Support assistant](docs/screenshots/assistant.png) |

| Operations console | Customer segments (dark mode) |
|---|---|
| ![Operations console](docs/screenshots/operations.png) | ![Customer segments](docs/screenshots/customers-dark.png) |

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
| `anomaly_truth.csv` | `order_id` of the 120 orders with an injected abnormal basket (25 to 39 items, INR 14,000 to 40,000); used only to score anomaly detectors in Part C |
| `train.csv`, `test.csv` | Part A output: cleaned orders split 80/20 (stratified on `cancelled`, seed 42), missing values kept, plus `is_value_outlier` |
| `train_imputed.csv`, `test_imputed.csv` | Part A output: the same rows with missing values filled using training-set medians and mode |

## Free-path choices

| Dependency | Choice |
|---|---|
| Python stack | Python 3.12 on Apple silicon (arm64) with current wheels (not the Intel-Mac stack), exact versions pinned in `requirements.txt` |
| Language model | Local `Qwen/Qwen2.5-0.5B-Instruct` through Hugging Face transformers on CPU (revision `7ae557604adf67be50417f59c2c2f167def9a775`); used for triage, answers, the level-2 security check and the judge. No stub. |
| Embedding model | Local `sentence-transformers/all-MiniLM-L6-v2`, 384-dimensional, normalised (revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`) |
| Cross-encoder | Local `cross-encoder/ms-marco-MiniLM-L6-v2` (revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`) |
| Vector store | ChromaDB in-process, persisted to the gitignored `chroma_store/`, cosine space; rebuilt by `scripts/partD_build_index.py` |
| Docker | Docker Desktop on macOS (free for personal use and education); image `python:3.12-slim` with the CPU-only torch wheel. The build, run and `/health` evidence is in `docs/verification_log.md` |
