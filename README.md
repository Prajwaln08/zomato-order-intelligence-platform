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

## Repository layout

```text
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/          generator, generated files, train/test splits, oos_questions.json
src/           cleaning.py, features.py and other importable modules
scripts/       one runnable script per Part (partA_*.py ... partE_*.py)
reports/       one Markdown report per Part / Stage
experiments/   experiment_log.csv
models/        saved pipelines, threshold, neural-network weights
prompts/       triage, RAG answer and judge prompts
app/           main.py (FastAPI)
guardrails/    input_guard.py, output_guard.py
mlops/         pipeline_gates.py, monitoring.py, drift.py
tests/         api_checks.py
docs/          verification log, model cards, decision records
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

| Step | Command | Prints |
|---|---|---|
| 1 | `python data/generate_data.py` | row counts, cancel rate, sparsity |

More steps are added here as each Part is completed.

## Free-path choices

| Dependency | Choice |
|---|---|
| Python stack | Python 3.12 on Apple silicon (arm64), current wheels, pinned in `requirements.txt` |
| Language model | to be decided in Part D |
| Embedding model | to be decided in Part D |
| Cross-encoder | to be decided in Part D |
| Docker | to be decided in Part E |
