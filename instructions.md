# Engineering Instructions

Rules every change in this repository must follow. If a rule and the brief disagree, the brief wins; log the conflict in `decision_logger.md`.

## 1. Code quality

- **No unnecessary code.** Write only what a task or acceptance criterion needs. No speculative helpers, unused parameters, "just in case" branches, or wrapper functions that only call one other function.
- **No garbage code.** No commented-out code, dead imports, debug prints that are not required output, leftover TODOs, or duplicated logic. Delete instead of disabling.
- **Optimised by default.** Vectorise with NumPy/pandas; no Python loops over rows where an array operation works. Fit once, reuse fitted objects. Load models and data once, not per call.
- **One code path.** Reusable logic lives in importable modules (`src/`, `app/`, `guardrails/`, `mlops/`); `scripts/` only orchestrate and print. Training and serving share `build_features` through the saved pipeline.
- **Small and explicit.** Short functions with clear names; type hints on public functions; a docstring only where intent is not obvious from the name.
- **Fail loudly.** Use plain `assert` for the checks the brief asks for; do not swallow exceptions.
- **Pinned dependencies.** Every imported third-party package is pinned in `requirements.txt`; add a package only when code imports it.

## 2. Project rules from the brief

- Python 3.12 (`.venv`, created with `uv`). Run everything from the repo root: `PYTHONPATH=. python scripts/<name>.py`.
- All paths relative to the repo root. Every random seed is `42` (the data generator keeps `2026`).
- `data/generate_data.py` is committed **unchanged**.
- The test set is never used to choose anything (model, tuning, early stopping, features, threshold). It only reports final figures.
- All preprocessing statistics are learned on the training set only.
- Each script prints the key numbers its report quotes; every reported number must come from code a grader can re-run.
- Model files under 25 MB (`compress=3` where needed).
- Text only: `.py` code, Markdown reports and tables. No notebooks, images, plots, PDFs.
- No links inside the repository except test strings in guardrail tests/reports. No secrets, keys or tokens in any file.
- Use the exact repository layout and file names from the brief.

## 3. Authorship

- **Claude is never a contributor.** No `Co-Authored-By` trailers, no AI attribution lines in commit messages, PR descriptions or files.
- Every commit is authored and committed as Prajwal Nerkar (the local `git config` identity), and everything is merged into `main` from Prajwal's account.

## 4. Workflow

- Work Part by Part in order (A → E); later Parts consume earlier outputs.
- Log every non-trivial choice in `decision_logger.md` as it is made, in sequence.
- Commit in small, meaningful steps: message of at least five words; commits spread over at least 8 calendar days between 1 and 20 December 2026; only `main` is graded.
- Before committing: the touched scripts run cleanly from the repo root and print what the report quotes.
