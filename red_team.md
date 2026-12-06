# Red-Team Log

Each review of `implementation.md`: when it happened, what was checked, what was found and what changed. Newest at the bottom. Local working file (gitignored).

---

## RT-01 — 2026-12-06 · Plan v1 → v2

**Scope:** `implementation.md` v1 checked line by line against every task and acceptance criterion of Parts A–E, the submission guidelines, the dependency table and the repository layout in `assignment.md`.

**Environment checked:** Apple silicon, 16 GB RAM (enough for the local LLM, so the stub is only a fallback), Docker 29.4 installed but the daemon is not running.

### Gaps found and fixed

| # | Gap in v1 | Fixed in |
|---|---|---|
| 1 | README data dictionary (orders.csv table + one line per other file) not planned | A.1, E.7 |
| 2 | Outlier and imputation rows must be **appended to the cleaning-log table** | A.4 |
| 3 | Part B must train on `train.csv`/`test.csv` (with missing values), not the imputed files; not stated | §1.2, B1.2 |
| 4 | Required report sentences missing: frequency counts use no target; Lasso vs Ridge; why importances disagree; never load an untrusted model; accuracy/ROC-AUC caveat; causation caveat; CI interpretation; Type I/II; too-high/too-low threshold; P99 vs mean; minority-share threshold | per task, and §7 "required statements" |
| 5 | Hypothesis-test reporting fields (H0, H1, statistic, p, α, business decision) not listed | A.8 |
| 6 | Experiment-log semantics (selection metric, FINAL `val_rmse` before refit, baseline/RF test kept out of the log) under-specified | B1.6 |
| 7 | Permutation and impurity importance computed at different feature levels → not comparable | B1.5 |
| 8 | ETA presentation (a range, widening with distance) not planned | B1.7 |
| 9 | `cancel_pipeline.joblib` < 25 MB not checked | B2.16 |
| 10 | SHAP must run on the preprocessed matrix of an XGBoost **pipeline**; feature names needed | B2.15 |
| 11 | Harmful-content policy had a table but no implementation | D.5 |
| 12 | `/support/ask` logging and the **confidence value** for ETA were undefined | E.4 |
| 13 | `build_features` joins `restaurants.csv` → the Docker image must contain it; `src/` must be importable for unpickling | §1.2, E.2 |
| 14 | `httpx` vs `httpx2` depends on the Starlette version | E.2 |
| 15 | Artefact SHA-256 in reports goes stale if models are retrained during the final run | §6, Dec 20 |
| 16 | Work only the owner can do (human grading, own-words analysis, explaining every line) not planned | §8 |
| 17 | "Keep experiments out of main until merged" → branch workflow not planned | §5 |
| 18 | Fresh-clone reproduction not written into the verification log | §6 |
| 19 | Library-version differences vs the reference figures must be stated in reports | §6 |
| 20 | No requirement-by-requirement checklist | §9 |

### Other changes in v2

| Area | Change |
|---|---|
| Plan structure | Added §7 required-statements checklist, §8 owner actions (academic integrity), §9 acceptance traceability matrix (brief → plan), §10 optional future plan |
| Design decisions (§2) | Added model version = first 12 characters of the artefact SHA-256; RAG context = top-3 documents |
| Stack (§1.5) | Added a fallback column for each dependency; httpx2/httpx rule |
| Schedule (§4) | Part A starts Dec 7 (Dec 6 = setup + review); a branch per Part; final push by 20:00 IST on Dec 20 |
| Version control (§5) | New section: branch-per-Part workflow, commit-day rule, no Claude attribution |

**Result:** every acceptance criterion in the brief maps to a plan step (§9). Open items for the owner: confirm the `prep_time_min` / `rider_load` decision, the model-version scheme and which §10 extras to include.

---

## RT-02 — 2026-12-07 · Plan v2 → v3 (architecture, rationale, responsible AI)

**Trigger:** owner review. The plan listed modules and steps, but did not show how the blocks link, in which order to build them, how the system runs, why each path was chosen, or how responsible AI is designed. The goal of v3: a plan that can be built in one go without reopening settled questions.

### Gaps found and fixed

| # | Gap in v2 | Fixed in |
|---|---|---|
| 1 | No layered architecture or import rules | §2.1 |
| 2 | Block links shown only as a flow; no producer → artefact → consumer contract | §2.2, §2.3 |
| 3 | No data / API / log schemas (request fields, responses, exact feature list) | §2.4 |
| 4 | Runtime behaviour undefined: start-up, prediction and support request flows, failure modes, ops lifecycle | §2.6 |
| 5 | No build order or exit criteria per block | §3.1, §3.2 |
| 6 | "Why" for each choice was scattered or missing | §4 (data, features, ETA, cancel, Part C, Part D, Part E) |
| 7 | Responsible AI was one line in Part E; no design | §5 (principles → controls → evidence; fairness method; privacy; safety; oversight bands; docs) |
| 8 | Oversight bands had no defined source for the second cut-off | §4.4, §5.5: rerun the cost sweep with an assumed INR 40 human-call cost |
| 9 | `/info` and the ETA log confidence had no data source | `models/model_meta.json` (§2.3), written in B1.8 / B2.16 |
| 10 | Missing distance handling for the band feature undefined | `distance_band = unknown` (§2.4, §4.2) |
| 11 | Payment-mode proxy risk (`cod`) not considered | §5.2 proxy check |
| 12 | Model and threshold misuse (punitive actions) not addressed | §5.2 harm analysis, model card intended use |

### Structure change

Sections renumbered: 1 Overview · 2 Architecture · 3 Build order · 4 Rationale · 5 Responsible AI · 6 Part plans · 7 Schedule · 8 Version control · 9 Reproducibility · 10 Required statements · 11 Owner actions · 12 Traceability · 13 Future plan. Cross-references updated. The v2 "Design decisions" table was merged into §4.

**Result:** every block has inputs, outputs, an exit check and a stated reason. Open items for the owner are unchanged: confirm `prep_time_min` / `rider_load`, the model-version scheme, the §13 extras, and the assumed INR 40 human-call cost (new).

---

## RT-03 — 2026-12-07 · Plan v3 → v3.1 (full brief re-check, submission alignment, problem angles)

**Method:** two independent passes. (1) A separate reviewer checked ~140 requirements of `assignment.md` one by one against the plan, without seeing earlier review notes: 116 covered, 24 flagged. (2) An angle review of the problem statement: business, statistics, data, probability quality, LLM, reproducibility, portability, runtime, packaging.

### Requirement gaps fixed

| # | Gap | Severity | Fixed in |
|---|---|---|---|
| 1 | Merge commits with default 3-word messages would break the ≥ 5-word rule | high | §8: `git merge --no-ff -m "<5+ words>"` |
| 2 | Existing 2-word "Initial commit" on main | high | §8, §11: owner decision (leave or rewrite) |
| 3 | `PYTHONPATH=.` only on the first command | med | §2.6 every command; README rule |
| 4 | MLP evaluated without `model.eval()` (batch norm in train mode) | med | B3.19, B3.20 |
| 5 | PSI outer bins: shifted distances beyond the training max would be dropped | med | E.5: outer edges ±∞ |
| 6 | Repo must be public; `/tree/main` link not checked | med | §11 |
| 7 | Experiment-log column names not written out | low–med | B1.6 |
| 8 | Coefficients of standardised inputs are per 1 SD, not per unit | low–med | B1.3 |
| 9 | Frequency-count statement missing "once on the whole training set is acceptable" | low | B1.2, §10 |
| 10 | Early-stop epoch not shown in the epoch table | low | B3.20 |
| 11 | Pruned tree could be deeper than the printed depth 4 | low | B2.13: `max_depth` ≤ 4 |
| 12 | Cancel artefact size rule if the RF wins | low | B2.16 |
| 13 | Model gate split unspecified | low | E.3: on `data/test.csv` |
| 14 | Failing gate run would need an extra CSV in `data/` | low | E.3: in-memory `--constant-column` flag |
| 15 | Gauge window (last 100) not stated | low | E.4 |
| 16 | Anomaly recall denominator after cleaning | low | C.3 |
| 17 | Chroma metadata value rule; splitter run "either way" | low | D.2 |
| 18 | Failure-analysis fallback (two lowest-ranked) | low | D.3 |
| 19 | Invalid triage outputs in accuracy and the 6×6 matrix | low | D.1 |
| 20 | Self-harm action read as "block" | low | D.5 |
| 21 | Threshold sweep values not listed | low | D.4 |
| 22 | Leakage register mixed a derived column with `orders.csv` columns; `restaurant_id`, `order_ts` unexplained | low | §2.4 |
| 23 | Weekdays off by one (Dec 6 and Dec 20 are Sundays) | low | §7 |
| 24 | Commit days must be counted in IST (commits are +0300) | low | §8 command |

### Submission alignment

| Risk | Resolution |
|---|---|
| `red_team.md` is tracked on main (commit 0c8d6ab), outside the required layout | Owner decision (§11) |
| `run_all.sh` would be non-`.py` code | §13: `scripts/run_all.py` |
| `models/model_meta.json` is outside the listed files | Documented in the README layout (E.7) |
| PyTorch CPU index URL in requirements/Dockerfile | Prescribed by the brief; the only URL outside guardrail tests |
| Packages without `__init__.py` | §4.8, §9 |
| `showcase/`, HTML, plan files | Confirmed gitignored |

### Angles added (§4.8)

Late-delivery share for the ETA promise; cost-sensitivity table for the threshold; effect sizes for every hypothesis test; reliability table + Brier score (served probabilities after class weights/SMOTE); `log_order_value` to neutralise injected baskets; `order_id` uniqueness assert; random-vs-time split limitation; LLM self-judging limitation; pinned Hugging Face revisions; Linux/macOS wheel portability; < 40 min reproduction budget; `__init__.py` packages.

**Result:** all ~140 brief requirements now map to a specific plan step. Open owner decisions: `prep_time_min`/`rider_load`, model-version scheme, INR 40 call cost, §13 extras, `red_team.md` tracking, "Initial commit" rewrite.
