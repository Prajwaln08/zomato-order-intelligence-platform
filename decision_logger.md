# Decision Log

Every decision, in the order it was taken. Newest at the bottom. The graded decision records in `docs/decisions.md` (Part E) are distilled from this log.

| # | Date | Area | Decision | Reason |
|---|---|---|---|---|
| D-001 | 2026-12-06 | Environment | Use Python 3.12 in a local `.venv` created with `uv` | The brief requires Python 3.11 or 3.12; the machine's default is 3.14. The machine is Apple silicon, so the Intel-Mac pinned stack is not needed; current wheels are used and pinned in `requirements.txt`. |
| D-002 | 2026-12-06 | Environment | No `.env` file; `.env` is gitignored | The brief says nothing in the project needs an API key, token or password. All models run locally. |
| D-003 | 2026-12-06 | Repository | `assignment.md` (the brief) stays local and is gitignored | It contains external links, and the brief forbids extra links inside the submitted repository. |
| D-004 | 2026-12-06 | Repository | `.gitignore` excludes `chroma_store/`, `logs/`, virtual envs, notebooks and image/PDF files | The brief requires the first two to be gitignored and accepts text-only content. |
| D-005 | 2026-12-06 | Process | Working files `instructions.md` (coding rules) and `decision_logger.md` (this log) live at the repo root | Keeps the coding standard and the decision trail visible for every later Part. |
| D-006 | 2026-12-06 | Process | Claude is never a contributor: no `Co-Authored-By` or AI attribution; all commits authored and merged as Prajwal | Owner's instruction; the capstone is submitted under the owner's name. |
