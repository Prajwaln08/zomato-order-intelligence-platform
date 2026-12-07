"""Part B Stage 3: PyTorch MLP challenger to the Stage 2 cancellation model.

Run from the repository root:  PYTHONPATH=. python scripts/partB_neural.py
Inputs are produced by the fitted Stage 2 preprocessing; early stopping and the MLP threshold use a stratified 20%
validation part of the training set; the test set only reports the final comparison.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.cleaning import SEED
from src.metrics import business_cost, threshold_sweep
from src.neural import CancelMLP, count_params, logits, train_mlp
from src.report import md_table, write_section

REPORT, WEIGHTS = "reports/partB_neural_challenger.md", "models/cancel_mlp.pt"
torch.manual_seed(SEED)
torch.set_num_threads(1)  # bit-for-bit reproducible CPU runs

train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
stage2 = joblib.load("models/cancel_pipeline.joblib")
stage2_threshold = json.loads(Path("models/cancel_threshold.json").read_text())["threshold"]
prep = stage2[:-1]  # the fitted Stage 2 preprocessing (build_features + column transformer)
X, X_test = prep.transform(train).astype(np.float32), prep.transform(test).astype(np.float32)
y, y_test = train["cancelled"].to_numpy(np.float32), test["cancelled"].to_numpy()
idx_tr, idx_val = train_test_split(np.arange(len(X)), test_size=0.2, stratify=y, random_state=SEED)

# ---- task 17: architecture and parameter count --------------------------------------------------
model = CancelMLP(X.shape[1])
by_formula, by_torch = count_params(X.shape[1]), sum(p.numel() for p in model.parameters())
assert by_formula == by_torch, "parameter counts differ"
print(f"inputs {X.shape[1]} | parameters by formula {by_formula} == by torch {by_torch} (asserted)")
n = X.shape[1]
write_section(
    REPORT,
    "architecture",
    "```text\n"
    + str(model)
    + "\n```\n\n"
    + md_table(
        pd.DataFrame(
            [
                {"layer": f"Linear {n} → 64", "parameters": f"{n} × 64 + 64 = {n * 64 + 64}"},
                {"layer": "BatchNorm 64 (γ, β)", "parameters": "2 × 64 = 128"},
                {"layer": "Linear 64 → 32", "parameters": "64 × 32 + 32 = 2080"},
                {"layer": "BatchNorm 32 (γ, β)", "parameters": "2 × 32 = 64"},
                {"layer": "Linear 32 → 1", "parameters": "32 × 1 + 1 = 33"},
            ]
        )
    )
    + f"\n\nTotal by formula **{by_formula}**; `sum(p.numel() for p in model.parameters())` = **{by_torch}** (asserted "
    "equal). "
    "Batch-norm running mean and variance are buffers, not trained parameters, so neither count includes them.",
)

# ---- tasks 18-20: training with scheduler and early stopping, checkpoint reload ------------------
best_state, history = train_mlp(model, X[idx_tr], y[idx_tr], X[idx_val], y[idx_val], seed=SEED)
hist = pd.DataFrame(history)
best_epoch = int(hist.loc[hist.val_pr_auc.idxmax(), "epoch"])
stopped = len(hist) < 60
for r in history:
    print(
        f"epoch {r['epoch']:2d} loss {r['train_loss']:.4f} val PR-AUC {r['val_pr_auc']:.4f} lr {r['lr']:.6f} "
        f"{r['best']}"
    )
print(
    f"best epoch {best_epoch} (val PR-AUC {hist.val_pr_auc.max():.4f}); "
    + (f"early stopping after epoch {len(hist)}" if stopped else "ran the 60-epoch cap")
)
torch.save(best_state, WEIGHTS)
fresh = CancelMLP(X.shape[1])
fresh.load_state_dict(torch.load(WEIGHTS))
X_val_t = torch.from_numpy(X[idx_val])
model.load_state_dict(best_state)
diff = (logits(fresh, X_val_t) - logits(model, X_val_t)).abs().max().item()
assert diff < 1e-6, "reloaded checkpoint gives different logits"
print(f"checkpoint reload: max |logit difference| on validation = {diff:.2e} (asserted < 1e-6)")
write_section(
    REPORT,
    "training",
    md_table(hist, 6)
    + f"\n\nBest epoch **{best_epoch}** (validation PR-AUC **{hist.val_pr_auc.max():.4f}**, marked *). "
    + (
        f"Early stopping triggered after epoch **{len(hist)}** (8 epochs without improvement)."
        if stopped
        else "The 60-epoch cap was reached."
    )
    + f' The `lr` column is the learning rate used in that epoch (`optimizer.param_groups[0]["lr"]`).\n\n'
    f"Checkpoint: best weights saved to `{WEIGHTS}`, reloaded into a freshly constructed model in eval mode; maximum "
    "absolute "
    f"difference of the validation logits **{diff:.2e}** (asserted < 1e-6).",
)

# ---- task 21: threshold by cost on validation predictions, then the test comparison --------------
p_val = torch.sigmoid(logits(model, X_val_t)).numpy()
sweep = threshold_sweep(y[idx_val], p_val)
mlp_threshold = float(sweep.loc[sweep.cost_per_1000.idxmin(), "threshold"])
p_mlp = torch.sigmoid(logits(model, torch.from_numpy(X_test))).numpy()
p_lr = stage2.predict_proba(test)[:, 1]
rows = []
for name, p, t, source in (
    ("Stage 2 logistic regression", p_lr, stage2_threshold, "training OOF cost sweep"),
    ("MLP challenger", p_mlp, mlp_threshold, "validation cost sweep"),
):
    flag = (p >= t).astype(int)
    rows.append(
        {
            "model": name,
            "threshold": t,
            "threshold_source": source,
            "pr_auc": average_precision_score(y_test, p),
            "recall": recall_score(y_test, flag),
            "precision": precision_score(y_test, flag),
            "flagged": int(flag.sum()),
            "cost_per_1000_INR": business_cost(y_test, flag),
        }
    )
    print(
        f"test {name}: threshold {t:.2f}, PR-AUC {rows[-1]['pr_auc']:.4f}, recall {rows[-1]['recall']:.3f}, "
        f"precision {rows[-1]['precision']:.3f}, cost INR {rows[-1]['cost_per_1000_INR']:.1f} per 1,000"
    )
write_section(
    REPORT,
    "compare",
    md_table(pd.DataFrame(rows), 4)
    + f"\n\nTrainable parameters: logistic regression {stage2.named_steps['model'].coef_.size + 1} vs MLP {by_torch}.",
)
print(f"report updated: {REPORT}")
