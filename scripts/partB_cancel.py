"""Part B Stage 2: cancellation-risk classifier for a rare event.

Run from the repository root:  PYTHONPATH=. python scripts/partB_cancel.py
Model choice, pruning and the threshold use stratified 5-fold CV (or its out-of-fold predictions) on the training
set; the test set only reports figures for choices already made.
"""

import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.cleaning import SEED
from src.features import (
    FEATURES,
    RAW_INPUTS,
    build_features,
    make_pipeline,
    make_preprocessor,
)
from src.metrics import CALL_COST, FN_COST, FP_COST, business_cost, threshold_sweep
from src.report import md_table, write_section

REPORT, MODEL, THRESH, META = (
    "reports/partB_cancel_risk.md",
    "models/cancel_pipeline.joblib",
    "models/cancel_threshold.json",
    "models/model_meta.json",
)
TARGET = "cancelled"
sha256 = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()

train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
y, y_test = train[TARGET], test[TARGET]
freq = train["restaurant_id"].value_counts().to_dict()
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
spw = (y == 0).sum() / (y == 1).sum()
XGB_PARAMS = {
    "max_depth": 2,
    "learning_rate": 0.05,
    "n_estimators": 300,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}  # shallow: default depth 6 overfits


def class_metrics(y_true, flag) -> dict:
    return {
        "precision": precision_score(y_true, flag, zero_division=0),
        "recall": recall_score(y_true, flag),
        "f1": f1_score(y_true, flag, zero_division=0),
    }


# ---- task 9: framing and imbalance diagnostics -----------------------------------------------
counts = pd.DataFrame(
    [
        {
            "set": n,
            "orders": len(d),
            "cancelled (1)": int(d[TARGET].sum()),
            "completed (0)": int((d[TARGET] == 0).sum()),
            "positive_rate": d[TARGET].mean(),
        }
        for n, d in (("train", train), ("test", test))
    ]
)
dummy_acc = (y_test == 0).mean()
print(
    f"positives: train {int(y.sum())}/{len(y)}, test {int(y_test.sum())}/{len(y_test)} | 'never cancelled' test "
    f"accuracy {dummy_acc:.4f} "
    f"| no-skill PR-AUC = positive rate {y_test.mean():.4f}"
)
write_section(
    REPORT,
    "framing",
    md_table(counts)
    + f'\n\n"Never cancelled" dummy classifier on the test set: accuracy **{dummy_acc:.4f}**, recall 0. '
    f"No-skill precision-recall AUC = test positive rate = **{y_test.mean():.4f}** (training: {y.mean():.4f}).",
)

# ---- task 10: leakage demonstration (trained once, test ROC-AUC as a reporting figure) ---------
LEAK = ["refund_issued", "delivery_time_min"]
leaky = Pipeline(
    [
        ("features", FunctionTransformer(lambda d: build_features(d, freq).join(d[LEAK]))),
        (
            "prep",
            ColumnTransformer([("base", make_preprocessor(linear=True), FEATURES), ("leak", StandardScaler(), LEAK)]),
        ),
        ("model", LogisticRegression(max_iter=1000)),
    ]
).fit(train, y)
leaky_auc = roc_auc_score(y_test, leaky.predict_proba(test)[:, 1])
print(f"leaky logistic regression (+refund_issued, +delivery_time_min) test ROC-AUC {leaky_auc:.4f}")

# ---- task 11: logistic regression, default and class-weighted --------------------------------
lr_rows, lr_text = [], []
for name, est in (
    ("default", LogisticRegression()),
    ("class_weight='balanced'", LogisticRegression(class_weight="balanced")),
):
    pipe = make_pipeline(est, freq, linear=True).fit(train, y)
    proba = pipe.predict_proba(test)[:, 1]
    pred = pipe.predict(test)
    assert np.array_equal(pred, (proba >= 0.5).astype(int)), "predict is not the 0.5 cut of predict_proba"
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    hand = {"precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn)}
    hand["f1"] = 2 * hand["precision"] * hand["recall"] / (hand["precision"] + hand["recall"]) if tp else 0.0
    lib = class_metrics(y_test, pred)
    assert all(abs(hand[k] - lib[k]) < 1e-12 for k in hand), "hand-computed metrics differ from scikit-learn"
    print(
        f"LR {name}: TN {tn} FP {fp} FN {fn} TP {tp} | hand P/R/F1 "
        f"{hand['precision']:.4f}/{hand['recall']:.4f}/{hand['f1']:.4f} == sklearn (asserted)"
    )
    lr_rows.append(
        {"model": f"logistic regression, {name}", "TN": tn, "FP": fp, "FN": fn, "TP": tp}
        | lib
        | {"hand_precision": hand["precision"], "hand_recall": hand["recall"], "hand_f1": hand["f1"]}
    )
    if name == "default":
        five = [int(np.argmin(np.abs(proba - q))) for q in (0.02, 0.15, 0.35, 0.48, 0.6)]  # orders spanning the 0.5 cut
        lr_text.append(
            md_table(
                pd.DataFrame(
                    {
                        "order_id": test.loc[five, "order_id"],
                        "actual": y_test[five],
                        "predict() class": pred[five],
                        "predict_proba() P(cancel)": proba[five],
                    }
                )
            )
        )
write_section(
    REPORT,
    "logreg",
    "**Leakage demonstration:** a logistic regression trained once with `refund_issued` and `delivery_time_min` added "
    "to the "
    f"features reaches a test ROC-AUC of **{leaky_auc:.4f}** (reporting figure; the model is discarded).\n\n"
    "**Logistic regression on the leak-free features, test set, threshold 0.5** (precision, recall and F1 recomputed "
    "from the "
    "confusion-matrix cells and asserted equal to scikit-learn)\n\n"
    + md_table(pd.DataFrame(lr_rows))
    + "\n\n**Class prediction versus predicted probability for five test orders (default model)**\n\n"
    + lr_text[0],
)

# ---- task 12: five approaches on the same stratified folds -----------------------------------
lr_steps = make_pipeline(LogisticRegression(), freq, linear=True).steps[:2]
approaches = {
    "(a) logistic regression": make_pipeline(LogisticRegression(), freq, True),
    "(b) logistic regression, class weights": make_pipeline(LogisticRegression(class_weight="balanced"), freq, True),
    "(c) logistic regression + SMOTE (training folds only)": ImbPipeline(
        lr_steps + [("smote", SMOTE(random_state=SEED)), ("model", LogisticRegression())]
    ),
    "(d) random forest, class weights": make_pipeline(
        RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, class_weight="balanced", n_jobs=-1, random_state=SEED
        ),
        freq,
        False,
    ),
    "(e) XGBoost, scale_pos_weight": make_pipeline(
        XGBClassifier(scale_pos_weight=spw, random_state=SEED, n_jobs=-1, **XGB_PARAMS), freq, False
    ),
}
scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}
rows = []
for name, pipe in approaches.items():
    s = cross_validate(pipe, train, y, cv=skf, scoring=scoring, n_jobs=-1)
    rows.append(
        {"approach": name} | {k: s[f"test_{k}"].mean() for k in scoring} | {"pr_auc_fold_sd": s["test_pr_auc"].std()}
    )
    print(
        f"{name:<55} PR-AUC {rows[-1]['pr_auc']:.4f} ± {rows[-1]['pr_auc_fold_sd']:.4f} | ROC-AUC "
        f"{rows[-1]['roc_auc']:.4f}"
    )
xgb_default = cross_validate(
    make_pipeline(XGBClassifier(scale_pos_weight=spw, random_state=SEED, n_jobs=-1), freq, False),
    train,
    y,
    cv=skf,
    scoring="average_precision",
    n_jobs=-1,
)["test_score"]
print(
    f"for reference, XGBoost with default depth 6 / learning rate 0.3: CV PR-AUC {xgb_default.mean():.4f} ± "
    f"{xgb_default.std():.4f}"
)
comp = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
best, second = comp.iloc[0], comp.iloc[1]
near_tie = best.pr_auc - second.pr_auc < max(best.pr_auc_fold_sd, second.pr_auc_fold_sd)
print(
    f"best by mean CV PR-AUC: {best.approach} | gap to {second.approach}: {best.pr_auc - second.pr_auc:.4f} -> "
    f"near-tie {near_tie}"
)
print(
    "SMOTE pipeline steps:", [n for n, _ in approaches["(c) logistic regression + SMOTE (training folds only)"].steps]
)
write_section(
    REPORT,
    "compare",
    "Stratified 5-fold CV on the training set (shuffle, seed 42; the same folds for every approach). Precision, "
    "recall and F1 at "
    f"threshold 0.5; PR-AUC is average precision. `scale_pos_weight` = {spw:.4f} (negatives / positives in the "
    "training labels). "
    f"XGBoost uses {json.dumps(XGB_PARAMS)}, shallow settings fixed by hand to limit overfitting and checked only with "
    "this training-set CV "
    f"(the test set played no part); with the library defaults (depth 6, learning rate 0.3) its CV PR-AUC is only "
    f"{xgb_default.mean():.4f} ± {xgb_default.std():.4f} (overfitting the 626 positives). Sorted by mean PR-AUC.\n\n"
    + md_table(comp)
    + f"\n\nChosen by mean CV PR-AUC: **{best.approach}**. Gap to the runner-up ({second.approach}): "
    f"**{best.pr_auc - second.pr_auc:.4f}**, "
    + (
        "which is **smaller than one fold standard deviation: a near-tie**; the stated criterion still decides."
        if near_tie
        else "larger than one fold standard deviation."
    )
    + "\n\nThe SMOTE approach is an `imblearn.pipeline.Pipeline` with steps `"
    + " → ".join(n for n, _ in approaches["(c) logistic regression + SMOTE (training folds only)"].steps)
    + "`: during `cross_validate` the sampler runs only inside `fit` on each training fold; `predict_proba` on the "
    "validation fold (and later the test set) skips it.",
)

# ---- task 13: decision tree, unpruned and pruned ----------------------------------------------
tree_prep = make_pipeline(None, freq, linear=False)[:-1].fit(train)
X_tr, X_te, names = (
    tree_prep.transform(train),
    tree_prep.transform(test),
    tree_prep.named_steps["prep"].get_feature_names_out(),
)
full_tree = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(X_tr, y)
prune = GridSearchCV(
    make_pipeline(
        DecisionTreeClassifier(criterion="gini", random_state=SEED), freq, linear=False
    ),  # preprocessing refitted per fold
    {"model__max_depth": [2, 3, 4], "model__min_samples_leaf": [10, 25, 50, 100, 200]},
    cv=skf,
    scoring="average_precision",
).fit(train, y)
pruned = prune.best_estimator_.named_steps["model"]  # refitted on the whole training set, so it matches X_tr
best_tree = {k.removeprefix("model__"): v for k, v in prune.best_params_.items()}
tree_tab = pd.DataFrame(
    [
        {
            "tree": label,
            "depth": t.get_depth(),
            "leaves": t.get_n_leaves(),
            "train_pr_auc": average_precision_score(y, t.predict_proba(X_tr)[:, 1]),
            "test_pr_auc": average_precision_score(y_test, t.predict_proba(X_te)[:, 1]),
        }
        for label, t in (("unlimited depth", full_tree), (f"pruned {json.dumps(best_tree)}", pruned))
    ]
)
tree_tab["train_minus_test"] = tree_tab.train_pr_auc - tree_tab.test_pr_auc
p1 = y.mean()
gini_hand = 1 - (p1**2 + (1 - p1) ** 2)
assert abs(gini_hand - pruned.tree_.impurity[0]) < 1e-9, "root Gini mismatch"
print(
    f"trees: unpruned train/test PR-AUC {tree_tab.train_pr_auc[0]:.4f}/{tree_tab.test_pr_auc[0]:.4f}, pruned "
    f"{tree_tab.train_pr_auc[1]:.4f}/{tree_tab.test_pr_auc[1]:.4f}"
    f" | root Gini by hand {gini_hand:.10f} == library {pruned.tree_.impurity[0]:.10f} (asserted)"
)
write_section(
    REPORT,
    "tree",
    md_table(tree_tab)
    + f"\n\nPruning settings chosen by stratified 5-fold CV PR-AUC on the training set over max_depth ∈ {{2, 3, 4}} × "
    f"min_samples_leaf ∈ {{10, 25, 50, 100, 200}}. Train-test gap: **{tree_tab.train_minus_test[0]:.4f}** unpruned → "
    f"**{tree_tab.train_minus_test[1]:.4f}** pruned.\n\n"
    f"Root-node Gini impurity: 1 − (p₁² + p₀²) with p₁ = {int(y.sum())}/{len(y)} = {p1:.6f} gives "
    f"**{gini_hand:.10f}**; library `tree_.impurity[0]` = "
    f"**{pruned.tree_.impurity[0]:.10f}** (asserted equal within 1e-9).\n\n**Pruned tree rules** (numeric thresholds "
    "are in standardised units; `weights: [completed, cancelled]` are training orders in the leaf)\n\n```text\n"
    + export_text(pruned, feature_names=list(names), max_depth=4, decimals=3, show_weights=True)
    + "```",
)

# ---- task 14: threshold by business cost on out-of-fold training predictions ------------------
chosen = approaches[best.approach]
oof = cross_val_predict(chosen, train, y, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
sweep = threshold_sweep(y, oof)
opt = sweep.loc[sweep.cost_per_1000.idxmin()]
call = threshold_sweep(y, oof, fp=CALL_COST)
call_t = max(float(call.loc[call.cost_per_1000.idxmin(), "threshold"]), float(opt.threshold))
print(
    f"OOF cost sweep: min-cost threshold {opt.threshold:.2f} -> INR {opt.cost_per_1000:.1f} per 1,000 orders | "
    f"human-call cut-off (FP = INR {CALL_COST}) {call_t:.2f}"
)
sens = pd.DataFrame(
    [
        {"FN cost": fn, "FP cost": fp}
        | threshold_sweep(y, oof, fn, fp)
        .nsmallest(1, "cost_per_1000")[["threshold", "cost_per_1000"]]
        .iloc[0]
        .to_dict()
        for fn in (90, 120, 150)
        for fp in (10, 15, 20)
    ]
)
reliab = (
    pd.DataFrame({"p": oof, "y": y.to_numpy()})
    .groupby(pd.cut(oof, np.linspace(0, 1, 11), include_lowest=True), observed=True)
    .agg(orders=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
    .reset_index(names="probability_bin")
)
reliab["probability_bin"] = reliab["probability_bin"].astype(str)
brier = brier_score_loss(y, oof)

final = clone(chosen).fit(train, y)
p_test = final.predict_proba(test)[:, 1]
at = []
for label, t in (
    (f"cost-chosen {opt.threshold:.2f}", opt.threshold),
    ("default 0.50", 0.5),
    ("flag nobody (reference)", np.inf),
):
    flag = (p_test >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, flag).ravel()
    at.append(
        {"threshold": label, "TN": tn, "FP": fp, "FN": fn, "TP": tp, "flagged_per_1000": 1000 * flag.mean()}
        | class_metrics(y_test, flag)
        | {"cost_per_1000_INR": business_cost(y_test, flag)}
    )
test_pr, test_roc = average_precision_score(y_test, p_test), roc_auc_score(y_test, p_test)
print(
    f"test: PR-AUC {test_pr:.4f}, ROC-AUC {test_roc:.4f} | cost per 1,000 at {opt.threshold:.2f}: INR "
    f"{at[0]['cost_per_1000_INR']:.1f} "
    f"(recall {at[0]['recall']:.3f}, precision {at[0]['precision']:.3f}) vs at 0.50: INR "
    f"{at[1]['cost_per_1000_INR']:.1f}"
)
print(f"OOF Brier score {brier:.4f}")
write_section(
    REPORT,
    "threshold",
    "\n\n".join(
        [
            f"Out-of-fold probabilities for **{best.approach}** (`cross_val_predict`, the same stratified folds). Cost "
            f"= (INR {FN_COST} × FN + INR {FP_COST} × FP) / orders × 1,000.",
            "**Sweep, every fifth threshold shown** (the full 0.05–0.95 grid in steps of 0.01 is evaluated)",
            md_table(sweep.iloc[::5].assign(flagged=lambda d: d.flagged.astype(int)), 3),
            f"Lowest OOF cost: threshold **{opt.threshold:.2f}**, **INR {opt.cost_per_1000:.1f}** per 1,000 orders "
            f"(recall {opt.recall:.3f}, precision {opt.precision:.3f}). "
            f"Flagging nobody would cost INR {1000 * FN_COST * y.mean():.1f}; flagging everybody INR "
            f"{1000 * FP_COST * (1 - y.mean()):.1f}.",
            f"**Test set at the fixed thresholds** (PR-AUC {test_pr:.4f}, ROC-AUC {test_roc:.4f})",
            md_table(pd.DataFrame(at), 3),
            "**Human-oversight cut-off:** the same OOF sweep with the false-positive cost set to an assumed INR "
            f"{CALL_COST} for a human call gives **{call_t:.2f}**. "
            f"Bands: p < {opt.threshold:.2f} no action; {opt.threshold:.2f} ≤ p < {call_t:.2f} automated confirmation; "
            f"p ≥ {call_t:.2f} human call.",
            "**Cost sensitivity** (OOF predictions; best threshold and its cost for other cost assumptions)",
            md_table(sens, 2),
            f"**Reliability of the predicted probabilities** (OOF, 10 equal-width bins; Brier score **{brier:.4f}**)",
            md_table(reliab, 3),
        ]
    ),
)

# ---- task 15: SHAP for the XGBoost model --------------------------------------------------------
xgb = final if "XGBoost" in best.approach else clone(approaches["(e) XGBoost, scale_pos_weight"]).fit(train, y)
X_shap = xgb[:-1].transform(test)
feat = xgb.named_steps["prep"].get_feature_names_out()
explainer = shap.TreeExplainer(xgb.named_steps["model"])
sv = explainer.shap_values(X_shap)
base = float(np.ravel(explainer.expected_value)[0])
margin = xgb.named_steps["model"].predict(X_shap, output_margin=True)
glob = pd.Series(np.abs(sv).mean(axis=0), index=feat).nlargest(5)
p_x = xgb.predict_proba(test)[:, 1]
picks = {
    "highest risk": int(np.argmax(p_x)),
    "near median": int(np.argmin(np.abs(p_x - np.median(p_x)))),
    "lowest risk": int(np.argmin(p_x)),
}
local = []
for label, i in picks.items():
    assert abs(base + sv[i].sum() - margin[i]) < 1e-4, "SHAP additivity failed"
    top3 = np.argsort(-np.abs(sv[i]))[:3]
    r = test.iloc[i]
    local.append(
        {
            "order": label,
            "order_id": int(r.order_id),
            "raw order": f"{r.distance_km} km, load "
            f"{'missing (imputed)' if pd.isna(r.rider_load) else int(r.rider_load)}, {r.payment_mode}, "
            f"{r.weather}, "
            f"INR {r.order_value_inr:.0f}, promo {r.promo_used}",
            "P(cancel)": p_x[i],
            "base_value (log-odds)": base,
            "sum_shap": sv[i].sum(),
            "margin": margin[i],
            "additivity_error": abs(base + sv[i].sum() - margin[i]),
        }
        | {f"top{k + 1}": f"{feat[j]} = {X_shap[i, j]:.3g} → {sv[i, j]:+.3f}" for k, j in enumerate(top3)}
    )
    print(
        f"SHAP {label}: order {local[-1]['order_id']}, p {p_x[i]:.4f}, base {base:.4f} + sum {sv[i].sum():.4f} = "
        f"margin {margin[i]:.4f} (asserted 1e-4)"
    )
print("SHAP global top-5:", list(glob.index))
coef = pd.Series(final.named_steps["model"].coef_[0], index=final.named_steps["prep"].get_feature_names_out())
lr_coef = (
    coef.reindex(coef.abs().sort_values(ascending=False).index)
    .head(8)
    .rename("coefficient")
    .rename_axis("feature")
    .reset_index()
)
write_section(
    REPORT,
    "shap",
    "**Global importance: five features with the highest mean |SHAP| (XGBoost, test set, log-odds units)**\n\n"
    + md_table(glob.rename("mean_abs_shap").rename_axis("feature").reset_index())
    + "\n\n**Three test orders** (feature values are after preprocessing: numeric columns standardised, dummies 0/1; "
    "contributions in log-odds; "
    "additivity asserted: base + ΣSHAP = `predict(X, output_margin=True)` within 1e-4)\n\n"
    + md_table(pd.DataFrame(local), 4)
    + "\n\n**For comparison: the eight largest coefficients of the served logistic regression** (log-odds per "
    "standard deviation for a "
    "numeric feature, versus the baseline category for a dummy)\n\n" + md_table(lr_coef, 3),
)

# ---- task 16: artefacts ---------------------------------------------------------------------------
joblib.dump(final, MODEL, compress=3)
size_mb, model_hash = os.path.getsize(MODEL) / 1e6, sha256(MODEL)
assert size_mb < 25, "model file over 25 MB"
assert np.allclose(joblib.load(MODEL).predict_proba(test.head(5))[:, 1], p_test[:5]), (
    "reloaded pipeline predicts differently"
)
Path(THRESH).write_text(
    json.dumps(
        {
            "threshold": float(opt.threshold),
            "model": best.approach,
            "oof_cost_per_1000": round(float(opt.cost_per_1000), 4),
            "bands": {"confirm": float(opt.threshold), "call": call_t},
            "costs": {"fn": FN_COST, "fp": FP_COST, "call": CALL_COST},
        },
        indent=1,
    )
)
meta = json.loads(Path(META).read_text())
meta["cancel"] = {
    "name": best.approach,
    "version": model_hash[:12],
    "file": MODEL,
    "raw_inputs": RAW_INPUTS,
    "features": FEATURES,
}
Path(META).write_text(json.dumps(meta, indent=1))
print(
    f"saved {MODEL}: {size_mb * 1000:.1f} KB, SHA-256 {model_hash} | {THRESH}: threshold {opt.threshold:.2f}, call "
    f"{call_t:.2f}"
)
write_section(
    REPORT,
    "artefact",
    f"`{MODEL}`: **{size_mb * 1000:.1f} KB** (joblib, compress=3), SHA-256 `{model_hash}`, version `{model_hash[:12]}` "
    f"in `{META}`; "
    f"first step `build_features` with the training restaurant counts. `{THRESH}`: threshold **{opt.threshold:.2f}**, "
    f"call cut-off **{call_t:.2f}**.",
)
print(f"report updated: {REPORT}")
