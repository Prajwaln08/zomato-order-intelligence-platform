"""Release gates: data quality (data/train.csv), model quality and output sanity. Exits non-zero when any gate fails.

Run from the repository root:  PYTHONPATH=. python -m mlops.pipeline_gates [--constant-column distance_km] [--min-minority 0.05]
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import FEATURES, TARGET, build_features

MIN_MINORITY = 0.05      # configurable: a naturally rare event may legitimately sit below it


def _check(results: list, name: str, ok: bool, detail: str) -> None:
    results.append((ok, f"{'PASS' if ok else 'FAIL'} {name}: {detail}"))


def data_gate(train: pd.DataFrame, cancel_pipe, min_minority: float) -> list:
    r = []
    feats = build_features(train, cancel_pipe.steps[0][1].kw_args["freq_counts"])
    X = cancel_pipe[1:-1].transform(feats)
    expected = len(cancel_pipe.named_steps["prep"].get_feature_names_out())
    _check(r, "no missing values after the pipeline's imputation", not np.isnan(X).any(), f"{int(np.isnan(X).sum())} missing cells")
    _check(r, "expected feature count", feats.shape[1] == len(FEATURES) and X.shape[1] == expected,
           f"{feats.shape[1]} engineered (expected {len(FEATURES)}), {X.shape[1]} encoded (expected {expected})")
    values, missing = sorted(train["cancelled"].dropna().unique().tolist()), int(train["cancelled"].isna().sum())
    _check(r, "binary cancelled target", values == [0, 1] and missing == 0, f"values {values}, {missing} missing")
    constant = [c for c in FEATURES if feats[c].nunique(dropna=True) <= 1]
    _check(r, "no constant feature", not constant, f"constant: {constant or 'none'}")
    share = float(train["cancelled"].value_counts(normalize=True).min())
    _check(r, f"minority-class share >= {min_minority}", share >= min_minority, f"share {share:.4f}")
    return r


def model_gate(train: pd.DataFrame, test: pd.DataFrame, eta_pipe, cancel_pipe) -> list:
    r = []
    rmse = root_mean_squared_error(test[TARGET], eta_pipe.predict(test))
    baseline = root_mean_squared_error(test[TARGET], np.full(len(test), train[TARGET].mean()))
    _check(r, "ETA test RMSE at least 30% below the baseline", rmse <= 0.7 * baseline,
           f"RMSE {rmse:.3f} vs baseline {baseline:.3f} ({1 - rmse / baseline:.1%} lower)")
    p = cancel_pipe.predict_proba(test)[:, 1]
    pos_rate = test["cancelled"].mean()
    pr_auc = average_precision_score(test["cancelled"], p) if not np.isnan(p).any() else float("nan")
    _check(r, "cancel-risk PR-AUC at least twice the positive rate", pr_auc >= 2 * pos_rate, f"PR-AUC {pr_auc:.4f} vs 2 × {pos_rate:.4f}")
    _check(r, "no NaN predicted probabilities", not np.isnan(p).any(), f"{int(np.isnan(p).sum())} NaN")
    return r


def output_gate(test: pd.DataFrame, eta_pipe, cancel_pipe, threshold: float) -> list:
    r = []
    labels = {int(v) for v in (cancel_pipe.predict_proba(test)[:, 1] >= threshold)}
    _check(r, "cancel-risk labels only 0 or 1", labels <= {0, 1}, f"labels {sorted(labels)}")
    eta = eta_pipe.predict(test)
    _check(r, "ETA predictions all positive", bool((eta > 0).all()), f"minimum {eta.min():.3f} min")
    return r


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--constant-column", help="make a copy of data/train.csv in memory with this column constant (failure demo)")
    parser.add_argument("--min-minority", type=float, default=MIN_MINORITY)
    args = parser.parse_args()
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    if args.constant_column:
        train = train.assign(**{args.constant_column: train[args.constant_column].median()})
    eta_pipe, cancel_pipe = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
    threshold = json.loads(Path("models/cancel_threshold.json").read_text())["threshold"]
    failed = False
    for name, results in (("data gate", data_gate(train, cancel_pipe, args.min_minority)),
                          ("model gate", model_gate(train, test, eta_pipe, cancel_pipe)),
                          ("output gate", output_gate(test, eta_pipe, cancel_pipe, threshold))):
        ok = all(o for o, _ in results)
        failed |= not ok
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
        for _, line in results:
            print("  " + line)
    print("RELEASE BLOCKED" if failed else "ALL GATES PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
