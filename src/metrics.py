"""Business cost of cancellation flags and the threshold sweep (shared by Part B Stage 2 and Part E)."""
import numpy as np
import pandas as pd

FN_COST, FP_COST, CALL_COST = 120, 15, 40          # INR: missed cancellation, confirmation message, human call (assumed)
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def business_cost(y: np.ndarray, flag: np.ndarray, fn: float = FN_COST, fp: float = FP_COST) -> float:
    """Expected cost in INR per 1,000 orders."""
    y, flag = np.asarray(y) == 1, np.asarray(flag, dtype=bool)
    return 1000 * (fn * (y & ~flag).sum() + fp * (~y & flag).sum()) / len(y)


def threshold_sweep(y: np.ndarray, proba: np.ndarray, fn: float = FN_COST, fp: float = FP_COST) -> pd.DataFrame:
    """Cost per 1,000 orders, recall and precision for every threshold 0.05..0.95 (step 0.01), vectorised."""
    y = np.asarray(y) == 1
    flag = np.asarray(proba)[:, None] >= THRESHOLDS[None, :]
    tp, fp_n = (flag & y[:, None]).sum(axis=0), (flag & ~y[:, None]).sum(axis=0)
    fn_n = y.sum() - tp
    return pd.DataFrame({"threshold": THRESHOLDS, "cost_per_1000": 1000 * (fn * fn_n + fp * fp_n) / len(y),
                         "recall": tp / y.sum(), "precision": np.divide(tp, tp + fp_n, out=np.zeros(len(tp)), where=tp + fp_n > 0),
                         "flagged": tp + fp_n})
