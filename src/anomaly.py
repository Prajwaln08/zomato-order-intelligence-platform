"""Abnormal-basket detection: z-score and IQR rules on order value, isolation forest on five features, scoring."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.cleaning import SEED

IFOREST_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]


def zscore_flags(s: pd.Series, z: float = 3.0) -> np.ndarray:
    return (np.abs((s - s.mean()) / s.std()) > z).to_numpy()


def iqr_flags(s: pd.Series) -> np.ndarray:
    q1, q3 = s.quantile([0.25, 0.75])
    return (~s.between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))).to_numpy()


def iforest_flags(X: pd.DataFrame, contamination: float) -> np.ndarray:
    return IsolationForest(contamination=contamination, random_state=SEED).fit_predict(X) == -1


def score_against_truth(flags: np.ndarray, is_true: np.ndarray) -> dict:
    tp = int((flags & is_true).sum())
    precision, recall = tp / max(flags.sum(), 1), tp / is_true.sum()
    return {"flagged": int(flags.sum()), "true_positives": tp, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if tp else 0.0}
