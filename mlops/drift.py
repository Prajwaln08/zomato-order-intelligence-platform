"""Data-drift checks: two-sample Kolmogorov-Smirnov test and Population Stability Index against the training data."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURES = {"prep_time_min"}                     # excluded by the Part B leakage register, still monitored
WEATHER_LEVELS = ["clear", "rain", "heavy_rain", "missing"]
EMPTY = 1e-4


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e, a = np.where(expected == 0, EMPTY, expected), np.where(actual == 0, EMPTY, actual)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> tuple[float, int]:
    """PSI over bins whose edges are the reference deciles (duplicates dropped, outer edges open); returns (PSI, bins used)."""
    ref, cur = ref.dropna().to_numpy(), cur.dropna().to_numpy()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf                    # values beyond the training range still fall in a bin
    expected = np.histogram(ref, edges)[0] / len(ref)
    actual = np.histogram(cur, edges)[0] / len(cur)
    return _psi(expected, actual), len(edges) - 1


def psi_weather(ref: pd.Series, cur: pd.Series) -> float:
    share = lambda s: s.fillna("missing").value_counts(normalize=True).reindex(WEATHER_LEVELS, fill_value=0).to_numpy()
    return _psi(share(ref), share(cur))


def flag(psi: float) -> str:
    return "no drift" if psi < 0.1 else "monitor" if psi <= 0.2 else "significant drift"


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in NUMERIC_INPUTS:
        psi, n_bins = psi_numeric(ref[c], cur[c])
        ks = ks_2samp(ref[c].dropna(), cur[c].dropna())
        rows.append({"input": c, "model_feature": "not a model feature" if c in NOT_MODEL_FEATURES else "yes", "bins": n_bins,
                     "ks_statistic": ks.statistic, "ks_p_value": ks.pvalue, "psi": psi, "flag": flag(psi)})
    psi = psi_weather(ref["weather"], cur["weather"])
    rows.append({"input": "weather (4 categories incl. missing)", "model_feature": "yes", "bins": len(WEATHER_LEVELS),
                 "ks_statistic": "n/a (categorical)", "ks_p_value": "n/a", "psi": psi, "flag": flag(psi)})
    return pd.DataFrame(rows)


def shift_test(test: pd.DataFrame, seed: int, heavy_share: float = 0.25, km: float = 4.0) -> tuple[pd.DataFrame, int]:
    """distance_km + km, and randomly chosen non-heavy_rain rows (missing included) relabelled heavy_rain until it is
    heavy_share of the rows (rounded); returns the shifted copy and the number of relabelled rows."""
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + km
    others = np.flatnonzero(shifted["weather"].ne("heavy_rain").to_numpy())
    n_relabel = round(heavy_share * len(shifted)) - (len(shifted) - len(others))
    pick = np.random.default_rng(seed).choice(others, n_relabel, replace=False)
    shifted.iloc[pick, shifted.columns.get_loc("weather")] = "heavy_rain"
    return shifted, n_relabel
