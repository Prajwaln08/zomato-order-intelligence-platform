"""Part A statistics on the training set: merge, pandas/NumPy aggregates, EDA, data quality, hypothesis tests."""
import numpy as np
import pandas as pd
from scipy import stats

from src.cleaning import CITIES, SEED, TS_MAX, TS_MIN, WEATHER

ALPHA = 0.05
TARGET = "delivery_time_min"
LATE_MIN = 60          # the brief's lateness line (task 5b: share of orders above 60 minutes)


def merge_reference(train: pd.DataFrame, restaurants: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    merged = train.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
    merged = merged.merge(customers.drop(columns="city"), on="customer_id", how="left", indicator="_merge_customer")
    assert not (merged["_merge_restaurant"] == "left_only").any(), "orders without a restaurant"
    assert not (merged["_merge_customer"] == "left_only").any(), "orders without a customer"
    return merged


def pandas_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    by_cw = df.groupby(["city", "weather"]).agg(mean_delivery_min=(TARGET, "mean"), orders=(TARGET, "size"),
                                                cancel_rate=("cancelled", "mean")).reset_index()
    pct_over_60 = df.groupby("city")[TARGET].agg(lambda s: (s > 60).mean() * 100)
    return by_cw, pct_over_60


def numpy_tables(eta: np.ndarray, city: np.ndarray, weather: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks and axis reductions only: % over 60 min per city and a 5x3 city-by-weather mean matrix."""
    in_city = city[:, None] == np.array(CITIES)[None, :]                      # n x 5
    in_weather = weather[:, None] == np.array(WEATHER)[None, :]               # n x 3
    pct = (in_city & (eta > 60)[:, None]).sum(axis=0) / in_city.sum(axis=0) * 100
    cell = in_city[:, :, None] & in_weather[:, None, :]                       # n x 5 x 3
    means = (cell * eta[:, None, None]).sum(axis=0) / cell.sum(axis=0)
    return pct, means


def skewness_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = [TARGET, "order_value_inr"]
    return pd.DataFrame({"column": cols, "skew_raw": [stats.skew(df[c]) for c in cols],
                         "skew_log1p": [stats.skew(np.log1p(df[c])) for c in cols]})


def top_correlations(df: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Pearson correlation with the ETA target over pre-outcome numeric columns (ids and outcomes excluded)."""
    drop = {TARGET, "order_id", "customer_id", "restaurant_id", "cancelled", "refund_issued", "is_value_outlier"}
    cols = [c for c in df.select_dtypes("number").columns if c not in drop]
    corr = df[cols].corrwith(df[TARGET])
    top = corr.reindex(corr.abs().sort_values(ascending=False).index[:k])
    return pd.DataFrame({"feature": top.index, "pearson_r": top.values})


def data_quality(raw: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """Defects counted on the de-duplicated raw rows, with the cleaning step that fixed each."""
    d = raw.drop_duplicates()
    value_text = d["order_value_inr"].astype(str).str.startswith("INR")
    city_bad = ~d["city"].isin(CITIES)
    out_of_window = (~clean["order_ts"].between(TS_MIN, TS_MAX)).sum()
    rows = [
        ("accuracy", "items = 0", int((d["items"] == 0).sum()), "step 4"),
        ("accuracy", "negative distance_km (-1.0)", int((d["distance_km"] < 0).sum()), "step 4"),
        ("completeness", "rows with an empty distance_km, prep_time_min or rider_load", int(d[["distance_km", "prep_time_min", "rider_load"]].isna().any(axis=1).sum()), "kept; imputed after the split (task 4)"),
        ("completeness", "weather stored as the text NA", int((d["weather"] == "NA").sum()), "step 2 (text NA to missing)"),
        ("consistency", "order_ts in DD/MM/YYYY HH:MM", int(d["order_ts"].str.contains("/").sum()), "step 3"),
        ("consistency", "city with wrong case, stray spaces or 'Bangalore'", int(city_bad.sum()), "step 2"),
        ("consistency", "order_value_inr stored as text (INR 1,240)", int(value_text.sum()), "step 3"),
        ("timeliness", "order_ts outside 2026-01-01 .. 2026-04-30 or in the future", int(out_of_window), "none found" if out_of_window == 0 else "step 4"),
    ]
    return pd.DataFrame(rows, columns=["dimension", "defect", "rows_affected", "fixed_by"])


def weather_test(df: pd.DataFrame) -> dict:
    """Shapiro-Wilk on 500 sampled rows per group, then t-test (both normal) or Mann-Whitney U on the full groups."""
    clear, rain = (df.loc[df["weather"] == w, TARGET] for w in ("clear", "rain"))
    sw = {w: stats.shapiro(g.sample(500, random_state=SEED)) for w, g in (("clear", clear), ("rain", rain))}
    normal = all(r.pvalue > ALPHA for r in sw.values())
    if normal:
        res, name = stats.ttest_ind(clear, rain, equal_var=False), "Welch t-test"
        effect = (rain.mean() - clear.mean()) / np.sqrt((clear.var() + rain.var()) / 2)
        effect_name = "Cohen's d"
    else:
        res, name = stats.mannwhitneyu(clear, rain, alternative="two-sided"), "Mann-Whitney U"
        effect = 1 - 2 * res.statistic / (len(clear) * len(rain))
        effect_name = "rank-biserial r (positive = rain slower)"
    return {"shapiro": {w: (r.statistic, r.pvalue) for w, r in sw.items()}, "normal": normal, "test": name,
            "statistic": res.statistic, "p": res.pvalue, "effect_name": effect_name, "effect": effect,
            "n": (len(clear), len(rain)), "means": (clear.mean(), rain.mean())}


def city_test(df: pd.DataFrame, normal: bool) -> dict:
    groups = [df.loc[df["city"] == c, TARGET] for c in CITIES]
    n, k = len(df), len(groups)
    if normal:
        res, name = stats.f_oneway(*groups), "one-way ANOVA"
        ss_between = sum(len(g) * (g.mean() - df[TARGET].mean()) ** 2 for g in groups)
        effect, effect_name = ss_between / ((df[TARGET] - df[TARGET].mean()) ** 2).sum(), "eta squared"
    else:
        res, name = stats.kruskal(*groups), "Kruskal-Wallis H"
        effect, effect_name = (res.statistic - k + 1) / (n - k), "epsilon squared"
    return {"test": name, "statistic": res.statistic, "p": res.pvalue, "effect_name": effect_name, "effect": effect,
            "means": {c: g.mean() for c, g in zip(CITIES, groups)}}


def payment_test(df: pd.DataFrame) -> dict:
    observed = pd.crosstab(df["payment_mode"], df["cancelled"])
    chi2, p, dof, expected = stats.chi2_contingency(observed)
    cramers_v = np.sqrt(chi2 / (observed.values.sum() * (min(observed.shape) - 1)))
    return {"observed": observed, "expected": pd.DataFrame(expected, index=observed.index, columns=observed.columns),
            "statistic": chi2, "p": p, "dof": dof, "effect_name": "Cramér's V", "effect": cramers_v,
            "cancel_rate": df.groupby("payment_mode")["cancelled"].mean()}


def mean_ci(s: pd.Series, mu0: float = LATE_MIN) -> tuple[float, float, float, float, float]:
    """x-bar ± 1.96·s/√n, plus the matching two-sided one-sample z-test of H0: mean = mu0 (z, p)."""
    se = s.std(ddof=1) / np.sqrt(len(s))
    z = (s.mean() - mu0) / se
    return s.mean(), s.mean() - 1.96 * se, s.mean() + 1.96 * se, z, 2 * stats.norm.sf(abs(z))
