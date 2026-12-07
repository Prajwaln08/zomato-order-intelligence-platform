"""Cleaning, validation, train/test split, outlier flags and imputation for data/orders.csv."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
WEATHER = ["clear", "rain", "heavy_rain"]
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]
TS_MIN, TS_MAX = pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")


def load_raw(path: str = "data/orders.csv") -> pd.DataFrame:
    """Keep the text NA as text until cleaning step 2; only empty cells load as missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_cells(df: pd.DataFrame) -> int:
    return int(df[MISSING_COLS].isna().sum().sum())


def clean_orders(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Apply cleaning steps 1-4 in order; return the cleaned frame and the per-step log."""
    log = [{"step": "raw file", "rows": len(df), "missing_cells": missing_cells(df)}]

    df = df.drop_duplicates(keep="first").copy()
    log.append({"step": "1 remove exact duplicates", "rows": len(df), "missing_cells": missing_cells(df)})

    text = df.select_dtypes(["object", "str"]).columns
    df[text] = df[text].apply(lambda s: s.str.strip())
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace("NA", np.nan)
    log.append({"step": "2 standardise strings", "rows": len(df), "missing_cells": missing_cells(df)})

    df["order_value_inr"] = df["order_value_inr"].astype(str).str.replace(r"[^0-9.]", "", regex=True).astype(float)
    day_first = df["order_ts"].str.contains("/")
    df["order_ts"] = pd.to_datetime(df["order_ts"].where(~day_first), format="%Y-%m-%d %H:%M").fillna(
        pd.to_datetime(df["order_ts"].where(day_first), format="%d/%m/%Y %H:%M"))
    log.append({"step": "3 correct types", "rows": len(df), "missing_cells": missing_cells(df)})

    df = df[(df["items"] != 0) & ~(df["distance_km"] < 0)].reset_index(drop=True)
    log.append({"step": "4 remove impossible values", "rows": len(df), "missing_cells": missing_cells(df)})
    return df, log


def validate_clean(df: pd.DataFrame) -> None:
    assert not df.duplicated().any(), "duplicate rows remain"
    assert df["order_id"].is_unique, "order_id is not unique"
    assert sorted(df["city"].unique()) == CITIES, f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items below 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed order_ts"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "order_ts outside 2026-01-01 00:00 .. 2026-04-30 23:59"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"


def split_orders(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(df, test_size=0.2, stratify=df["cancelled"], random_state=SEED)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, tuple[float, float]]:
    """IQR fences on order_value_inr learned on train, applied to both sets; rows are kept."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    flag = lambda d: d.assign(is_value_outlier=(~d["order_value_inr"].between(lo, hi)).astype(int))
    return flag(train), flag(test), (lo, hi)


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Medians (numeric) and mode (weather) learned on train only, applied to both sets."""
    values = train[NUMERIC_IMPUTE].median().to_dict() | {"weather": train["weather"].mode()[0]}
    train, test = train.fillna(values), test.fillna(values)
    assert train.isna().sum().sum() == 0 and test.isna().sum().sum() == 0, "missing values after imputation"
    return train, test, values
