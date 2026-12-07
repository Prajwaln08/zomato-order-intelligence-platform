"""Features shared by training and serving: build_features, feature lists, preprocessors and the ETA validation split."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.cleaning import SEED

TARGET = "delivery_time_min"
RESTAURANTS = pd.read_csv("data/restaurants.csv").set_index("restaurant_id")   # read once, at import
BAND_CUTS = (3.0, 7.0)                                                           # short <= 3 km < medium <= 7 km < long
NUMERIC = ["items", "distance_km", "rider_load", "promo_used", "log_order_value", "avg_prep_min", "rating",
           "price_tier", "hour_sin", "hour_cos", "is_peak", "restaurant_freq", "dist_x_rain"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
FEATURES = NUMERIC + CATEGORICAL
RAW_INPUTS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km", "rider_load",
              "weather", "payment_mode", "promo_used"]                         # what a request must carry


def distance_band(distance: pd.Series) -> np.ndarray:
    return np.select([distance.isna(), distance <= BAND_CUTS[0], distance <= BAND_CUTS[1]],
                     ["unknown", "short", "medium"], "long")


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Raw order rows -> model features. Uses no target and no statistic of the rows it receives."""
    hour = pd.to_datetime(df["order_ts"]).dt.hour
    rest = RESTAURANTS.reindex(df["restaurant_id"].to_numpy())
    rainy = df["weather"].isin(["rain", "heavy_rain"]).astype(int)
    return pd.DataFrame({
        "items": df["items"], "distance_km": df["distance_km"], "rider_load": df["rider_load"],
        "promo_used": df["promo_used"], "log_order_value": np.log1p(df["order_value_inr"]),
        "avg_prep_min": rest["avg_prep_min"].to_numpy(), "rating": rest["rating"].to_numpy(),
        "price_tier": rest["price_tier"].to_numpy(),
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "is_peak": hour.between(19, 21).astype(int),
        "restaurant_freq": df["restaurant_id"].map(freq_counts).fillna(0),
        "dist_x_rain": df["distance_km"] * rainy,
        "city": df["city"], "weather": df["weather"], "payment_mode": df["payment_mode"],
        "cuisine": rest["cuisine"].to_numpy(), "distance_band": distance_band(df["distance_km"]),
    }, index=df.index)[FEATURES]


def make_preprocessor(linear: bool) -> ColumnTransformer:
    """Median impute + scale numeric; most-frequent impute + one-hot categorical (drop='first' for linear models)."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore",
                                                     sparse_output=False))])
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)],
                             verbose_feature_names_out=False)


def make_pipeline(estimator, freq_counts: dict, linear: bool) -> Pipeline:
    """build_features (with the training counts baked in) -> preprocessing -> estimator: the single code path."""
    return Pipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
                     ("prep", make_preprocessor(linear)), ("model", estimator)])


def eta_validation_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The one ETA validation split (80/20, seed 42) used for every val_rmse, the RF comparison and XGBoost early stopping."""
    return train_test_split(train, test_size=0.2, random_state=SEED)
