"""Part C: customer segmentation, abnormal-basket detection and item-based recommendation.

Run from the repository root:  PYTHONPATH=. python scripts/partC_customer_intelligence.py
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.anomaly import (
    IFOREST_FEATURES,
    iforest_flags,
    iqr_flags,
    score_against_truth,
    zscore_flags,
)
from src.cleaning import SEED
from src.recommender import ItemCF
from src.report import md_table, write_section
from src.segmentation import kmeans_sweep

REPORT = "reports/partC_customer_intelligence.md"
BEHAVIOUR = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
K = 3  # chosen from the K table below (elbow in WCSS and the highest Dunn index)

# ---- task 1: K-Means sweep ------------------------------------------------------------------------
customers = pd.read_csv("data/customers.csv")
Xc = StandardScaler().fit_transform(customers[BEHAVIOUR])
ktab, models = kmeans_sweep(Xc)
ktab["wcss_drop_vs_previous_K"] = -ktab.wcss.diff()
assert ktab.loc[ktab.dunn_index.idxmax(), "K"] == K, "chosen K no longer has the highest Dunn index"
print("K sweep:", {int(r.K): (round(r.wcss, 1), round(r.dunn_index, 4)) for r in ktab.itertuples()})
write_section(REPORT, "kmeans", md_table(ktab.astype(object).fillna(""), 4) + f"\n\nChosen K = **{K}**.")

# ---- task 2: profiles and PCA ---------------------------------------------------------------------
km = models[K]
customers["segment"] = km.labels_
prof = (
    customers.groupby("segment")
    .agg(customers=("customer_id", "size"), **{c: (c, "mean") for c in BEHAVIOUR})
    .reset_index()
)
print("segment profiles:\n", prof.round(2).to_string(index=False))
pca = PCA().fit(Xc)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6, "explained-variance ratios do not sum to 1"
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
cent = pca.transform(km.cluster_centers_)[:, :2]
print(f"PCA explained variance {np.round(evr, 4).tolist()} | components for 95%: {n95}")
write_section(
    REPORT,
    "profiles",
    "**Segment sizes and unscaled means**\n\n"
    + md_table(prof, 3)
    + "\n\n**PCA on the four standardised features**\n\n"
    + md_table(
        pd.DataFrame(
            {
                "component": [f"PC{i + 1}" for i in range(len(evr))],
                "explained_variance_ratio": evr,
                "cumulative": np.cumsum(evr),
            }
        )
    )
    + f"\n\nSum of ratios = {evr.sum():.6f} (asserted 1 within 1e-6). Components needed for 95% of the variance: "
    f"**{n95}**.\n\n"
    + "**Cluster centroids in the first two principal components**\n\n"
    + md_table(pd.DataFrame({"segment": range(K), "PC1": cent[:, 0], "PC2": cent[:, 1]})),
)

# ---- tasks 3-4: anomaly detection on the cleaned orders (train + test) -----------------------------
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
orders[IFOREST_FEATURES] = orders[IFOREST_FEATURES].fillna(orders[IFOREST_FEATURES].median())
truth = pd.read_csv("data/anomaly_truth.csv").order_id
is_true = orders.order_id.isin(truth).to_numpy()
value = orders["order_value_inr"]
methods = {
    "(a) z-score, abs(z) > 3 on order_value_inr": zscore_flags(value),
    "(b) IQR rule on order_value_inr": iqr_flags(value),
    "(c) isolation forest, contamination 0.01 (5 features)": iforest_flags(orders[IFOREST_FEATURES], 0.01),
}
anom = pd.DataFrame([{"method": m} | score_against_truth(f, is_true) for m, f in methods.items()])
cont = pd.DataFrame(
    [
        {"contamination": c} | score_against_truth(iforest_flags(orders[IFOREST_FEATURES], c), is_true)
        for c in (0.005, 0.01, 0.02)
    ]
)
skew = stats.skew(value)
skew_part_a = stats.skew(pd.read_csv("data/train_imputed.csv")["order_value_inr"])  # the Part A skewness-table figure
z_in = (value - value.mean()) / value.std()
print(
    f"orders {len(orders):,}; truth ids present {int(is_true.sum())} of {len(truth)} | value skew {skew:.3f}; mean "
    f"{value.mean():.1f}, sd {value.std():.1f}"
)
print(anom.round(4).to_string(index=False))
print(cont.round(4).to_string(index=False))
write_section(
    REPORT,
    "anomaly",
    f"Cleaned orders (train + test): **{len(orders):,}**; missing numeric values imputed with the median. "
    f"Injected anomalies from `anomaly_truth.csv` still present after cleaning: **{int(is_true.sum())} of "
    f"{len(truth)}** (recall uses these).\n\n"
    + md_table(anom, 4)
    + "\n\n**Isolation-forest sensitivity to the contamination setting**\n\n"
    + md_table(cont, 4)
    + f"\n\nEvidence for the z-score discussion: skewness of `order_value_inr` (all cleaned orders) **{skew:.3f}** "
    f"(Part A, training set: {skew_part_a:.3f}); "
    f"mean **{value.mean():.1f}** INR and standard deviation **{value.std():.1f}** INR, so |z| > 3 requires a basket "
    "above "
    f"**{value.mean() + 3 * value.std():,.0f}** INR; the smallest injected basket has z = "
    f"**{z_in[is_true].min():.2f}**. "
    f"Without the {int(is_true.sum())} injected baskets the mean would be {value[~is_true].mean():.1f} INR and the "
    "standard deviation "
    f"{value[~is_true].std():.1f} INR (|z| > 3 above **{value[~is_true].mean() + 3 * value[~is_true].std():,.0f}** "
    "INR): the extremes inflate the "
    f"standard deviation **{value.std() / value[~is_true].std():.1f}×** and raise the cut-off accordingly (masking).",
)

# ---- task 5: item-based collaborative filtering ------------------------------------------------------
ratings = pd.read_csv("data/interactions.csv")
n_users, n_items = int(ratings.user_id.max()), int(ratings.restaurant_id.max())
sparsity = 1 - len(ratings) / (n_users * n_items)
tr, te = train_test_split(ratings, test_size=0.2, random_state=SEED)
cf = ItemCF(n_users, n_items).fit(tr)
groups = te.groupby("user_id")
pred = np.concatenate([cf.predict_user(u, g.restaurant_id.to_numpy()) for u, g in groups])
actual = np.concatenate([g.rating.to_numpy() for _, g in groups])
rmse_global = np.sqrt(((actual - tr.rating.mean()) ** 2).mean())
rmse_item = np.sqrt(((actual - pred) ** 2).mean())
assert rmse_item < rmse_global, "item-based CF is not better than the global mean"
print(
    f"ratings {len(ratings):,}, {n_users} users x {n_items} restaurants, sparsity {sparsity:.4f} | test RMSE global "
    f"{rmse_global:.4f} vs item-based {rmse_item:.4f}"
)
full = ItemCF(n_users, n_items).fit(ratings)
tops = []
for u in (1, 2, 3):
    t = full.top_n(u)
    print(
        f"user {u} ({int(full.rated[u - 1].sum())} ratings, mean {full.user_mean[u - 1]:.3f}): top-5 "
        f"{t.restaurant_id.tolist()}"
    )
    tops.append(
        t.assign(user_id=u, rank=range(1, 6), user_ratings=int(full.rated[u - 1].sum()))[
            ["user_id", "user_ratings", "rank", "restaurant_id", "predicted_rating"]
        ]
    )
write_section(
    REPORT,
    "cf",
    f"Ratings: **{len(ratings):,}** in a {n_users:,} × {n_items} user-restaurant matrix; sparsity = 1 − "
    f"{len(ratings):,} / ({n_users:,} × {n_items}) = "
    f"**{sparsity:.4f}**. Hold-out: 20% of ratings at random (seed 42): {len(tr):,} training, {len(te):,} test "
    "ratings.\n\n"
    + md_table(
        pd.DataFrame(
            [
                {"predictor": "(i) global training mean", "test_rmse": rmse_global},
                {"predictor": "(ii) item-based CF (top-10 positive neighbours)", "test_rmse": rmse_item},
            ]
        )
    )
    + "\n\n**Top-5 recommendations after refitting on all ratings** (restaurants the user has not rated anywhere in "
    "`interactions.csv`; "
    "ordered by predicted rating rounded to 6 decimals, ties → smaller `restaurant_id`)\n\n"
    + md_table(pd.concat(tops), 4),
)
print(f"report updated: {REPORT}")
