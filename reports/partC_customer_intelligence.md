# Part C: Customer intelligence

Produced by `PYTHONPATH=. python scripts/partC_customer_intelligence.py`. Sections between `AUTO` markers are written by the script; the prose around them is the analysis.

## 1. Segmentation: choosing K

The four behavioural columns of `customers.csv` are standardised: `monthly_orders`, `avg_order_value_inr`, `promo_share` and `late_night_share`. Without standardisation, the order value (hundreds of rupees) would dominate the shares (0 to 1). K-Means is then run with 10 initialisations and seed 42 for K = 2 to 7.

The Dunn index is computed from its definition over all 1,800 customers: the smallest distance between two customers in different clusters, divided by the largest distance between two customers in the same cluster. Higher is better: compact clusters that are far apart.

<!-- AUTO:kmeans -->
| K | wcss | dunn_index | wcss_drop_vs_previous_K |
|---|---|---|---|
| 2 | 3,587.0425 | 0.174 |  |
| 3 | 900.6426 | 0.3342 | 2,686.3999 |
| 4 | 811.7905 | 0.0108 | 88.8521 |
| 5 | 741.7513 | 0.0138 | 70.0392 |
| 6 | 702.1487 | 0.0282 | 39.6027 |
| 7 | 667.2131 | 0.0282 | 34.9356 |

Chosen K = **3**.
<!-- /AUTO:kmeans -->

**Choice: K = 3.** Both columns point to it.

- **WCSS:** WCSS always falls as K grows, so the question is where the fall stops paying off. Going from 2 to 3 clusters removes about 2,690 units of within-cluster spread (a 75% drop). Each further cluster removes fewer than 90 units. That is a sharp elbow at K = 3.
- **Dunn index:** the Dunn index peaks at K = 3 (0.33, about twice the K = 2 value). It then collapses to about 0.01–0.03 for K ≥ 4. A fourth cluster cuts through a natural group, so points in different clusters end up almost touching.

## 2. Segment profiles and PCA

<!-- AUTO:profiles -->
**Segment sizes and unscaled means**

| segment | customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---|---|---|---|---|---|
| 0 | 338 | 5.076 | 647.268 | 0.15 | 0.402 |
| 1 | 842 | 3.063 | 280.618 | 0.101 | 0.054 |
| 2 | 620 | 9.008 | 421.314 | 0.451 | 0.097 |

**PCA on the four standardised features**

| component | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1 |

Sum of ratios = 1.000000 (asserted 1 within 1e-6). Components needed for 95% of the variance: **3**.

**Cluster centroids in the first two principal components**

| segment | PC1 | PC2 |
|---|---|---|
| 0 | 1.434 | 2.2305 |
| 1 | -1.5106 | 0.0398 |
| 2 | 1.2697 | -1.27 |
<!-- /AUTO:profiles -->

**Segment names and actions**

Unscaled means are copied from the table above, so each segment's full profile and its action sit in one row.

| Segment | Business name | Customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | Recommended action |
|---|---|---|---|---|---|---|---|
| 1 (largest) | **Occasional budget diners** | 842 | 3.063 | 280.618 | 0.101 | 0.054 | Re-engagement: a "second order this month" nudge with a small free-delivery threshold to lift frequency without deep discounts. |
| 2 | **Frequent deal-seekers** | 620 | 9.008 | 421.314 | 0.451 | 0.097 | Move them from blanket discounts to a loyalty or subscription plan (for example free delivery for a monthly fee), which keeps frequency while cutting promo cost per order. |
| 0 (smallest) | **Late-night premium diners** | 338 | 5.076 | 647.268 | 0.15 | 0.402 | Operations: secure rider and restaurant capacity after 10 pm in their areas. Marketing: curated premium late-night menus rather than discounts, since they rarely use promos. |

**PCA results.** The first two principal components explain about 94% of the variance, and three are needed to pass 95%. The centroid table shows the three segments well apart in that plane:

- the budget segment sits on the negative PC1 side;
- the late-night segment sits high on PC2;
- the deal-seekers sit low on PC2.

**Limitations of PCA for these data.** PCA finds only linear combinations ranked by variance, and variance is not business relevance: a low-variance direction such as a small group's late-night habit can matter most commercially. Each component also mixes all four behaviours, so the axes have no direct business meaning and cannot be acted on the way the original columns can.

## 3–4. Abnormal-basket detection

<!-- AUTO:anomaly -->
Cleaned orders (train + test): **11,960**; missing numeric values imputed with the median. Injected anomalies from `anomaly_truth.csv` still present after cleaning: **120 of 120** (recall uses these).

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| (a) z-score, abs(z) > 3 on order_value_inr | 120 | 120 | 1 | 1 | 1 |
| (b) IQR rule on order_value_inr | 156 | 120 | 0.7692 | 1 | 0.8696 |
| (c) isolation forest, contamination 0.01 (5 features) | 120 | 117 | 0.975 | 0.975 | 0.975 |

**Isolation-forest sensitivity to the contamination setting**

| contamination | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| 0.005 | 60 | 60 | 1 | 0.5 | 0.6667 |
| 0.01 | 120 | 117 | 0.975 | 0.975 | 0.975 |
| 0.02 | 240 | 120 | 0.5 | 1 | 0.6667 |

Evidence for the z-score discussion: skewness of `order_value_inr` (all cleaned orders) **10.455** (Part A, training set: 10.576); mean **1019.2** INR and standard deviation **2721.5** INR, so |z| > 3 requires a basket above **9,184** INR; the smallest injected basket has z = **4.87**. Without the 120 injected baskets the mean would be 758.6 INR and the standard deviation 432.5 INR (|z| > 3 above **2,056** INR): the extremes inflate the standard deviation **6.3×** and raise the cut-off accordingly (masking).
<!-- /AUTO:anomaly -->

**Results.** On this data all three methods find the injected baskets.

- **IQR rule:** catches every anomaly but also flags 36 ordinary large baskets, because its upper fence sits inside the long natural right tail.
- **Isolation forest:** with contamination 0.01, it misses 3 and raises 3 false alarms.
- **Contamination sensitivity:** precision and recall trade off one-for-one. At 0.005 it flags only 60 orders, so recall halves. At 0.02 it flags 240, so precision halves. The setting must match the true anomaly rate, which is rarely known.

**Deployment choice** (at most 120 words)

Deploy the isolation forest at contamination 0.01. The table supports it: F1 0.975 (117 of 120 caught, 3 false alarms), within 0.025 of the z-score rule and above the IQR rule (0.870). The z-score rule's perfect score holds only because these baskets lie far out (z ≥ 4.87).

A z-score rule fails under strong skew, where the mean and standard deviation describe the bulk poorly, and under masking, where extremes inflate the standard deviation. Both conditions are present here: skewness 10.5 (10.6 in Part A), and the 120 extremes inflate the standard deviation 6.3×, lifting the cut-off from about INR 2,060 to INR 9,180, so moderately abnormal baskets would pass. The forest needs neither statistic.

## 5. Item-based collaborative filtering

Each rating's user is mean-centred using the user's training mean, and item-item cosine similarity is computed between the centred restaurant columns, with unrated entries as 0.

**Neighbour rule.** To predict user u's rating of restaurant i, the model takes the restaurants u rated in training that have **positive** similarity to i. It keeps the 10 with the highest similarity, with ties broken by the smaller `restaurant_id`. The prediction is u's mean + Σ(similarity × u's centred rating) / Σ|similarity|.

**Fallbacks.** If u has no positive neighbour, the prediction is u's mean. If u has no training rating at all, it is the global training mean.

The two RMSE values use the fit on the 80% training ratings. The top-5 lists use a refit on all ratings.

<!-- AUTO:cf -->
Ratings: **19,694** in a 3,000 × 80 user-restaurant matrix; sparsity = 1 − 19,694 / (3,000 × 80) = **0.9179**. Hold-out: 20% of ratings at random (seed 42): 15,755 training, 3,939 test ratings.

| predictor | test_rmse |
|---|---|
| (i) global training mean | 1.1751 |
| (ii) item-based CF (top-10 positive neighbours) | 1.0055 |

**Top-5 recommendations after refitting on all ratings** (restaurants the user has not rated anywhere in `interactions.csv`; ordered by predicted rating rounded to 6 decimals, ties → smaller `restaurant_id`)

| user_id | user_ratings | rank | restaurant_id | predicted_rating |
|---|---|---|---|---|
| 1 | 7 | 1 | 71 | 2.4691 |
| 1 | 7 | 2 | 58 | 2.3439 |
| 1 | 7 | 3 | 56 | 2.2886 |
| 1 | 7 | 4 | 46 | 2.2824 |
| 1 | 7 | 5 | 6 | 2.2787 |
| 2 | 6 | 1 | 42 | 4.7815 |
| 2 | 6 | 2 | 68 | 4.7236 |
| 2 | 6 | 3 | 10 | 4.6988 |
| 2 | 6 | 4 | 8 | 4.6801 |
| 2 | 6 | 5 | 59 | 4.6446 |
| 3 | 3 | 1 | 1 | 4 |
| 3 | 3 | 2 | 11 | 4 |
| 3 | 3 | 3 | 12 | 4 |
| 3 | 3 | 4 | 13 | 4 |
| 3 | 3 | 5 | 14 | 4 |
<!-- /AUTO:cf -->

**RMSE.** The item-based predictor has the lower test RMSE, about 14% below the global mean.

**Why it still beats the global mean despite sparsity.** The matrix is about 92% empty: a typical user has rated only 6 or 7 of the 80 restaurants. There is far too little data to learn each user–restaurant pair directly, but each restaurant column still collects about 250 ratings. Item-item similarities are therefore estimated from many users. Even a user with a handful of ratings borrows the signal of similar restaurants, while the global mean ignores both the user's level and their taste.

**The top-5 lists.**

- Users 1 and 2 match the reference run (71, 58, 56, 46, 6 and 42, 68, 10, 8, 59).
- User 3 has only three ratings (restaurants 2 and 39 rated 2, restaurant 28 rated 4; mean 2.67). For most candidate restaurants the only positive-similarity neighbour among them is restaurant 28, so the prediction collapses to that single rating, 4.0. Many restaurants tie at exactly 4.0, and the tie-break by smaller id produces the list 1, 11, 12, 13, 14. This is the reference list; the brief describes these values as "the user's mean of 4.0", but the user's mean is 2.67 and the 4.0 comes from the formula's single-neighbour term.
- This shows the weakness of item-based filtering for users with very few ratings. For them a popularity- or segment-based fallback would give more useful recommendations.
