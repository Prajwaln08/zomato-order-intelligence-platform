# Part A — Data Foundation and Statistical Audit

Produced by `PYTHONPATH=. python scripts/partA_clean_and_audit.py`. Tables between `AUTO` markers are written by the script; the analysis around them is written by the author.

**Training-only rule.** The cleaned orders are split 80/20 (stratified on `cancelled`, seed 42) *before* any statistic is computed. Every outlier fence, median, mode, skewness, correlation and test statistic below comes from the training set. `data/test.csv` and `data/test_imputed.csv` were only flagged and imputed with values learned on the training set; they were never used to compute anything.

## 1. Cleaning log

Row count and missing cells (total over `distance_km`, `prep_time_min`, `rider_load`, `weather`) after each step. The outlier and imputation steps of task 4 are appended.

<!-- AUTO:cleaning_log -->
| step | rows | missing_cells |
|---|---|---|
| raw file | 12,400 | 1,245 |
| 1 remove exact duplicates | 12,000 | 1,200 |
| 2 standardise strings | 12,000 | 1,440 |
| 3 correct types | 12,000 | 1,440 |
| 4 remove impossible values | 11,960 | 1,437 |
| 4a split 80/20 + IQR outlier flag (train) | 9,568 | 1,148 |
| 4a split 80/20 + IQR outlier flag (test) | 2,392 | 289 |
| 4b impute with train medians / mode (train) | 9,568 | 0 |
| 4b impute with train medians / mode (test) | 2,392 | 0 |
<!-- /AUTO:cleaning_log -->

The counts change exactly where each step acts. Step 1 removes the 400 exact duplicates (missing cells fall by 45 because the duplicated rows carried their own gaps). Step 2 leaves the row count unchanged but raises missing cells by 240, because the text `NA` in `weather` becomes a true missing value. Step 3 only changes types: `order_value_inr` becomes a float and `order_ts` is parsed with one explicit format per layout (`%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`), so no day and month can be silently swapped. Step 4 removes the 40 impossible rows (25 with zero items, 15 with negative distance); three of them also had a missing cell. The remaining missing values are kept until after the split and then filled with training-set statistics.

## 2. Split, outlier flags and imputation

<!-- AUTO:split -->
| set | rows | cancelled | cancel_rate | value_outliers_flagged |
|---|---|---|---|---|
| train | 9,568 | 626 | 0.0654 | 124 |
| test | 2,392 | 157 | 0.0656 | 30 |

IQR fences learned on the training set: Q1 − 1.5·IQR = **-589.0**, Q3 + 1.5·IQR = **2059.0** INR. Flagged rows are kept.

| column | fill_value (train) |
|---|---|
| distance_km | 3.56 |
| prep_time_min | 18.2 |
| rider_load | 2 |
| weather | clear |
<!-- /AUTO:split -->

The split is stratified, so both sets keep the 6.5% cancellation rate. The lower IQR fence is negative, so in practice only unusually large baskets are flagged; the 120 injected abnormal baskets fall in this group. Flagged rows are kept because Part C must detect them. `data/train.csv` and `data/test.csv` keep their missing values (the Part B pipelines impute inside cross-validation); the `_imputed` files are used only for the statistics in this report.

## 3. Merge and aggregate tables

<!-- AUTO:merge -->
Merged rows: **9,568**; `left_only` rows: `_merge_restaurant` = 0, `_merge_customer` = 0.

**(a) Mean delivery time, order count and cancellation rate by city and weather**

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1,332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1,304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.418 | 1,249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.063 |
| Mumbai | clear | 51.4955 | 1,502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1,372 | 0.051 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

**(b) Share of orders with delivery_time_min above 60, by city**

| city | pct_over_60_min |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |
<!-- /AUTO:merge -->

Weather, not city, drives delivery time: in every city a clear-weather order takes about 51–52 minutes, rain adds about 6 minutes and heavy rain about 14. Heavy rain also roughly doubles or triples the cancellation rate (12–16% versus 5–7%). The share of orders above 60 minutes is almost the same in every city (29–31%).

## 4. NumPy recomputation

Mean delivery time (minutes) by city and weather, and the share of orders above 60 minutes, recomputed with Boolean masks and axis reductions (no loops over rows).

<!-- AUTO:numpy -->
| city | clear | rain | heavy_rain | pct_over_60 |
|---|---|---|---|---|
| Bengaluru | 51.683 | 57.9879 | 65.6164 | 30.2854 |
| Delhi | 51.3877 | 57.2132 | 64.7141 | 30.7197 |
| Hyderabad | 51.418 | 56.6504 | 65.8387 | 29.1979 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 | 30.1085 |
| Pune | 51.6214 | 57.2152 | 67.6938 | 30.0204 |

Maximum absolute difference vs the pandas tables: per-city percentage **0.00e+00**, 5×3 matrix **1.07e-13** (asserted < 1e-6).
<!-- /AUTO:numpy -->

## 5. Exploratory analysis

<!-- AUTO:eda -->
**Skewness (training set, imputed)**

| column | skew_raw | skew_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.073 |
| order_value_inr | 10.5761 | 0.6739 |

**Three features most correlated with delivery_time_min (Pearson, merged training set)**

| feature | pearson_r |
|---|---|
| distance_km | 0.782 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.331 |
<!-- /AUTO:eda -->

`delivery_time_min` is moderately right-skewed (0.72); a log transform makes it almost symmetric (−0.07). `order_value_inr` is extremely skewed (10.6) because of the injected abnormal baskets; after `log1p` the skew drops to 0.67. This is why Part B uses `log1p(order_value_inr)` as a model feature while the data itself is left unchanged.

Distance is by far the strongest linear driver of delivery time (r = 0.78). Kitchen preparation time follows (0.37), with the restaurant's average preparation time close behind (0.33). The actual `prep_time_min` is recorded only after cooking, so Part B uses the restaurant average (`avg_prep_min`), which is known when the estimate is shown.

## 6. Data-quality assessment

<!-- AUTO:quality -->
| dimension | defect | rows_affected | fixed_by |
|---|---|---|---|
| accuracy | items = 0 | 25 | step 4 |
| accuracy | negative distance_km (-1.0) | 15 | step 4 |
| completeness | empty distance_km / prep_time_min / rider_load cells | 1,200 | kept; imputed after the split (task 4) |
| completeness | weather stored as the text NA | 240 | step 2 (text NA to missing) |
| consistency | order_ts in DD/MM/YYYY HH:MM | 2,400 | step 3 |
| consistency | city with wrong case, stray spaces or 'Bangalore' | 1,438 | step 2 |
| consistency | order_value_inr stored as text (INR 1,240) | 1,200 | step 3 |
| timeliness | order_ts outside 2026-01-01 .. 2026-04-30 or in the future | 0 | none found |
<!-- /AUTO:quality -->

Accuracy and consistency defects were fixed by the cleaning steps shown. Completeness gaps in the numeric columns are kept until after the split and filled with training medians, so the test set never influences the fill values. No timestamp falls outside the stated window or in the future, so the timeliness check finds nothing (0 rows).

## 7. Hypothesis tests (imputed training set, α = 0.05)

<!-- AUTO:tests -->
**Normality check (Shapiro-Wilk, 500 random training rows per group, seed 42):** clear: W = 0.9658, p = 2.175e-09; rain: W = 0.9823, p = 9.232e-06. Both normal: **False** → test 1 uses the **Mann-Whitney U** on the full clear (n = 6,759) and rain (n = 2,053) groups, and test 2 uses the **Kruskal-Wallis H**.

Mean delivery time: clear **51.52** min, rain **57.47** min. City means (min): Bengaluru 54.11, Delhi 53.73, Hyderabad 53.51, Mumbai 54.00, Pune 54.17.

| test | statistic | p_value | alpha | decision | effect_size |
|---|---|---|---|---|---|
| 1 clear vs rain (Mann-Whitney U) | 5,216,525 | 3.270e-65 | 0.05 | reject H0 | rank-biserial r (positive = rain slower) = 0.248 |
| 2 five cities (Kruskal-Wallis H) | 2.9936 | 0.5589 | 0.05 | fail to reject H0 | epsilon squared = -0.0001 |
| 3 payment_mode × cancelled (chi-square) | 182.2249 | 2.917e-39 | 0.05 | reject H0 | Cramér's V = 0.138 |
| 4 mean delivery_time_min vs 60 min (one-sample z) | -40.8762 | < 1e-300 | 0.05 | reject H0 | x̄ − 60 = -6.083 min; 95% CI [53.625, 54.208] |

**Test 3: observed frequencies**

| payment_mode | completed (0) | cancelled (1) |
|---|---|---|
| card | 1,841 | 96 |
| cod | 1,574 | 247 |
| upi | 4,653 | 245 |
| wallet | 874 | 38 |

**Test 3: expected frequencies under independence**

| payment_mode | completed (0) | cancelled (1) |
|---|---|---|
| card | 1,810.27 | 126.73 |
| cod | 1,701.86 | 119.14 |
| upi | 4,577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

Cancellation rate by payment mode: card 0.0496, cod 0.1356, upi 0.0500, wallet 0.0417.

**Test 4: 95% confidence interval of mean delivery_time_min** (x̄ ± 1.96·s/√n, n = 9,568): x̄ = **53.917** min, CI = **[53.625, 54.208]** min. The matching two-sided one-sample z-test of H0: mean = 60 min gives z = **-40.88**, p = **< 1e-300** → reject H0 (60 min lies outside the interval).
<!-- /AUTO:tests -->

### Test write-up

**Test 1 — clear vs rain delivery time.**
H0: delivery times in clear and rainy weather come from the same distribution (no difference in typical delivery time). H1: they differ.
Choice of test: both Shapiro-Wilk samples reject normality (p < 0.05; delivery time is right-skewed), so the t-test assumption fails and the Mann-Whitney U test, which needs no normality, is used. Statistic U = 5,216,525, p = 3.3e-65 < 0.05 → reject H0.
Decision: rain makes deliveries measurably slower (about 6 minutes on average, a small-to-medium effect, rank-biserial r = 0.25), so the ETA shown to customers must account for weather.

**Test 2 — delivery time across the five cities.**
H0: delivery time has the same distribution in all five cities. H1: at least one city differs.
The normality check of test 1 argues against ANOVA, so the Kruskal-Wallis test is used. H = 2.99, p = 0.559 > 0.05 → fail to reject H0; the effect size is essentially zero.
Decision: there is no evidence that delivery speed depends on the city, so the business can use one delivery-time model and one delivery promise for all five cities; differences between cities come from weather, distance and load, not from the city itself.

**Test 3 — payment mode and cancellation.**
H0: payment mode and cancellation are independent. H1: they are associated.
χ² = 182.2 with 3 degrees of freedom, p = 2.9e-39 < 0.05 → reject H0. Cash-on-delivery orders are cancelled 13.6% of the time versus 4–5% for the other modes (observed 247 cancellations against 119 expected). Cramér's V = 0.14 is a small-to-moderate association.
Decision: cash-on-delivery orders are the riskiest group and are a natural target for proactive confirmation.
Why this is not causation: the test only shows that the two variables move together; customers who choose cash on delivery may differ in other ways (for example less commitment to the order or different basket sizes), so making them pay online would not necessarily remove the extra cancellations.

**Test 4 — 95% confidence interval of mean delivery time.**
x̄ = 53.917 min, 95% CI = [53.625, 54.208] min.
H0: the mean delivery time equals 60 minutes, the lateness line used in the share-over-60 table. H1: it differs from 60 minutes.
The one-sample z-test that matches the interval gives z = −40.88 and p < 1e-300 < 0.05 → reject H0; equivalently, 60 lies far outside the interval.
Decision: the average order arrives about 6 minutes before the 60-minute mark, so lateness is driven by the slow tail (rain, long distances), not by the typical order.
Interpretation: if we repeated the sampling many times, about 95% of intervals built this way would contain the true mean delivery time; it does **not** mean that 95% of individual orders arrive within this range (individual orders vary far more).

**Type I and Type II errors for test 1.**
A Type I error would be concluding that rain slows deliveries when in reality it does not, which would lead the business to inflate ETAs in rain for no reason. A Type II error would be missing a real slowdown in rain, which would lead to ETAs that are too optimistic on rainy days and to more late deliveries.
