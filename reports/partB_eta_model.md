# Part B Stage 1: Delivery-time (ETA) regression

Produced by `PYTHONPATH=. python scripts/partB_eta.py`. Sections between `AUTO` markers are written by the script; the prose around them is the analysis.

**Protocol.** All choices (k, penalty strengths, hyperparameters, the final model) are made with 5-fold cross-validation on the training set (shuffled, seed 42) or on the one ETA validation split. The test set (2,392 orders) is scored once for the chosen model; the baseline's test RMSE is a reporting figure only.

## 1. Problem framing

The business wants to "show customers a delivery time they can trust". As an ML problem:

- **Target:** `delivery_time_min`, the minutes from order to delivery.
- **Problem type:** supervised regression, predicted at the moment the order is placed.
- **Metric:** RMSE in minutes. It is in the same unit the customer sees, and it penalises large misses more than small ones; large misses are the ones that break trust.
- **Baseline:** predict the training-set mean for every order.
- **Success criterion:** the final model must reduce test RMSE by at least 30% relative to the baseline.

<!-- AUTO:baseline -->
Training-set mean delivery time: **53.917** min. Baseline RMSE on the test set (reporting figure only): **14.750** min. Success criterion: final test RMSE ≤ **10.325** min (30% lower).
<!-- /AUTO:baseline -->

## 2. Features and leakage register

`src/features.py` holds `build_features(df, freq_counts)`, which produces the features below. Every saved pipeline runs it as its first step through `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`. A column transformer follows it, fitted on training data only:

- numeric columns: median imputation, then standard scaling;
- categorical columns: most-frequent imputation, then one-hot encoding with unknown categories ignored.

Linear-family models use `drop="first"`; tree models keep every dummy.

| Feature | Source |
|---|---|
| `items`, `distance_km`, `rider_load`, `promo_used` | raw order columns |
| `log_order_value` | log1p(`order_value_inr`) |
| `avg_prep_min`, `rating`, `price_tier`, `cuisine` | joined from `restaurants.csv` |
| `hour_sin`, `hour_cos`, `is_peak` (19 to 21 inclusive) | hour of `order_ts` |
| `restaurant_freq` | training-set order count of the restaurant (an unseen id gets 0) |
| `dist_x_rain` | interaction: `distance_km` × 1[weather is rain or heavy_rain] |
| `distance_band` | binned: short ≤ 3 km, medium 3–7 km, long > 7 km, or `unknown` when distance is missing |
| `city`, `weather`, `payment_mode` | raw categorical columns |

**Choices behind the features**

- **Frequency counts.** The restaurant counts come from `train["restaurant_id"].value_counts()`. They are computed once on the whole training set and stored inside the pickled pipeline. They use no target, so computing them once on the whole training set (rather than per cross-validation fold) cannot leak the outcome into training. They are never recomputed from new data.
- **`log_order_value`.** The roughly 120 extreme baskets were injected after the outcomes were generated. On the raw scale they would dominate linear and distance-based models. log1p needs no fitted statistic and does not change trees.
- **`distance_band = unknown`.** This keeps the "distance missing" signal instead of hiding it behind the median.

<!-- AUTO:rank -->
Linear-family design matrix on the training set (drop='first', plus an intercept column): rank **31** = columns **31** (full column rank, asserted). For comparison, full one-hot encoding (every dummy kept, as the tree models use it) gives rank **31** for **36** columns. Model features (18 before encoding): `items`, `distance_km`, `rider_load`, `promo_used`, `log_order_value`, `avg_prep_min`, `rating`, `price_tier`, `hour_sin`, `hour_cos`, `is_peak`, `restaurant_freq`, `dist_x_rain`, `city`, `weather`, `payment_mode`, `cuisine`, `distance_band`.
<!-- /AUTO:rank -->

With every dummy kept, the matrix is rank-deficient (rank below the column count; see above). The dummies of each categorical variable sum to the intercept column, so linear coefficients would not be identifiable. This is why the linear family uses `drop="first"`.

**Leakage register: `orders.csv` columns that are not model features**

| Column | Decision | Reason |
|---|---|---|
| `delivery_time_min` | excluded | The target itself. |
| `order_id` | excluded | A row identifier. It carries no causal information and would let a model memorise rows. |
| `cancelled` | excluded | An outcome recorded after the order, unknown when the estimate is shown. Delivery time is also undefined for an order that is never delivered. |
| `refund_issued` | excluded | Recorded after the order outcome. It is almost a copy of `cancelled`, so it would leak the future. |
| `customer_id` | excluded | An identifier with 1,800 levels. One-hot encoding would memorise individual customers and would not generalise to new ones. |
| `restaurant_id` | excluded as a raw column | Used only through the restaurant join (`avg_prep_min`, `rating`, `price_tier`, `cuisine`) and `restaurant_freq`. A raw id treated as a number has no meaning. |
| `order_ts` | excluded as a raw column | Used only through `hour_sin`, `hour_cos` and `is_peak`. A raw timestamp would not generalise beyond January to April. |
| `order_value_inr` | excluded as a raw column | Used as `log_order_value` (reason above). |
| **`prep_time_min`** | **excluded: not known when the estimate is shown** | This is the actual kitchen preparation time of this order. It is measured only when the food is ready, which is after the customer has seen the estimate. Using it would make offline RMSE look better than anything achievable in production. The restaurant's historical `avg_prep_min`, known in advance, is used instead. The cost is accepted: the order-level deviation from the restaurant average becomes unexplained error. |
| **`rider_load`** | **kept: known when the estimate is shown** | It counts the orders already assigned to the rider at order time. The dispatch system knows it when the estimate is computed. Missing values are imputed with the training median inside the pipeline. |

The derived column `is_value_outlier` (from Part A) is also not a feature. The Part E serving schema follows this register: requests carry `rider_load` and never `prep_time_min`. The drift monitor still tracks `prep_time_min` as a data input, marked "not a model feature".

## 3. Linear regression and k-nearest neighbours

<!-- AUTO:linear_knn -->
**KNN: mean 5-fold CV RMSE per k (training set, scaled features)**

| n_neighbors | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3 | 8.1692 | 0.1528 |
| 5 | 7.8149 | 0.2168 |
| 7 | 7.6479 | 0.2207 |
| 9 | 7.559 | 0.2537 |
| 11 | 7.5253 | 0.26 |
| 13 | 7.4947 | 0.2647 |
| 15 | 7.4875 | 0.2649 |
| 17 | 7.4971 | 0.2545 |
| 19 | 7.5103 | 0.2391 |
| 21 | 7.5271 | 0.2293 |
| 23 | 7.5432 | 0.2274 |
| 25 | 7.558 | 0.2223 |
| 27 | 7.5741 | 0.215 |
| 29 | 7.5963 | 0.2183 |
| 31 | 7.6244 | 0.2331 |

Chosen k = **15**.

**Linear regression: three largest coefficients by absolute value** (numeric inputs are standardised, so the coefficient is minutes per one standard deviation; `min_per_unit` divides by the training standard deviation; a dummy is minutes relative to its baseline category)

| feature | coef_min_per_sd_or_vs_baseline | min_per_unit |
|---|---|---|
| weather_heavy_rain | 13.905 | 13.905 |
| distance_km | 11.094 | 4.092 |
| weather_rain | 5.826 | 5.826 |

Baseline categories (dropped dummies): city = `Bengaluru`, weather = `clear`, payment_mode = `card`, cuisine = `Biryani`, distance_band = `long`.
<!-- /AUTO:linear_knn -->

**Reading the coefficients**

- **`weather_heavy_rain`:** holding everything else fixed, an order in heavy rain takes about 13.9 minutes longer than the same order in **clear** weather, the baseline category. This is a difference from clear weather, not an absolute effect.
- **`distance_km`:** each additional kilometre adds about 4.1 minutes, or about 11.1 minutes per standard deviation (2.7 km) of distance. `dist_x_rain` and the distance bands share part of the distance effect, so this is the slope for clear-weather orders within the same band.
- **`weather_rain`:** ordinary rain adds about 5.8 minutes compared with clear weather.

**KNN.** KNN is clearly worse than the linear model: its best CV RMSE is 7.49 min at k = 15, against 5.41 min. The target is close to an additive function of the inputs. A neighbour average blurs that structure, and its distances are diluted by many weak or irrelevant one-hot and numeric columns.

## 4. Regularisation

<!-- AUTO:regularisation -->
**Ridge: mean 5-fold CV RMSE per alpha**

| alpha | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 0.001 | 5.4089 | 0.1642 |
| 0.0032 | 5.4089 | 0.1642 |
| 0.01 | 5.4089 | 0.1642 |
| 0.0316 | 5.4089 | 0.1642 |
| 0.1 | 5.4089 | 0.1642 |
| 0.3162 | 5.4089 | 0.1642 |
| 1 | 5.4089 | 0.1642 |
| 3.1623 | 5.4089 | 0.1643 |
| 10 | 5.4097 | 0.1646 |
| 31.6228 | 5.4179 | 0.1655 |
| 100 | 5.4696 | 0.1685 |
| 316.2278 | 5.644 | 0.1745 |
| 1,000 | 5.9976 | 0.1827 |

**Lasso: mean 5-fold CV RMSE per alpha**

| alpha | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 0.0001 | 5.4089 | 0.1642 |
| 0.0003 | 5.4088 | 0.1642 |
| 0.001 | 5.4085 | 0.1642 |
| 0.0032 | 5.4077 | 0.1641 |
| 0.01 | 5.4067 | 0.1647 |
| 0.0316 | 5.4102 | 0.1667 |
| 0.1 | 5.4606 | 0.1707 |
| 0.3162 | 5.7786 | 0.1742 |
| 1 | 6.4877 | 0.1658 |
| 3.1623 | 8.674 | 0.1828 |
| 10 | 13.5031 | 0.313 |

**ElasticNet (exhaustive grid): mean 5-fold CV RMSE per alpha × l1_ratio**

| alpha | l1_ratio 0.1 | l1_ratio 0.3 | l1_ratio 0.5 | l1_ratio 0.7 | l1_ratio 0.9 |
|---|---|---|---|---|---|
| 0.0001 | 5.4089 | 5.4089 | 5.4089 | 5.4089 | 5.4089 |
| 0.0003 | 5.4089 | 5.4089 | 5.4088 | 5.4088 | 5.4088 |
| 0.001 | 5.4092 | 5.4089 | 5.4087 | 5.4086 | 5.4085 |
| 0.0032 | 5.4132 | 5.4113 | 5.4097 | 5.4086 | 5.4079 |
| 0.01 | 5.4437 | 5.4323 | 5.4221 | 5.4137 | 5.4081 |
| 0.0316 | 5.5724 | 5.5363 | 5.4979 | 5.4585 | 5.4233 |
| 0.1 | 5.8625 | 5.8011 | 5.7334 | 5.6508 | 5.5348 |
| 0.3162 | 6.5148 | 6.3672 | 6.217 | 6.0606 | 5.893 |
| 1 | 8.2941 | 7.9606 | 7.5851 | 7.1675 | 6.6946 |
| 3.1623 | 11.116 | 10.9282 | 10.6362 | 10.2093 | 9.3387 |
| 10 | 13.2802 | 13.4839 | 13.6479 | 13.7157 | 13.6446 |

| model | chosen | cv_rmse_mean |
|---|---|---|
| ridge | {"alpha": 1.0} | 5.4089 |
| lasso | {"alpha": 0.01} | 5.4067 |
| elasticnet | {"alpha": 0.003162, "l1_ratio": 0.9} | 5.4079 |

At the chosen alpha, Lasso sets **9 of 30** coefficients exactly to zero: `rating`, `hour_sin`, `restaurant_freq`, `city_Delhi`, `city_Mumbai`, `city_Pune`, `payment_mode_cod`, `payment_mode_wallet`, `cuisine_Pizza`.
<!-- /AUTO:regularisation -->

All three penalised models choose small penalties and land within 0.003 min of ordinary least squares. With 9,568 rows and 30 columns the model is not overfitting, so shrinkage adds little accuracy. Its value here is interpretability.

**What Lasso removes.** Lasso removes the restaurant rating, `restaurant_freq`, one of the two hour terms, three city dummies, two payment dummies and one cuisine dummy.

- A zeroed dummy means "not different from the baseline category". Delhi, Mumbai and Pune do not differ from Bengaluru, which agrees with the non-significant Kruskal-Wallis test in Part A.
- Similarly, cash-on-delivery and wallet orders are not slower than card orders.

**Why Lasso can zero a coefficient and Ridge cannot.** The L1 penalty λΣ|β| has a constant slope λ at every non-zero β. A coefficient whose contribution to the fit is weaker than λ is pushed all the way to zero, where the penalty has a corner. The L2 penalty λΣβ² has slope 2λβ, which vanishes as β approaches zero. Ridge therefore shrinks coefficients towards zero proportionally but never reaches it exactly.

## 5. Tree ensembles

<!-- AUTO:trees -->
| model | oob_r2 (80% part) | val_r2 (ETA validation split) |
|---|---|---|
| random forest {"n_estimators": 200, "min_samples_leaf": 10, "max_features": 0.5} | 0.8377 | 0.8342 |

XGBoost with early stopping (patience 50, evaluated on the ETA validation split only): best iteration **210**, validation RMSE **5.531** min.

**Random forest: top-5 features by impurity and by permutation importance** (permutation on the ETA validation split, 10 repeats, increase in RMSE in minutes)

| rank | impurity_feature | impurity_importance | permutation_feature | permutation_rmse_increase_min |
|---|---|---|---|---|
| 1 | distance_km | 0.4266 | distance_km | 5.7713 |
| 2 | distance_band_long | 0.1508 | avg_prep_min | 2.7023 |
| 3 | avg_prep_min | 0.1255 | dist_x_rain | 0.997 |
| 4 | dist_x_rain | 0.0767 | distance_band_long | 0.7807 |
| 5 | distance_band_short | 0.0722 | rider_load | 0.5971 |
<!-- /AUTO:trees -->

**OOB versus validation.** The out-of-bag R² and the R² on the untouched 20% validation split agree to within 0.004. OOB scoring is therefore a trustworthy free estimate of generalisation here, and the forest is not overfitting its training part.

**Trees versus linear models.** Both ensembles still trail the linear models by about 0.1 to 0.5 min of RMSE. Trees approximate the straight-line distance effect with steps, while the linear model captures it exactly.

**Why the two importance rankings differ.** Impurity importance is measured on the training data and credits every split. It favours continuous, many-valued features and splits redundant features (`distance_km` and the distance bands) between them. Permutation importance measures how much held-out RMSE rises when one feature is shuffled. A feature whose information is duplicated elsewhere therefore scores low, which is why `rider_load` appears there and `distance_band_short` does not.

## 6. Tuning, experiment log and the chosen model

**Searches**

- **Exhaustive grid searches** (5-fold CV): KNN's k; Ridge and Lasso alpha; ElasticNet over alpha × l1_ratio (55 configurations).
- **Randomised search** (5-fold CV): XGBoost, 25 sampled configurations over the number of trees, learning rate, depth, minimum child weight, subsampling, column sampling and L2 penalty. The searched estimator has no early stopping; early stopping is used only in the separate validation-split fit of task 5.

**Validation RMSE.** Every run's `val_rmse` comes from a fit on the 80% part, scored on the same ETA validation split.

**Selection.** The model with the lowest mean CV RMSE is chosen, refit on the whole training set, and only then scored on the test set (the FINAL row).

<!-- AUTO:tuning -->
Experiment log: `experiments/experiment_log.csv` (12 runs + FINAL); `data_version` = SHA-256 of `data/train.csv` = `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`.

| run_id | model | params_json | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 | notes |
|---|---|---|---|---|---|---|---|---|---|
| R01 | baseline_mean | {"strategy": "mean"} | 14.555 | 0.291 | 14.309 |  |  |  | predicts the training mean; reference only |
| R02 | linear_regression | {} | 5.409 | 0.164 | 5.419 |  |  |  | OLS, drop='first' |
| R03 | knn | {"n_neighbors": 15} | 7.487 | 0.265 | 7.389 |  |  |  | k chosen by 5-fold CV over odd 3..31 |
| R04 | ridge | {"alpha": 1.0} | 5.409 | 0.164 | 5.418 |  |  |  | alpha by 5-fold CV (log grid) |
| R05 | lasso | {"alpha": 0.01} | 5.407 | 0.165 | 5.41 |  |  |  | alpha by 5-fold CV (log grid) |
| R06 | elasticnet | {"alpha": 0.003162, "l1_ratio": 0.9} | 5.408 | 0.164 | 5.415 |  |  |  | exhaustive grid search, 5-fold CV |
| R07 | random_forest | {"max_features": 0.5, "min_samples_leaf": 10, "n_estimators": 200} | 5.873 | 0.175 | 5.825 |  |  |  | size-capped forest; OOB on the 80% part |
| R08 | random_forest | {"max_features": 1.0, "min_samples_leaf": 5, "n_estimators": 200} | 5.848 | 0.166 | 5.797 |  |  |  | deeper leaves, all features per split |
| R09 | xgboost | {"colsample_bytree": 0.8, "learning_rate": 0.05, "max_depth": 4, "n_estimators": 211, "subsample": 0.8} | 5.546 | 0.18 | 5.531 |  |  |  | n_estimators fixed at early-stopping best iteration 210 + 1 (early stopping only on the validation-split fit) |
| R10 | xgboost | {"colsample_bytree": 0.813636, "learning_rate": 0.042734, "max_depth": 2, "min_child_weight": 3, "n_estimators": 383, "reg_lambda": 0.473402, "subsample": 0.977164} | 5.504 | 0.184 | 5.499 |  |  |  | randomised search (25 configs), CV rank 1 |
| R11 | xgboost | {"colsample_bytree": 0.943976, "learning_rate": 0.076754, "max_depth": 2, "min_child_weight": 7, "n_estimators": 423, "reg_lambda": 7.90262, "subsample": 0.986253} | 5.512 | 0.18 | 5.516 |  |  |  | randomised search (25 configs), CV rank 2 |
| R12 | xgboost | {"colsample_bytree": 0.729281, "learning_rate": 0.047311, "max_depth": 2, "min_child_weight": 4, "n_estimators": 262, "reg_lambda": 0.134829, "subsample": 0.701566} | 5.524 | 0.179 | 5.528 |  |  |  | randomised search (25 configs), CV rank 3 |
| FINAL | lasso | {"alpha": 0.01} | 5.407 | 0.165 | 5.41 | 5.57 | 4.153 | 0.857 | R05 refit on all of train; test set scored once |
<!-- /AUTO:tuning -->

<!-- AUTO:final -->
| chosen_run | model | params | test_rmse | test_mae | test_r2 | baseline_rmse | reduction_vs_baseline | target_met |
|---|---|---|---|---|---|---|---|---|
| R05 | lasso | {"alpha": 0.01} | 5.57 | 4.153 | 0.857 | 14.75 | 62.2% | yes |
<!-- /AUTO:final -->

Lasso wins by a narrow margin over Ridge, ElasticNet and ordinary least squares. The four linear models are within one cross-validation standard deviation of each other. Lasso is the preferred tie-break anyway: it is the simplest model, with 9 of its 30 coefficients removed. The test RMSE of 5.57 min is about 62% below the 14.75 min baseline, so the 30% target is met. The validation RMSE (5.41) and the test RMSE (5.57) are close, which confirms that the selection did not overfit.

## 7. Residuals and segments (test set)

<!-- AUTO:residuals -->
Test residuals (actual − predicted): mean **0.011** min, standard deviation **5.571** min; MAE **4.153** min.

**By city**

| segment | orders | rmse | residual_mean | residual_sd | pct_over_10_min_late |
|---|---|---|---|---|---|
| Bengaluru | 518 | 5.321 | -0.001 | 5.327 | 2.124 |
| Delhi | 450 | 5.415 | 0.196 | 5.417 | 2.889 |
| Hyderabad | 426 | 5.424 | -0.061 | 5.43 | 1.878 |
| Mumbai | 525 | 5.412 | 0.21 | 5.413 | 4.381 |
| Pune | 473 | 6.244 | -0.307 | 6.244 | 3.594 |

**By distance band** (short ≤ 3 km, medium 3–7 km, long > 7 km; orders with a missing `distance_km` form their own row)

| segment | orders | rmse | residual_mean | residual_sd | pct_over_10_min_late |
|---|---|---|---|---|---|
| short | 950 | 4.35 | 0.117 | 4.351 | 1.474 |
| medium | 1,021 | 4.956 | -0.162 | 4.956 | 1.665 |
| long | 330 | 6.305 | 0.194 | 6.312 | 6.667 |
| distance missing | 91 | 14.078 | 0.192 | 14.155 | 20.879 |
<!-- /AUTO:residuals -->

**Does error spread grow with distance? Yes.** The residual standard deviation rises from about 4.4 min for short trips to 5.0 min for medium trips and 6.3 min for long trips. The share of orders arriving more than 10 minutes later than estimated rises from about 1.5% to 6.7%. The mean residual is close to zero in every band, so the model is unbiased but less certain for long trips.

**How to present the estimate.** Show it as a range whose width grows with distance, for example about ±4 min for short trips and about ±6 min for long ones. A single number would imply the same confidence for every order.

**By city.** Pune is the least precise city, with an RMSE of 6.2 min against about 5.3 to 5.4 min elsewhere.

**Orders with no recorded distance.** The 91 test orders without a distance are by far the weakest segment. Their RMSE is about 14 min, roughly the baseline's error, and about one in five arrives more than 10 minutes late. The pipeline can only impute the median distance, and distance is the strongest driver of delivery time.

**In business language.** A typical estimate is off by about 4 minutes (MAE 4.2 min), and about 95% of orders arrive within roughly ±11 minutes of the estimate.

**Limitations.** The model cannot know the actual kitchen time or the live road and rider situation, so about 5 to 6 minutes of error remains irreducible with the inputs available at order time. It is least reliable when the distance is missing: such orders should get a wide range or a "time to be confirmed" message rather than a confident number, and fixing missing distances upstream would help more than any model change.

## 8. Artefact

<!-- AUTO:artefact -->
`models/eta_pipeline.joblib`: **3.4 KB** (joblib, compress=3), SHA-256 `b278ef75332702680ad5da73c29769656e7479ca91bce93c03344f200899c7d9`; model version `b278ef753327` recorded in `models/model_meta.json`. Reloaded and used to predict the first five rows of `data/test.csv`: 49.98, 58.97, 57.49, 37.48, 58.17 min.
<!-- /AUTO:artefact -->

The file is a compressed scikit-learn pipeline: `build_features` with the training restaurant counts, then the fitted column transformer, then the Lasso model. It is far below the 25 MB limit because a linear model stores only 30 coefficients and an intercept.

**Security.** A joblib or pickle model file can execute arbitrary code when it is loaded. A model file must never be loaded from an untrusted source; only load files produced by this repository's own script, and check the SHA-256 above before loading.
