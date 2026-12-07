# Part B Stage 2: Cancellation-risk classifier

Produced by `PYTHONPATH=. python scripts/partB_cancel.py`. Sections between `AUTO` markers are written by the script; the prose around them is the analysis.

**Protocol.**

- **Split:** the Part A split. The features are the leak-free Stage 1 features from `build_features`, with `drop="first"` encoding for logistic regression and full one-hot encoding for tree models.
- **Training-set choices:** the model, the tree pruning and the decision threshold are all chosen with stratified 5-fold cross-validation on the training set (shuffled, seed 42, the same folds everywhere) or with its out-of-fold predictions.
- **Test set:** reports figures only after those choices are made.

**Business costs.**

- A missed cancellation (false negative) costs INR 120: a wasted rider dispatch.
- A flag on an order that would have completed (false positive) costs INR 15: a proactive confirmation.

## 9. Framing and imbalance

**Positive class (1):** the order is cancelled. **Negative class (0):** the order is completed. The model is used at the moment the order is placed.

<!-- AUTO:framing -->
| set | orders | cancelled (1) | completed (0) | positive_rate |
|---|---|---|---|---|
| train | 9,568 | 626 | 8,942 | 0.0654 |
| test | 2,392 | 157 | 2,235 | 0.0656 |

"Never cancelled" dummy classifier on the test set: accuracy **0.9344**, recall 0. No-skill precision-recall AUC = test positive rate = **0.0656** (training: 0.0654).
<!-- /AUTO:framing -->

**Why PR-AUC.** Accuracy is misleading because a model that never predicts a cancellation is already 93% accurate while catching none, and ROC-AUC is flattering because its false-positive rate is divided by thousands of easy completed orders. The precision-recall AUC is preferred because it measures only how well the rare cancellations are found and how clean the flags are, against a no-skill level equal to the positive rate (0.066).

## 10. Leakage audit with evidence

<!-- AUTO:logreg -->
**Leakage demonstration:** a logistic regression trained once with `refund_issued` and `delivery_time_min` added to the features reaches a test ROC-AUC of **0.9982** (reporting figure; the model is discarded).

**Logistic regression on the leak-free features, test set, threshold 0.5** (precision, recall and F1 recomputed from the confusion-matrix cells and asserted equal to scikit-learn)

| model | TN | FP | FN | TP | precision | recall | f1 | hand_precision | hand_recall | hand_f1 |
|---|---|---|---|---|---|---|---|---|---|---|
| logistic regression, default | 2,226 | 9 | 141 | 16 | 0.64 | 0.1019 | 0.1758 | 0.64 | 0.1019 | 0.1758 |
| logistic regression, class_weight='balanced' | 1,669 | 566 | 43 | 114 | 0.1676 | 0.7261 | 0.2724 | 0.1676 | 0.7261 | 0.2724 |

**Class prediction versus predicted probability for five test orders (default model)**

| order_id | actual | predict() class | predict_proba() P(cancel) |
|---|---|---|---|
| 111,855 | 0 | 0 | 0.02 |
| 111,172 | 0 | 0 | 0.1501 |
| 105,133 | 1 | 0 | 0.3496 |
| 104,808 | 1 | 0 | 0.4769 |
| 100,307 | 0 | 1 | 0.5975 |
<!-- /AUTO:logreg -->

**Why the leaky model scores so high.** With `refund_issued` and `delivery_time_min` added, the logistic regression reaches a near-perfect test ROC-AUC, far above the 0.78–0.81 of the honest models below.

- **`refund_issued`** is recorded after the outcome, and every cancelled order receives a refund, so it almost restates the label.
- **`delivery_time_min`** is only known once the order has been delivered, which never happens for an order that is cancelled.

Neither column exists when the order is placed, which is when the prediction is needed. A model that uses them looks excellent offline and is useless in production. Both are removed, and everything below uses the leak-free features.

**Leakage register for the cancellation model**

This extends the Stage 1 register. Columns marked "same as Stage 1" keep the reason given there.

| Column | Decision | Reason |
|---|---|---|
| `cancelled` | excluded | The target of this Stage. |
| `refund_issued` | excluded (**new evidence**) | Post-outcome; leaky test ROC-AUC shown above. |
| `delivery_time_min` | excluded (**new evidence**) | Post-outcome; unknown at order time and undefined for cancelled orders. |
| `order_id`, `customer_id` | excluded | Same as Stage 1: identifiers that would memorise rows or customers. |
| `restaurant_id`, `order_ts`, `order_value_inr` | excluded as raw columns | Same as Stage 1: used through the restaurant join and frequency, the hour features and `log_order_value`. |
| **`prep_time_min`** | **excluded** | Same decision as Stage 1. It is the actual kitchen time, measured only when the food is ready, after the moment of prediction. |
| **`rider_load`** | **kept** | Same decision as Stage 1. The orders already assigned to the rider are known when the order is placed. |

## 11. Logistic regression

The table above shows the logistic regression at the 0.5 threshold.

- **Default model.** It is cautious: it flags only 25 test orders. Its precision is high (0.64), but it catches only about 1 cancellation in 10.
- **Class-weighted model.** Weighting the classes inversely to their frequency raises the penalty on missed cancellations by about 14 times. The model then catches about 73% of cancellations, at the price of many more false alarms (precision 0.17).
- **Hand check.** Precision, recall and F1 recomputed from the TN/FP/FN/TP cells equal scikit-learn's values (asserted).

**Class versus probability.** The five-order table shows the difference between `predict()` and `predict_proba()`.

- `predict()` is simply the probability cut at 0.5. Two orders that were actually cancelled, with probabilities of 0.35 and 0.48, are still labelled 0.
- The probability carries the information. A threshold chosen by business cost, rather than the default 0.5, decides what is flagged (task 14).

## 12. Resampling inside the validation loop: five approaches

<!-- AUTO:compare -->
Stratified 5-fold CV on the training set (shuffle, seed 42; the same folds for every approach). Precision, recall and F1 at threshold 0.5; PR-AUC is average precision. `scale_pos_weight` = 14.2843 (negatives / positives in the training labels). XGBoost uses {"max_depth": 2, "learning_rate": 0.05, "n_estimators": 300, "subsample": 0.8, "colsample_bytree": 0.8}, shallow settings fixed by hand to limit overfitting and checked only with this training-set CV (the test set played no part); with the library defaults (depth 6, learning rate 0.3) its CV PR-AUC is only 0.1830 ± 0.0162 (overfitting the 626 positives). Sorted by mean PR-AUC.

| approach | precision | recall | f1 | pr_auc | roc_auc | pr_auc_fold_sd |
|---|---|---|---|---|---|---|
| (a) logistic regression | 0.521 | 0.0591 | 0.1059 | 0.2807 | 0.7903 | 0.0348 |
| (e) XGBoost, scale_pos_weight | 0.1654 | 0.6741 | 0.2655 | 0.2755 | 0.7852 | 0.0302 |
| (b) logistic regression, class weights | 0.1553 | 0.6965 | 0.2538 | 0.2741 | 0.788 | 0.0315 |
| (c) logistic regression + SMOTE (training folds only) | 0.1525 | 0.6758 | 0.2487 | 0.2715 | 0.7841 | 0.0334 |
| (d) random forest, class weights | 0.2003 | 0.5351 | 0.2911 | 0.2583 | 0.7766 | 0.039 |

Chosen by mean CV PR-AUC: **(a) logistic regression**. Gap to the runner-up ((e) XGBoost, scale_pos_weight): **0.0052**, which is **smaller than one fold standard deviation: a near-tie**; the stated criterion still decides.

The SMOTE approach is an `imblearn.pipeline.Pipeline` with steps `features → prep → smote → model`: during `cross_validate` the sampler runs only inside `fit` on each training fold; `predict_proba` on the validation fold (and later the test set) skips it.
<!-- /AUTO:compare -->

**Result.** Plain logistic regression has the highest mean PR-AUC, but all five approaches lie within one fold standard deviation of it. This is the near-tie the brief anticipates, and the stated criterion still picks (a).

**Why reweighting and resampling do not help.** Class weights and SMOTE leave the ranking of orders almost unchanged; PR-AUC and ROC-AUC barely move. What they change is the probability scale, which shifts the 0.5 cut. Because the threshold is chosen by cost in task 14 anyway, the reweighting brings no benefit, and the unweighted model keeps honest probabilities (see the reliability table).

**Why the trees trail.** The risk appears to build up smoothly and additively from distance, rider load, payment mode, weather, basket value and promo use. A linear model in log-odds captures that directly; trees must approximate it with steps. XGBoost becomes competitive only when kept shallow: with the library defaults it overfits the 626 positives badly.

## 13. Interpretable decision tree and pruning

<!-- AUTO:tree -->
| tree | depth | leaves | train_pr_auc | test_pr_auc | train_minus_test |
|---|---|---|---|---|---|
| unlimited depth | 21 | 744 | 1 | 0.0797 | 0.9203 |
| pruned {"max_depth": 4, "min_samples_leaf": 25} | 4 | 15 | 0.2136 | 0.2102 | 0.0034 |

Pruning settings chosen by stratified 5-fold CV PR-AUC on the training set over max_depth ∈ {2, 3, 4} × min_samples_leaf ∈ {10, 25, 50, 100, 200}. Train-test gap: **0.9203** unpruned → **0.0034** pruned.

Root-node Gini impurity: 1 − (p₁² + p₀²) with p₁ = 626/9568 = 0.065426 gives **0.1222916096**; library `tree_.impurity[0]` = **0.1222916096** (asserted equal within 1e-9).

**Pruned tree rules** (numeric thresholds are in standardised units; `weights: [completed, cancelled]` are training orders in the leaf)

```text
|--- distance_km <= 1.517
|   |--- payment_mode_cod <= 0.500
|   |   |--- log_order_value <= 0.661
|   |   |   |--- rider_load <= 0.361
|   |   |   |   |--- weights: [3617.000, 61.000] class: 0
|   |   |   |--- rider_load >  0.361
|   |   |   |   |--- weights: [1564.000, 82.000] class: 0
|   |   |--- log_order_value >  0.661
|   |   |   |--- rider_load <= 1.073
|   |   |   |   |--- weights: [1423.000, 92.000] class: 0
|   |   |   |--- rider_load >  1.073
|   |   |   |   |--- weights: [220.000, 44.000] class: 0
|   |--- payment_mode_cod >  0.500
|   |   |--- rider_load <= 1.784
|   |   |   |--- log_order_value <= 0.752
|   |   |   |   |--- weights: [1181.000, 102.000] class: 0
|   |   |   |--- log_order_value >  0.752
|   |   |   |   |--- weights: [232.000, 64.000] class: 0
|   |   |--- rider_load >  1.784
|   |   |   |--- log_order_value <= 0.321
|   |   |   |   |--- weights: [38.000, 15.000] class: 0
|   |   |   |--- log_order_value >  0.321
|   |   |   |   |--- weights: [17.000, 22.000] class: 1
|--- distance_km >  1.517
|   |--- rider_load <= 0.361
|   |   |--- payment_mode_cod <= 0.500
|   |   |   |--- log_order_value <= 0.585
|   |   |   |   |--- weights: [285.000, 22.000] class: 0
|   |   |   |--- log_order_value >  0.585
|   |   |   |   |--- weights: [104.000, 23.000] class: 0
|   |   |--- payment_mode_cod >  0.500
|   |   |   |--- log_order_value <= -0.137
|   |   |   |   |--- weights: [41.000, 6.000] class: 0
|   |   |   |--- log_order_value >  -0.137
|   |   |   |   |--- weights: [34.000, 18.000] class: 0
|   |--- rider_load >  0.361
|   |   |--- log_order_value <= -1.061
|   |   |   |--- weights: [34.000, 2.000] class: 0
|   |   |--- log_order_value >  -1.061
|   |   |   |--- cuisine_Pizza <= 0.500
|   |   |   |   |--- weights: [133.000, 54.000] class: 0
|   |   |   |--- cuisine_Pizza >  0.500
|   |   |   |   |--- weights: [19.000, 19.000] class: 0
```
<!-- /AUTO:tree -->

**Unpruned tree.** The unlimited tree memorises the training set: its training PR-AUC is 1.0, and its test PR-AUC is barely above no-skill. Each leaf holds one or a few orders, so its "probabilities" are 0 or 1 and say nothing about new orders.

**Pruned tree.** Limiting the depth and requiring a minimum number of orders per leaf closes the train-test gap almost completely, and the test PR-AUC rises.

**Reading the rules.** The rules read like an operations checklist. The only leaf where cancellations outnumber completions is a shorter cash-on-delivery order with a very busy rider and a larger basket. On the long-distance side of the first split, the riskiest leaves add either a busy rider or cash on delivery with a larger basket. Leaves with roughly as many cancellations as completions appear only where several of these combine. Even pruned, the tree is clearly weaker than the logistic regression. It is useful as an explanation aid, not as the production model.

## 14. Threshold tuning by business cost

<!-- AUTO:threshold -->
Out-of-fold probabilities for **(a) logistic regression** (`cross_val_predict`, the same stratified folds). Cost = (INR 120 × FN + INR 15 × FP) / orders × 1,000.

**Sweep, every fifth threshold shown** (the full 0.05–0.95 grid in steps of 0.01 is evaluated)

| threshold | cost_per_1000 | recall | precision | flagged |
|---|---|---|---|---|
| 0.05 | 6,687.918 | 0.77 | 0.134 | 3,596 |
| 0.1 | 5,551.317 | 0.577 | 0.203 | 1,782 |
| 0.15 | 5,599.916 | 0.439 | 0.265 | 1,039 |
| 0.2 | 5,971.467 | 0.327 | 0.317 | 646 |
| 0.25 | 6,332.044 | 0.246 | 0.369 | 417 |
| 0.3 | 6,559.365 | 0.195 | 0.445 | 274 |
| 0.35 | 6,772.575 | 0.157 | 0.505 | 194 |
| 0.4 | 7,012.437 | 0.121 | 0.51 | 149 |
| 0.45 | 7,266.409 | 0.085 | 0.51 | 104 |
| 0.5 | 7,445.13 | 0.059 | 0.5 | 74 |
| 0.55 | 7,526.651 | 0.046 | 0.537 | 54 |
| 0.6 | 7,630.121 | 0.032 | 0.513 | 39 |
| 0.65 | 7,788.462 | 0.01 | 0.429 | 14 |
| 0.7 | 7,794.732 | 0.008 | 0.556 | 9 |
| 0.75 | 7,793.165 | 0.008 | 0.625 | 8 |
| 0.8 | 7,827.655 | 0.003 | 0.667 | 3 |
| 0.85 | 7,838.629 | 0.002 | 1 | 1 |
| 0.9 | 7,851.171 | 0 | 0 | 0 |
| 0.95 | 7,851.171 | 0 | 0 | 0 |

Lowest OOF cost: threshold **0.13**, **INR 5494.9** per 1,000 orders (recall 0.492, precision 0.243). Flagging nobody would cost INR 7851.2; flagging everybody INR 14018.6.

**Test set at the fixed thresholds** (PR-AUC 0.3447, ROC-AUC 0.8086)

| threshold | TN | FP | FN | TP | flagged_per_1000 | precision | recall | f1 | cost_per_1000_INR |
|---|---|---|---|---|---|---|---|---|---|
| cost-chosen 0.13 | 1,990 | 245 | 76 | 81 | 136.288 | 0.248 | 0.516 | 0.335 | 5,349.08 |
| default 0.50 | 2,226 | 9 | 141 | 16 | 10.452 | 0.64 | 0.102 | 0.176 | 7,130.017 |
| flag nobody (reference) | 2,235 | 0 | 157 | 0 | 0 | 0 | 0 | 0 | 7,876.254 |

**Human-oversight cut-off:** the same OOF sweep with the false-positive cost set to an assumed INR 40 for a human call gives **0.31**. Bands: p < 0.13 no action; 0.13 ≤ p < 0.31 automated confirmation; p ≥ 0.31 human call.

**Cost sensitivity** (OOF predictions; best threshold and its cost for other cost assumptions)

| FN cost | FP cost | threshold | cost_per_1000 |
|---|---|---|---|
| 90 | 10 | 0.11 | 3,960.08 |
| 90 | 15 | 0.13 | 4,497.81 |
| 90 | 20 | 0.17 | 4,835.91 |
| 120 | 10 | 0.09 | 4,785.74 |
| 120 | 15 | 0.13 | 5,494.88 |
| 120 | 20 | 0.13 | 5,997.07 |
| 150 | 10 | 0.07 | 5,450.46 |
| 150 | 15 | 0.1 | 6,382.21 |
| 150 | 20 | 0.13 | 6,994.15 |

**Reliability of the predicted probabilities** (OOF, 10 equal-width bins; Brier score **0.0542**)

| probability_bin | orders | mean_predicted | observed_rate |
|---|---|---|---|
| (-0.001, 0.1] | 7,786 | 0.033 | 0.034 |
| (0.1, 0.2] | 1,136 | 0.139 | 0.137 |
| (0.2, 0.3] | 372 | 0.242 | 0.223 |
| (0.3, 0.4] | 125 | 0.343 | 0.368 |
| (0.4, 0.5] | 75 | 0.444 | 0.52 |
| (0.5, 0.6] | 35 | 0.544 | 0.486 |
| (0.6, 0.7] | 30 | 0.628 | 0.5 |
| (0.7, 0.8] | 6 | 0.771 | 0.5 |
| (0.8, 0.9] | 3 | 0.835 | 0.667 |
<!-- /AUTO:threshold -->

**Chosen threshold: 0.13.** Selecting the minimum-cost threshold on the training out-of-fold predictions gives 0.13, well below 0.5. This is expected: a missed cancellation costs 8 times as much as an unnecessary confirmation. For a calibrated model, flagging pays off as soon as p × 120 > (1 − p) × 15, which is p > 0.11.

**Test-set result.** On the test set, the fixed 0.13 threshold flags about 14% of orders and catches about half of the cancellations. It costs about **INR 5,350 per 1,000 orders**, against **INR 7,130** at the default 0.5 threshold, a saving of roughly INR 1,800 per 1,000 orders. Flagging nobody would cost about INR 7,876 on the same test orders (reference row).

**Sensitivity to the cost assumptions.** If the INR 120 / 15 assumptions are wrong, the best threshold moves only between 0.07 and 0.17. The cost-based threshold stays far below 0.5 in every scenario, so the decision is robust.

**Human oversight.** Repeating the sweep with an assumed INR 40 human call gives a second cut-off at 0.31. Orders between 0.13 and 0.31 get an automated confirmation, and orders at or above 0.31 get a human call. The INR 40 is an assumption, not a figure from the brief.

**Reliability.** Mean predicted probability and observed cancellation rate agree closely in the bins that hold almost all orders (below 0.4), and the Brier score is low. The plain logistic regression's probability can therefore be shown as a risk estimate. Above 0.5 the bins hold very few orders, so those rates are noisy.

## 15. Explanation with SHAP (XGBoost)

The chosen model is the logistic regression. For this task the XGBoost candidate (e) is fitted on the whole training set and explained with the tree explainer on the transformed test matrix.

<!-- AUTO:shap -->
**Global importance: five features with the highest mean |SHAP| (XGBoost, test set, log-odds units)**

| feature | mean_abs_shap |
|---|---|
| rider_load | 0.4705 |
| distance_km | 0.432 |
| payment_mode_cod | 0.426 |
| log_order_value | 0.4231 |
| promo_used | 0.2408 |

**Three test orders** (feature values are after preprocessing: numeric columns standardised, dummies 0/1; contributions in log-odds; additivity asserted: base + ΣSHAP = `predict(X, output_margin=True)` within 1e-4)

| order | order_id | raw order | P(cancel) | base_value (log-odds) | sum_shap | margin | additivity_error | top1 | top2 | top3 |
|---|---|---|---|---|---|---|---|---|---|---|
| highest risk | 107,570 | 10.66 km, load 3, cod, heavy_rain, INR 1353, promo 0 | 0.9657 | 0.0676 | 3.2708 | 3.3384 | 0 | distance_km = 2.4 → +0.948 | weather_heavy_rain = 1 → +0.816 | payment_mode_cod = 1 → +0.614 |
| near median | 104,375 | 4.71 km, load missing (imputed), card, rain, INR 323, promo 0 | 0.3054 | 0.0676 | -0.8891 | -0.8215 | 0 | log_order_value = -0.921 → -0.510 | payment_mode_cod = 0 → -0.335 | promo_used = -0.65 → +0.129 |
| lowest risk | 100,533 | 1.93 km, load 0, card, clear, INR 124, promo 0 | 0.0183 | 0.0676 | -4.0525 | -3.9849 | 0 | log_order_value = -2.18 → -1.422 | rider_load = -1.42 → -0.995 | rating = 2.13 → -0.632 |

**For comparison: the eight largest coefficients of the served logistic regression** (log-odds per standard deviation for a numeric feature, versus the baseline category for a dummy)

| feature | coefficient |
|---|---|
| payment_mode_cod | 1.254 |
| weather_heavy_rain | 1.153 |
| log_order_value | 0.873 |
| rider_load | 0.583 |
| distance_band_unknown | -0.496 |
| items | -0.481 |
| distance_km | 0.419 |
| distance_band_short | -0.399 |
<!-- /AUTO:shap -->

**Global importance.** The global ranking largely agrees with the pruned tree and with the logistic regression's largest coefficients (table above): rider load, distance, cash on delivery and basket value appear in all three. The logistic regression also weights heavy rain strongly and gives promo use less weight.

**Base value.** XGBoost was trained with `scale_pos_weight`, so its base value sits near log-odds 0, or probability 0.5. Its probabilities are inflated and are not calibrated cancellation rates. They are used here to rank and explain orders, not as risk figures.

**The three orders, as an operations manager would read them**

- **Highest risk (order 107570):** a trip of over 10 km in heavy rain, paid by cash on delivery with a busy rider, stacks every risk factor at once, so call the customer before dispatching.
- **Near the median (order 104375):** a medium-distance order in rain whose small basket and card payment pull the risk back down, so it sits in the middle of the pack and needs no special action.
- **Lowest risk (order 100533):** a short, very small card-paid order with a free rider in clear weather has nothing that suggests a cancellation.

## 16. Artefacts

<!-- AUTO:artefact -->
`models/cancel_pipeline.joblib`: **3.5 KB** (joblib, compress=3), SHA-256 `c4b89322560d918c7e4281b5516931597bb9ff572b74192ba591c5d99f90f310`, version `c4b89322560d` in `models/model_meta.json`; first step `build_features` with the training restaurant counts. `models/cancel_threshold.json`: threshold **0.13**, call cut-off **0.31**.
<!-- /AUTO:artefact -->

**Contents.** The saved pipeline is the unweighted logistic regression of approach (a), refit on the whole training set. Its first step is `build_features`, exactly as in Stage 1, so the API in Part E transforms requests with the same code and the same training counts.

**Security.** A joblib file can execute code when it is loaded. Never load a model file from an untrusted source.
