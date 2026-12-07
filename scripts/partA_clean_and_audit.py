"""Part A: clean, validate, split, flag outliers, impute, merge, NumPy check, EDA and hypothesis tests.

Run from the repository root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
Every statistic below is computed on the training set only; the test set is only flagged and imputed
with values learned on the training set.
"""

import numpy as np
import pandas as pd

from src import audit
from src.cleaning import (
    CITIES,
    WEATHER,
    clean_orders,
    flag_outliers,
    impute_train_test,
    load_raw,
    missing_cells,
    split_orders,
    validate_clean,
)
from src.report import md_table, write_section

REPORT = "reports/partA_data_audit.md"
f4 = lambda v: f"{v:.4f}"
pv = lambda p: (
    "< 1e-300" if p == 0 else f"{p:.3e}" if p < 1e-4 else f"{p:.4f}"
)  # 0 only through floating-point underflow

# ---- tasks 2-3: clean and validate -----------------------------------------------------------
raw = load_raw()
clean, log = clean_orders(raw)
validate_clean(clean)
print(f"cleaned rows: {len(clean):,} (all task-3 assertions passed)")

# ---- task 4: split first, then outlier flags and imputation learned on train ----------------
train, test = split_orders(clean)
train, test, (lo, hi) = flag_outliers(train, test)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
n_out = (int(train["is_value_outlier"].sum()), int(test["is_value_outlier"].sum()))
log += [
    {"step": "4a split 80/20 + IQR outlier flag (train)", "rows": len(train), "missing_cells": missing_cells(train)},
    {"step": "4a split 80/20 + IQR outlier flag (test)", "rows": len(test), "missing_cells": missing_cells(test)},
]
train_imp, test_imp, fill = impute_train_test(train, test)
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)
log += [
    {
        "step": "4b impute with train medians / mode (train)",
        "rows": len(train_imp),
        "missing_cells": missing_cells(train_imp),
    },
    {
        "step": "4b impute with train medians / mode (test)",
        "rows": len(test_imp),
        "missing_cells": missing_cells(test_imp),
    },
]
print(
    f"split: train {len(train):,} / test {len(test):,} | cancel rate {train.cancelled.mean():.4f} / "
    f"{test.cancelled.mean():.4f}"
)
print(f"IQR fences (train): [{lo:.1f}, {hi:.1f}] INR | outliers flagged: train {n_out[0]}, test {n_out[1]}")
print(f"imputation values (train): {fill} | missing after imputation: 0")

write_section(REPORT, "cleaning_log", md_table(pd.DataFrame(log)))
write_section(
    REPORT,
    "split",
    md_table(
        pd.DataFrame(
            [
                {
                    "set": "train",
                    "rows": len(train),
                    "cancelled": int(train.cancelled.sum()),
                    "cancel_rate": train.cancelled.mean(),
                    "value_outliers_flagged": n_out[0],
                },
                {
                    "set": "test",
                    "rows": len(test),
                    "cancelled": int(test.cancelled.sum()),
                    "cancel_rate": test.cancelled.mean(),
                    "value_outliers_flagged": n_out[1],
                },
            ]
        )
    )
    + f"\n\nIQR fences learned on the training set: Q1 − 1.5·IQR = **{lo:.1f}**, Q3 + 1.5·IQR = **{hi:.1f}** INR. "
    "Flagged rows are kept.\n\n"
    + md_table(pd.DataFrame([{"column": k, "fill_value (train)": v} for k, v in fill.items()])),
)

# ---- task 5: merge + pandas tables --------------------------------------------------------
merged = audit.merge_reference(train_imp, pd.read_csv("data/restaurants.csv"), pd.read_csv("data/customers.csv"))
by_cw, pct60 = audit.pandas_tables(merged)
print(f"merge: {len(merged):,} rows, left_only restaurant/customer = 0/0")
write_section(
    REPORT,
    "merge",
    f"Merged rows: **{len(merged):,}**; `left_only` rows: `_merge_restaurant` = 0, `_merge_customer` = 0.\n\n"
    + "**(a) Mean delivery time, order count and cancellation rate by city and weather**\n\n"
    + md_table(by_cw)
    + "\n\n**(b) Share of orders with delivery_time_min above 60, by city**\n\n"
    + md_table(pct60.rename("pct_over_60_min").reset_index()),
)

# ---- task 6: NumPy recomputation -----------------------------------------------------------
pct_np, mat_np = audit.numpy_tables(
    train_imp[audit.TARGET].to_numpy(), train_imp["city"].to_numpy(str), train_imp["weather"].to_numpy(str)
)
mat_pd = (
    by_cw.pivot(index="city", columns="weather", values="mean_delivery_min")
    .reindex(index=CITIES, columns=WEATHER)
    .to_numpy()
)
diff_pct = np.abs(pct_np - pct60.reindex(CITIES).to_numpy()).max()
diff_mat = np.abs(mat_np - mat_pd).max()
assert diff_pct < 1e-6 and diff_mat < 1e-6, "NumPy and pandas disagree"
print(f"NumPy vs pandas max abs diff: pct-over-60 {diff_pct:.2e}, 5x3 matrix {diff_mat:.2e}")
write_section(
    REPORT,
    "numpy",
    md_table(
        pd.DataFrame(mat_np, columns=WEATHER)
        .assign(pct_over_60=pct_np)
        .rename_axis(None)
        .set_axis(CITIES)
        .reset_index(names="city")
    )
    + f"\n\nMaximum absolute difference vs the pandas tables: per-city percentage **{diff_pct:.2e}**, 5×3 matrix "
    f"**{diff_mat:.2e}** (asserted < 1e-6).",
)

# ---- task 7: EDA and data quality ------------------------------------------------------------
skew, corr, quality = audit.skewness_table(train_imp), audit.top_correlations(merged), audit.data_quality(raw, clean)
print("skewness raw/log1p:", {r.column: (round(r.skew_raw, 3), round(r.skew_log1p, 3)) for r in skew.itertuples()})
print("top-3 correlations with delivery_time_min:", dict(zip(corr.feature, corr.pearson_r.round(3))))
write_section(
    REPORT,
    "eda",
    "**Skewness (training set, imputed)**\n\n"
    + md_table(skew)
    + "\n\n**Three features most correlated with delivery_time_min (Pearson, merged training set)**\n\n"
    + md_table(corr),
)
write_section(REPORT, "quality", md_table(quality))

# ---- task 8: hypothesis tests ------------------------------------------------------------------
t1 = audit.weather_test(train_imp)
t2 = audit.city_test(train_imp, t1["normal"])
t3 = audit.payment_test(train_imp)
mean, ci_lo, ci_hi, z4, p4 = audit.mean_ci(train_imp[audit.TARGET])
decide = lambda p: "reject H0" if p < audit.ALPHA else "fail to reject H0"
print(f"test 1 {t1['test']}: stat {t1['statistic']:.1f}, p {pv(t1['p'])} -> {decide(t1['p'])}")
print(f"test 2 {t2['test']}: stat {t2['statistic']:.3f}, p {pv(t2['p'])} -> {decide(t2['p'])}")
print(f"test 3 chi-square: stat {t3['statistic']:.3f}, dof {t3['dof']}, p {pv(t3['p'])} -> {decide(t3['p'])}")
print(
    f"test 4 95% CI of mean delivery time: {mean:.3f} [{ci_lo:.3f}, {ci_hi:.3f}] min | z vs {audit.LATE_MIN} min "
    f"{z4:.2f}, p {pv(p4)} -> {decide(p4)}"
)

sw = "; ".join(f"{w}: W = {s:.4f}, p = {pv(p)}" for w, (s, p) in t1["shapiro"].items())
tests = pd.DataFrame(
    [
        {
            "test": f"1 clear vs rain ({t1['test']})",
            "statistic": t1["statistic"],
            "p_value": pv(t1["p"]),
            "alpha": audit.ALPHA,
            "decision": decide(t1["p"]),
            "effect_size": f"{t1['effect_name']} = {t1['effect']:.3f}",
        },
        {
            "test": f"2 five cities ({t2['test']})",
            "statistic": t2["statistic"],
            "p_value": pv(t2["p"]),
            "alpha": audit.ALPHA,
            "decision": decide(t2["p"]),
            "effect_size": f"{t2['effect_name']} = {t2['effect']:.4f}",
        },
        {
            "test": "3 payment_mode × cancelled (chi-square)",
            "statistic": t3["statistic"],
            "p_value": pv(t3["p"]),
            "alpha": audit.ALPHA,
            "decision": decide(t3["p"]),
            "effect_size": f"{t3['effect_name']} = {t3['effect']:.3f}",
        },
        {
            "test": f"4 mean delivery_time_min vs {audit.LATE_MIN} min (one-sample z)",
            "statistic": z4,
            "p_value": pv(p4),
            "alpha": audit.ALPHA,
            "decision": decide(p4),
            "effect_size": f"x̄ − {audit.LATE_MIN} = {mean - audit.LATE_MIN:.3f} min; 95% CI [{ci_lo:.3f}, {ci_hi:.3f}]",
        },
    ]
)
write_section(
    REPORT,
    "tests",
    "\n".join(
        [
            f"**Normality check (Shapiro-Wilk, 500 random training rows per group, seed 42):** {sw}. "
            f"Both normal: **{t1['normal']}** → test 1 uses the **{t1['test']}** on the full clear (n = "
            f"{t1['n'][0]:,}) and rain (n = {t1['n'][1]:,}) groups, "
            f"and test 2 uses the **{t2['test']}**.",
            "",
            f"Mean delivery time: clear **{t1['means'][0]:.2f}** min, rain **{t1['means'][1]:.2f}** min. "
            "City means (min): " + ", ".join(f"{c} {m:.2f}" for c, m in t2["means"].items()) + ".",
            "",
            md_table(tests),
            "",
            "**Test 3: observed frequencies**",
            "",
            md_table(t3["observed"].rename(columns={0: "completed (0)", 1: "cancelled (1)"}).reset_index()),
            "",
            "**Test 3: expected frequencies under independence**",
            "",
            md_table(t3["expected"].rename(columns={0: "completed (0)", 1: "cancelled (1)"}).reset_index(), 2),
            "",
            "Cancellation rate by payment mode: "
            + ", ".join(f"{k} {v:.4f}" for k, v in t3["cancel_rate"].items())
            + ".",
            "",
            f"**Test 4: 95% confidence interval of mean delivery_time_min** (x̄ ± 1.96·s/√n, n = {len(train_imp):,}): "
            f"x̄ = **{mean:.3f}** min, CI = **[{ci_lo:.3f}, {ci_hi:.3f}]** min. The matching two-sided one-sample "
            f"z-test of H0: mean = {audit.LATE_MIN} min "
            f"gives z = **{z4:.2f}**, p = **{pv(p4)}** → {decide(p4)} ({audit.LATE_MIN} min lies "
            f"{'outside' if not ci_lo <= audit.LATE_MIN <= ci_hi else 'inside'} the interval).",
        ]
    ),
)
print(f"report updated: {REPORT}")
