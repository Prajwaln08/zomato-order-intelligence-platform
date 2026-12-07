"""Part B Stage 1: delivery-time (ETA) regression.

Run from the repository root:  PYTHONPATH=. python scripts/partB_eta.py
Every choice uses 5-fold CV on the training set or the one ETA validation split; the test set is scored
once for the chosen model (the FINAL row) plus the baseline as a reporting figure.
"""

import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_validate,
)
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.cleaning import SEED
from src.features import (
    BAND_CUTS,
    CATEGORICAL,
    FEATURES,
    RAW_INPUTS,
    TARGET,
    build_features,
    distance_band,
    eta_validation_split,
    make_pipeline,
)
from src.report import md_table, write_section

REPORT, LOG, MODEL, META = (
    "reports/partB_eta_model.md",
    "experiments/experiment_log.csv",
    "models/eta_pipeline.joblib",
    "models/model_meta.json",
)
sha256 = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()

train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
y, y_test = train[TARGET], test[TARGET]
freq = train["restaurant_id"].value_counts().to_dict()  # no target involved: computed once on all of train
data_version = sha256("data/train.csv")
fit_part, val_part = eta_validation_split(train)
cv = KFold(5, shuffle=True, random_state=SEED)
runs, pipes, val_preds = [], {}, {}


def log_run(model: str, pipe, params: dict, notes: str, cv_scores: tuple[float, float] | None = None):
    """CV RMSE on train (unless given by a search) and val RMSE from a fit on the 80% part; returns that fitted
    pipeline."""
    if cv_scores is None:
        s = -cross_validate(pipe, train, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)["test_score"]
        cv_scores = (s.mean(), s.std())
    fitted = clone(pipe).fit(fit_part, fit_part[TARGET])
    run_id = f"R{len(runs) + 1:02d}"
    val_preds[run_id] = fitted.predict(val_part)
    pipes[run_id] = pipe
    runs.append(
        {
            "run_id": run_id,
            "model": model,
            "data_version": data_version,
            "params_json": json.dumps(params, sort_keys=True),
            "cv_rmse_mean": cv_scores[0],
            "cv_rmse_std": cv_scores[1],
            "val_rmse": root_mean_squared_error(val_part[TARGET], val_preds[run_id]),
            "test_rmse": None,
            "test_mae": None,
            "test_r2": None,
            "notes": notes,
        }
    )
    print(f"{run_id} {model:<22} cv {cv_scores[0]:.3f} ± {cv_scores[1]:.3f} | val {runs[-1]['val_rmse']:.3f}")
    return fitted


def search_scores(search, i: int | None = None) -> tuple[float, float]:
    r, i = search.cv_results_, search.best_index_ if i is None else i
    return -r["mean_test_score"][i], r["std_test_score"][i]


def strip(params: dict) -> dict:
    return {
        k.removeprefix("model__"): (
            round(float(v), 6) if isinstance(v, float) else int(v) if isinstance(v, np.integer) else v
        )
        for k, v in params.items()
    }


def grid_table(search, param: str) -> pd.DataFrame:
    r = search.cv_results_
    return pd.DataFrame(
        {
            param: r[f"param_model__{param}"].astype(float),
            "cv_rmse_mean": -r["mean_test_score"],
            "cv_rmse_std": r["std_test_score"],
        }
    )


# ---- task 1: baseline ------------------------------------------------------------------------
baseline = make_pipeline(DummyRegressor(strategy="mean"), freq, linear=True)
base_rmse = root_mean_squared_error(y_test, np.full(len(test), y.mean()))
target_rmse = 0.7 * base_rmse
print(f"baseline (train mean {y.mean():.3f}) test RMSE {base_rmse:.3f} -> 30% target: test RMSE <= {target_rmse:.3f}")
log_run("baseline_mean", baseline, {"strategy": "mean"}, "predicts the training mean; reference only")
write_section(
    REPORT,
    "baseline",
    f"Training-set mean delivery time: **{y.mean():.3f}** min. Baseline RMSE on the test set "
    f"(reporting figure only): **{base_rmse:.3f}** min. Success criterion: final test RMSE ≤ **{target_rmse:.3f}** min "
    "(30% lower).",
)

# ---- task 2: rank of the linear-family design matrix -------------------------------------
prep_lin = make_pipeline(LinearRegression(), freq, linear=True).fit(train, y).named_steps["prep"]
X = prep_lin.transform(build_features(train, freq))
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))
assert rank == X.shape[1] + 1, "linear design matrix is rank-deficient"
X_full = make_pipeline(None, freq, linear=False)[:-1].fit(train).transform(train)
rank_full = np.linalg.matrix_rank(np.column_stack([np.ones(len(X_full)), X_full]))
print(
    f"linear design matrix rank (with intercept): {rank} vs X.shape[1] + 1 = {X.shape[1] + 1} | full one-hot: "
    f"{rank_full} vs {X_full.shape[1] + 1}"
)
write_section(
    REPORT,
    "rank",
    f"Linear-family design matrix on the training set (drop='first', plus an intercept column): "
    f"rank **{rank}** = columns **{X.shape[1] + 1}** (full column rank, asserted). "
    f"For comparison, full one-hot encoding (every dummy kept, as the tree models use it) gives rank **{rank_full}** "
    f"for **{X_full.shape[1] + 1}** columns. Model features ({len(FEATURES)} before encoding): "
    + ", ".join(f"`{c}`" for c in FEATURES)
    + ".",
)

# ---- task 3: linear regression and KNN -------------------------------------------------------
lin = log_run("linear_regression", make_pipeline(LinearRegression(), freq, True), {}, "OLS, drop='first'")
full_lin = make_pipeline(LinearRegression(), freq, True).fit(train, y)
names, coef = full_lin.named_steps["prep"].get_feature_names_out(), full_lin.named_steps["model"].coef_
scale = pd.Series(
    full_lin.named_steps["prep"].named_transformers_["num"].named_steps["scale"].scale_,
    index=prep_lin.transformers_[0][2],
)
top = np.argsort(-np.abs(coef))[:3]
coef_tab = pd.DataFrame(
    {
        "feature": names[top],
        "coef_min_per_sd_or_vs_baseline": coef[top],
        "min_per_unit": [coef[i] / scale[n] if n in scale else coef[i] for i, n in zip(top, names[top])],
    }
)
cat = full_lin.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
baselines = {c: str(cats[0]) for c, cats in zip(CATEGORICAL, cat.categories_)}
print("top-3 linear coefficients:", dict(zip(coef_tab.feature, coef_tab.coef_min_per_sd_or_vs_baseline.round(3))))

knn_search = GridSearchCV(
    make_pipeline(KNeighborsRegressor(), freq, True),
    {"model__n_neighbors": list(range(3, 32, 2))},
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
).fit(train, y)
best_k = knn_search.best_params_["model__n_neighbors"]
log_run(
    "knn",
    make_pipeline(KNeighborsRegressor(n_neighbors=best_k), freq, True),
    {"n_neighbors": best_k},
    "k chosen by 5-fold CV over odd 3..31",
    search_scores(knn_search),
)
print(f"KNN best k = {best_k}")
write_section(
    REPORT,
    "linear_knn",
    "**KNN: mean 5-fold CV RMSE per k (training set, scaled features)**\n\n"
    + md_table(grid_table(knn_search, "n_neighbors").astype({"n_neighbors": int}))
    + f"\n\nChosen k = **{best_k}**.\n\n"
    "**Linear regression: three largest coefficients by absolute value** (numeric inputs are standardised, so the "
    "coefficient is "
    "minutes per one standard deviation; `min_per_unit` divides by the training standard deviation; a dummy is "
    "minutes relative to its baseline category)\n\n"
    + md_table(coef_tab, 3)
    + "\n\nBaseline categories (dropped dummies): "
    + ", ".join(f"{c} = `{b}`" for c, b in baselines.items())
    + ".",
)

# ---- task 4: Ridge, Lasso, ElasticNet ---------------------------------------------------------
reg = {}
for name, est, grid in [
    ("ridge", Ridge(), {"model__alpha": np.logspace(-3, 3, 13)}),
    ("lasso", Lasso(max_iter=20000), {"model__alpha": np.logspace(-4, 1, 11)}),
    (
        "elasticnet",
        ElasticNet(max_iter=20000),
        {"model__alpha": np.logspace(-4, 1, 11), "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]},
    ),
]:
    reg[name] = GridSearchCV(
        make_pipeline(est, freq, True), grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
    ).fit(train, y)
    best = reg[name].best_params_
    log_run(
        name,
        make_pipeline(clone(est).set_params(**{k.removeprefix("model__"): v for k, v in best.items()}), freq, True),
        strip(best),
        "exhaustive grid search, 5-fold CV" if name == "elasticnet" else "alpha by 5-fold CV (log grid)",
        search_scores(reg[name]),
    )
lasso = reg["lasso"].best_estimator_
zero = lasso.named_steps["prep"].get_feature_names_out()[lasso.named_steps["model"].coef_ == 0]
n_coef = len(lasso.named_steps["model"].coef_)
print(
    f"Lasso alpha {reg['lasso'].best_params_['model__alpha']:.4g}: {len(zero)} of {n_coef} coefficients exactly zero: "
    f"{list(zero)}"
)
en = reg["elasticnet"].cv_results_
en_tab = (
    pd.DataFrame(
        {
            "alpha": en["param_model__alpha"].astype(float),
            "l1_ratio": en["param_model__l1_ratio"].astype(float),
            "rmse": -en["mean_test_score"],
        }
    )
    .pivot(index="alpha", columns="l1_ratio", values="rmse")
    .reset_index()
)
en_tab.columns = ["alpha"] + [f"l1_ratio {c}" for c in en_tab.columns[1:]]
write_section(
    REPORT,
    "regularisation",
    "\n\n".join(
        [
            "**Ridge: mean 5-fold CV RMSE per alpha**",
            md_table(grid_table(reg["ridge"], "alpha")),
            "**Lasso: mean 5-fold CV RMSE per alpha**",
            md_table(grid_table(reg["lasso"], "alpha")),
            "**ElasticNet (exhaustive grid): mean 5-fold CV RMSE per alpha × l1_ratio**",
            md_table(en_tab),
            md_table(
                pd.DataFrame(
                    [
                        {"model": n, "chosen": json.dumps(strip(s.best_params_)), "cv_rmse_mean": -s.best_score_}
                        for n, s in reg.items()
                    ]
                )
            ),
            f"At the chosen alpha, Lasso sets **{len(zero)} of {n_coef}** coefficients exactly to zero: "
            + (", ".join(f"`{z}`" for z in zero) if len(zero) else "none")
            + ".",
        ]
    ),
)

# ---- task 5: random forest (OOB) and XGBoost (early stopping) on the ETA validation split ------
rf_params = {"n_estimators": 200, "min_samples_leaf": 10, "max_features": 0.5}
rf = log_run(
    "random_forest",
    make_pipeline(RandomForestRegressor(**rf_params, oob_score=True, n_jobs=-1, random_state=SEED), freq, False),
    rf_params,
    "size-capped forest; OOB on the 80% part",
)
rf_params2 = {"n_estimators": 200, "min_samples_leaf": 5, "max_features": 1.0}
log_run(
    "random_forest",
    make_pipeline(RandomForestRegressor(**rf_params2, n_jobs=-1, random_state=SEED), freq, False),
    rf_params2,
    "deeper leaves, all features per split",
)
rf_val_r2 = r2_score(val_part[TARGET], rf.predict(val_part))
oob_r2 = rf.named_steps["model"].oob_score_
print(f"random forest R²: OOB {oob_r2:.4f} vs ETA validation split {rf_val_r2:.4f}")

rf_names = rf.named_steps["prep"].get_feature_names_out()
X_val = rf.named_steps["prep"].transform(build_features(val_part, freq))
perm = permutation_importance(
    rf.named_steps["model"],
    X_val,
    val_part[TARGET],
    n_repeats=10,
    random_state=SEED,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
imp = pd.Series(rf.named_steps["model"].feature_importances_, index=rf_names).nlargest(5)
pim = pd.Series(perm.importances_mean, index=rf_names).nlargest(5)
importance = pd.DataFrame(
    {
        "rank": range(1, 6),
        "impurity_feature": imp.index,
        "impurity_importance": imp.values,
        "permutation_feature": pim.index,
        "permutation_rmse_increase_min": pim.values,
    }
)
print("RF top-5 impurity:", list(imp.index), "| permutation:", list(pim.index))

xgb_base = {
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": SEED,
    "n_jobs": -1,
}
es_prep = make_pipeline(None, freq, False)[:-1].fit(fit_part)
es_model = XGBRegressor(n_estimators=2000, early_stopping_rounds=50, **xgb_base).fit(
    es_prep.transform(fit_part),
    fit_part[TARGET],
    eval_set=[(es_prep.transform(val_part), val_part[TARGET])],
    verbose=False,
)
best_iter = es_model.best_iteration
xgb_es_params = {k: v for k, v in xgb_base.items() if k not in ("random_state", "n_jobs")} | {
    "n_estimators": best_iter + 1
}
print(
    f"XGBoost early stopping on the ETA validation split: best iteration {best_iter} (val RMSE "
    f"{es_model.best_score:.3f})"
)
log_run(
    "xgboost",
    make_pipeline(XGBRegressor(**xgb_base | {"n_estimators": best_iter + 1}), freq, False),
    xgb_es_params,
    f"n_estimators fixed at early-stopping best iteration {best_iter} + 1 (early stopping only on the validation-split "
    "fit)",
)
write_section(
    REPORT,
    "trees",
    md_table(
        pd.DataFrame(
            [
                {
                    "model": "random forest " + json.dumps(rf_params),
                    "oob_r2 (80% part)": oob_r2,
                    "val_r2 (ETA validation split)": rf_val_r2,
                }
            ]
        )
    )
    + "\n\nXGBoost with early stopping (patience 50, evaluated on the ETA validation split only): best iteration "
    f"**{best_iter}**, "
    f"validation RMSE **{es_model.best_score:.3f}** min.\n\n**Random forest: top-5 features by impurity and by "
    "permutation importance** "
    "(permutation on the ETA validation split, 10 repeats, increase in RMSE in minutes)\n\n" + md_table(importance),
)

# ---- task 6: randomised search for XGBoost (no early stopping inside CV) ----------------------
rs = RandomizedSearchCV(
    make_pipeline(XGBRegressor(random_state=SEED, n_jobs=1), freq, False),
    {
        "model__n_estimators": randint(150, 900),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__max_depth": randint(2, 7),
        "model__min_child_weight": randint(1, 10),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4),
        "model__reg_lambda": loguniform(0.1, 10),
    },
    n_iter=25,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    random_state=SEED,
    n_jobs=-1,
).fit(train, y)
for i in np.argsort(rs.cv_results_["rank_test_score"])[:3]:
    p = rs.cv_results_["params"][i]
    log_run(
        "xgboost",
        make_pipeline(
            XGBRegressor(random_state=SEED, n_jobs=-1, **{k.removeprefix("model__"): v for k, v in p.items()}),
            freq,
            False,
        ),
        strip(p),
        f"randomised search (25 configs), CV rank {rs.cv_results_['rank_test_score'][i]}",
        search_scores(rs, i),
    )

# ---- selection (lowest mean CV RMSE) and the single test evaluation ----------------------------
log = pd.DataFrame(runs)
chosen = log.loc[log["run_id"] != "R01"].sort_values("cv_rmse_mean").iloc[0]
final = clone(pipes[chosen.run_id]).fit(train, y)
pred = final.predict(test)
test_rmse, test_mae, test_r2 = (
    root_mean_squared_error(y_test, pred),
    mean_absolute_error(y_test, pred),
    r2_score(y_test, pred),
)
log = pd.concat(
    [
        log,
        pd.DataFrame(
            [
                chosen.to_dict()
                | {
                    "run_id": "FINAL",
                    "test_rmse": test_rmse,
                    "test_mae": test_mae,
                    "test_r2": test_r2,
                    "notes": f"{chosen.run_id} refit on all of train; test set scored once",
                }
            ]
        ),
    ],
    ignore_index=True,
)
os.makedirs("experiments", exist_ok=True)
log.to_csv(LOG, index=False, float_format="%.6f")
improvement = 1 - test_rmse / base_rmse
print(
    f"chosen {chosen.run_id} {chosen.model}: test RMSE {test_rmse:.3f}, MAE {test_mae:.3f}, R² {test_r2:.4f} | "
    f"{improvement:.1%} below baseline -> 30% target {'MET' if test_rmse <= target_rmse else 'NOT MET'}"
)
write_section(
    REPORT,
    "tuning",
    f"Experiment log: `{LOG}` ({len(log) - 1} runs + FINAL); `data_version` = SHA-256 of `data/train.csv` = "
    f"`{data_version}`.\n\n" + md_table(log.drop(columns=["data_version"]).fillna(""), 3),
)
write_section(
    REPORT,
    "final",
    md_table(
        pd.DataFrame(
            [
                {
                    "chosen_run": chosen.run_id,
                    "model": chosen.model,
                    "params": chosen.params_json,
                    "test_rmse": test_rmse,
                    "test_mae": test_mae,
                    "test_r2": test_r2,
                    "baseline_rmse": base_rmse,
                    "reduction_vs_baseline": f"{improvement:.1%}",
                    "target_met": bool(test_rmse <= target_rmse),
                }
            ]
        ),
        3,
    ),
)

# ---- task 7: residuals and segments on the test set --------------------------------------------
res = y_test - pred
band = distance_band(test["distance_km"])
seg = lambda key: (
    pd.DataFrame({"segment": key, "res": res, "sq": res**2, "late10": res > 10})
    .groupby("segment")
    .agg(
        orders=("res", "size"),
        rmse=("sq", lambda s: np.sqrt(s.mean())),
        residual_mean=("res", "mean"),
        residual_sd=("res", "std"),
        pct_over_10_min_late=("late10", lambda s: 100 * s.mean()),
    )
    .reset_index()
)
by_city = seg(test["city"].to_numpy())
by_band = (
    seg(band)
    .set_index("segment")
    .reindex(["short", "medium", "long", "unknown"])
    .rename(index={"unknown": "distance missing"})
    .reset_index()
)
print(f"test residuals: mean {res.mean():.3f}, sd {res.std():.3f}")
print("RMSE by distance band:", dict(zip(by_band.segment, by_band.rmse.round(3))))
write_section(
    REPORT,
    "residuals",
    f"Test residuals (actual − predicted): mean **{res.mean():.3f}** min, standard deviation **{res.std():.3f}** min; "
    f"MAE **{test_mae:.3f}** min.\n\n**By city**\n\n"
    + md_table(by_city, 3)
    + f"\n\n**By distance band** (short ≤ {BAND_CUTS[0]:g} km, medium {BAND_CUTS[0]:g}–{BAND_CUTS[1]:g} km, long > "
    f"{BAND_CUTS[1]:g} km; "
    "orders with a missing `distance_km` form their own row)\n\n" + md_table(by_band, 3),
)

# ---- task 8: artefact and serving metadata -------------------------------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(final, MODEL, compress=3)
size_mb, model_hash = os.path.getsize(MODEL) / 1e6, sha256(MODEL)
assert size_mb < 25, "model file over 25 MB"
reloaded = joblib.load(MODEL)
five = reloaded.predict(test.head(5))
assert np.allclose(five, pred[:5]), "reloaded pipeline predicts differently"
val_band = pd.DataFrame(
    {"band": distance_band(val_part["distance_km"]), "sq": (val_part[TARGET] - val_preds[chosen.run_id]) ** 2}
)
meta = json.loads(Path(META).read_text()) if os.path.exists(META) else {}
meta["eta"] = {
    "name": f"{chosen.model} ({chosen.run_id})",
    "version": model_hash[:12],
    "file": MODEL,
    "raw_inputs": RAW_INPUTS,
    "features": FEATURES,
    "val_rmse_by_band": val_band.groupby("band")["sq"].mean().pow(0.5).round(4).to_dict(),
}
Path(META).write_text(json.dumps(meta, indent=1))
print(
    f"saved {MODEL}: {size_mb * 1000:.1f} KB, SHA-256 {model_hash} | reload predicts 5 test rows: "
    f"{np.round(five, 2).tolist()}"
)
write_section(
    REPORT,
    "artefact",
    f"`{MODEL}`: **{size_mb * 1000:.1f} KB** (joblib, compress=3), SHA-256 `{model_hash}`; model version "
    f"`{model_hash[:12]}` recorded in `{META}`. Reloaded and used to predict the first five rows of `data/test.csv`: "
    + ", ".join(f"{v:.2f}" for v in five)
    + " min.",
)
print(f"report updated: {REPORT}")
