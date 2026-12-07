"""Part E task 6: fairness by city at the served threshold, privacy classification of every data file,
human-oversight bands and the metric tables of both model cards (test set).

Run from the repository root:  PYTHONPATH=. python scripts/partE_responsible_ai.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score, root_mean_squared_error

from src.features import TARGET, distance_band
from src.report import md_table, write_section

REPORT, CARD_ETA, CARD_CANCEL = (
    "reports/partE_serving_and_responsible_ai.md",
    "docs/model_card_eta.md",
    "docs/model_card_cancel_risk.md",
)
D, Q, N = "direct identifier", "quasi-identifier", "non-identifying"
PRIVACY = {  # file -> column or key -> (class, reason)
    "orders.csv": {
        "order_id": (D, "unique per order and, in a real system, looked up to one customer's account"),
        "customer_id": (D, "points to one customer account on its own"),
        "restaurant_id": (Q, "with order_ts and city it narrows down where and when one person ate"),
        "order_ts": (Q, "exact time; with city and value it can single out an order"),
        "city": (Q, "coarse location; identifying only in combination"),
        "items": (N, "basket size shared by many orders"),
        "order_value_inr": (Q, "exact amount; matches a payment record when combined with time"),
        "distance_km": (Q, "distance from the restaurant hints at the delivery address"),
        "prep_time_min": (N, "kitchen attribute, says nothing about the customer"),
        "rider_load": (N, "operational load of the rider fleet"),
        "weather": (N, "public condition shared by everyone in the city"),
        "payment_mode": (N, "four values shared by many customers (a fairness proxy, not an identifier)"),
        "promo_used": (N, "binary flag shared by many orders"),
        "delivery_time_min": (N, "outcome of the delivery, not of the person"),
        "cancelled": (N, "outcome flag; does not point to anyone"),
        "refund_issued": (N, "outcome flag; does not point to anyone"),
    },
    "customers.csv": {
        "customer_id": (D, "points to one customer account on its own"),
        "city": (Q, "coarse location; identifying only in combination"),
        "monthly_orders": (Q, "behavioural profile; with the other shares it can be a fingerprint"),
        "avg_order_value_inr": (Q, "spending profile; identifying in combination"),
        "promo_share": (Q, "behavioural profile; identifying in combination"),
        "late_night_share": (Q, "behavioural habit; identifying in combination"),
    },
    "restaurants.csv": {
        c: (N, "attribute of a business, not of a person")
        for c in ("restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier")
    },
    "interactions.csv": {
        "user_id": (D, "points to one user account on its own"),
        "restaurant_id": (Q, "a user's set of restaurants is a taste fingerprint"),
        "rating": (Q, "rating histories re-identify people when matched to public reviews"),
    },
    "tickets.csv": {
        "ticket_id": (D, "in a real system each ticket is tied to the account that raised it"),
        "text": (Q, "free text can contain a name, phone, address or order number"),
        "category": (N, "one of six labels"),
    },
    "anomaly_truth.csv": {"order_id": (D, "same order_id as orders.csv")},
    "help_center.json": {"doc_id": (N, "policy document id"), "text": (N, "public policy text")},
    "golden_set.json": {
        "question": (N, "evaluation question written for the corpus"),
        "expected_doc_id": (N, "policy document id"),
    },
}
DERIVED = [
    "train.csv",
    "test.csv",
    "train_imputed.csv",
    "test_imputed.csv",
]  # Part A splits: orders.csv columns + one flag


def columns(file: str) -> list:
    path = Path("data") / file
    return list(json.loads(path.read_text())[0]) if file.endswith(".json") else list(pd.read_csv(path, nrows=0).columns)


def flag_rates(g: pd.DataFrame) -> dict:
    y, f = g["cancelled"].to_numpy(), g["flag"].to_numpy()
    tpr = f[y == 1].mean()
    return {
        "orders": len(g),
        "cancellations": int(y.sum()),
        "flagged": int(f.sum()),
        "selection_rate": f.mean(),
        "tpr": tpr,
        "tpr_std_error": np.sqrt(tpr * (1 - tpr) / y.sum()),
        "fpr": f[y == 0].mean(),
        "precision": y[f == 1].mean(),
    }


def by(df: pd.DataFrame, col: str, metrics) -> pd.DataFrame:
    return pd.DataFrame([{col: "all"} | metrics(df)] + [{col: k} | metrics(g) for k, g in df.groupby(col)])


cfg = json.loads(Path("models/cancel_threshold.json").read_text())
T, CALL, COST = cfg["threshold"], cfg["bands"]["call"], cfg["costs"]
test, train = pd.read_csv("data/test.csv"), pd.read_csv("data/train.csv")
assert test[TARGET].notna().all()
p = joblib.load("models/cancel_pipeline.joblib").predict_proba(test)[:, 1]
test = test.assign(
    p=p,
    flag=(p >= T).astype(int),
    eta=joblib.load("models/eta_pipeline.joblib").predict(test),
    distance_band=distance_band(test["distance_km"]),
)

# (i) fairness
fair = by(test, "city", flag_rates)
fair["train_cancellation_rate"] = fair.city.map(train.groupby("city").cancelled.mean()).fillna(train.cancelled.mean())
cities = fair[fair.city != "all"]
assert len(cities) == 5
sel, tpr = cities.selection_rate, cities.tpr
hi, lo = cities.loc[tpr.idxmax()], cities.loc[tpr.idxmin()]
gap_z = (hi.tpr - lo.tpr) / np.hypot(hi.tpr_std_error, lo.tpr_std_error)
measures = pd.DataFrame(
    [
        {
            "measure": "demographic parity difference (max - min selection rate)",
            "value": sel.max() - sel.min(),
            "rule": "reported",
        },
        {"measure": "equal-opportunity difference (max - min TPR)", "value": tpr.max() - tpr.min(), "rule": "reported"},
        {
            "measure": f"that TPR gap ({hi.city} - {lo.city}) in standard errors of the difference",
            "value": gap_z,
            "rule": "about 2 or more: unlikely from noise alone, but it is the largest of 10 city pairs",
        },
        {
            "measure": "selection ratio (min / max selection rate)",
            "value": sel.min() / sel.max(),
            "rule": "FLAGGED (below 0.80)" if sel.min() / sel.max() < 0.8 else "not flagged (at least 0.80)",
        },
    ]
)
payment = by(test, "payment_mode", flag_rates)
print(fair.round(4).to_string(index=False))
print(measures.round(4).to_string(index=False))
print(payment.round(4).to_string(index=False))
write_section(
    REPORT,
    "fairness",
    "\n\n".join(
        [
            f"Cancel-risk model on `data/test.csv` ({len(test):,} orders) at the served threshold **{T}**: flag = 1 "
            f"when P(cancel) ≥ {T}. "
            "Selection rate = flagged / orders; TPR = flagged cancellations / cancellations (with its binomial "
            "standard error, "
            "sqrt(TPR(1 − TPR) / cancellations)); FPR = flagged non-cancellations / non-cancellations; precision = "
            "cancellations among flagged. "
            "`train_cancellation_rate` is the city's cancellation rate in `data/train.csv`, which the model's city "
            "coefficient learned.",
            "**By city**\n\n" + md_table(fair, 4),
            "**Fairness measures across the five cities**\n\n" + md_table(measures, 4),
            "**Proxy check: the same rates by payment mode** (cash on delivery may correlate with income)\n\n"
            + md_table(payment, 4),
        ]
    ),
)

# (ii) privacy
for f in DERIVED:
    assert columns(f) == columns("orders.csv") + ["is_value_outlier"], f
assert all(columns(f) == list(PRIVACY[f]) for f in PRIVACY), "privacy table does not match the data files"
rows = [
    {"file": f, "column or key": c, "class": k, "reason": r}
    for f, cols in PRIVACY.items()
    for c, (k, r) in cols.items()
]
rows += [
    {
        "file": ", ".join(DERIVED),
        "column or key": "the 16 orders.csv columns",
        "class": "as in orders.csv",
        "reason": "Part A copies of orders.csv rows",
    },
    {
        "file": ", ".join(DERIVED),
        "column or key": "is_value_outlier",
        "class": N,
        "reason": "Part A audit flag on the order value",
    },
    {
        "file": "oos_questions.json (Part D)",
        "column or key": "question, type",
        "class": N,
        "reason": "hand-written out-of-scope test questions",
    },
]
privacy = pd.DataFrame(rows)
print(privacy["class"].value_counts().to_string())
write_section(
    REPORT,
    "privacy",
    f"{sum(map(len, PRIVACY.values()))} columns and keys of the six generated CSV files and two generated JSON files "
    "(asserted against the files on disk), plus the files later parts derive from them.\n\n" + md_table(privacy),
)

# (iv) human oversight
band = np.select([test.p < T, test.p < CALL], ["low", "medium"], "high")
action = {
    "low": ("no action", 0),
    "medium": ("proactive confirmation message", COST["fp"]),
    "high": ("human support call", COST["call"]),
}
over = pd.DataFrame(
    [
        {
            "band": b,
            "probability range": r,
            "action": action[b][0],
            "orders per 1,000": 1000 * (band == b).mean(),
            "cancellation rate in band": test.cancelled[band == b].mean(),
            "cost per action (INR)": action[b][1],
            "action cost per 1,000 orders (INR)": 1000 * (band == b).mean() * action[b][1],
        }
        for b, r in (("low", f"p < {T}"), ("medium", f"{T} ≤ p < {CALL}"), ("high", f"p ≥ {CALL}"))
    ]
)
over = pd.concat(
    [
        over,
        pd.DataFrame(
            [
                {
                    "band": "total",
                    "probability range": "",
                    "action": "",
                    "orders per 1,000": over["orders per 1,000"].sum(),
                    "cancellation rate in band": test.cancelled.mean(),
                    "cost per action (INR)": "",
                    "action cost per 1,000 orders (INR)": over["action cost per 1,000 orders (INR)"].sum(),
                }
            ]
        ),
    ]
)
print(over.round(4).to_string(index=False))
missed = 1000 * ((band == "low") & (test.cancelled == 1)).mean()
single_tier = 1000 * (band != "low").mean() * COST["fp"]
implication = (
    f"Cost implication: the two action bands cost INR {over.iloc[-1, -1]:,.0f} per 1,000 orders, INR "
    f"{over.iloc[-1, -1] - single_tier:,.0f} more "
    f"than sending only the confirmation message to every flagged order (INR {single_tier:,.0f}); the extra goes to "
    "the high band, where "
    f"{over.loc[2, 'cancellation rate in band']:.0%} of orders cancel. The low band still holds {missed:.1f} "
    "cancellations per 1,000 orders that no action "
    f"reaches (INR {missed * COST['fn']:,.0f} at INR {COST['fn']} each)."
)
print(implication)
write_section(
    REPORT,
    "oversight",
    f"Cut-offs from the Part B Stage 2 out-of-fold cost sweep on the training set (`models/cancel_threshold.json`: "
    f"confirm at {T}, call at {CALL}; costs INR {COST['fp']} per message and INR {COST['call']} per call). Volumes and "
    "rates are "
    f"from the {len(test):,} test orders.\n\n" + md_table(over, 2) + "\n\n" + implication,
)


# (iii) model-card metrics
def eta_metrics(g: pd.DataFrame) -> dict:
    return {
        "orders": len(g),
        "rmse_min": root_mean_squared_error(g[TARGET], g.eta),
        "mae_min": mean_absolute_error(g[TARGET], g.eta),
    }


def cancel_metrics(g: pd.DataFrame) -> dict:
    y, f = g["cancelled"], g["flag"]
    return {
        "orders": len(g),
        "cancellations": int(y.sum()),
        "pr_auc": average_precision_score(y, g.p),
        "roc_auc": roc_auc_score(y, g.p),
        "recall": f[y == 1].mean(),
        "precision": y[f == 1].mean(),
        "flagged_share": f.mean(),
    }


baseline = root_mean_squared_error(test[TARGET], np.full(len(test), train[TARGET].mean()))
write_section(
    CARD_ETA,
    "metrics",
    f"Test set, {len(test):,} orders. Baseline (training mean) RMSE {baseline:.3f} min.\n\n"
    + "**By city**\n\n"
    + md_table(by(test, "city", eta_metrics), 3)
    + "\n\n**By distance band** (unknown = distance missing)\n\n"
    + md_table(by(test, "distance_band", eta_metrics), 3),
)
write_section(
    CARD_CANCEL,
    "metrics",
    f"Test set, {len(test):,} orders, threshold {T}. PR-AUC no-skill level = cancellation rate "
    f"({test.cancelled.mean():.4f}).\n\n**By city**\n\n"
    + md_table(by(test, "city", cancel_metrics), 4)
    + "\n\n**By distance band** (unknown = distance missing)\n\n"
    + md_table(by(test, "distance_band", cancel_metrics), 4),
)
print(f"updated: {REPORT}, {CARD_ETA}, {CARD_CANCEL}")
