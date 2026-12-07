"""Part E task 5: drift of the test set and of a deliberately shifted test set against the training data.

Run from the repository root:  PYTHONPATH=. python scripts/partE_drift.py
"""

import pandas as pd

from mlops.drift import drift_table, shift_test
from src.cleaning import SEED
from src.report import md_table, write_section

REPORT = "reports/partE_serving_and_responsible_ai.md"

train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
miss_train, miss_test = int(train.weather.isna().sum()), int(test.weather.isna().sum())
assert (miss_train, miss_test) == (193, 46), "unexpected missing-weather counts"
shifted, n_relabel = shift_test(test, SEED)
heavy_before, heavy_after = int((test.weather == "heavy_rain").sum()), int((shifted.weather == "heavy_rain").sum())
assert heavy_after == round(0.25 * len(test)), "heavy_rain is not 25% of the shifted rows"
print(
    f"missing weather: train {miss_train}/{len(train):,}, test {miss_test}/{len(test):,} | heavy_rain {heavy_before} "
    f"-> {heavy_after} of {len(test):,} ({n_relabel} relabelled)"
)

tables = {
    "(a) data/test.csv": drift_table(train, test),
    "(b) shifted test (distance + 4 km, heavy_rain 25%)": drift_table(train, shifted),
}
for name, t in tables.items():
    print(name)
    print(t.round(4).to_string(index=False))
assert tables["(a) data/test.csv"].psi.max() <= 0.2, "the unshifted test set shows significant drift"
assert tables["(b) shifted test (distance + 4 km, heavy_rain 25%)"].set_index("input").loc["distance_km", "psi"] > 0.2

write_section(
    REPORT,
    "drift",
    "\n\n".join(
        [
            f"Reference: `data/train.csv` ({len(train):,} rows; weather missing in {miss_train}). Missing numeric "
            "values are ignored. PSI uses 10 bins whose edges are the "
            "reference deciles, duplicate edges dropped (the `bins` column is the number actually used) and the outer "
            "edges left open so values beyond the "
            "training range are still counted; 1e-4 replaces an empty bin's share. Flags: PSI < 0.1 no drift, 0.1–0.2 "
            "monitor, > 0.2 significant drift. "
            f"Shifted copy: `distance_km` + 4 and {n_relabel} randomly chosen rows (seed 42) of the other weather "
            "values, missing included, relabelled "
            f"`heavy_rain`, taking it from {heavy_before} to {heavy_after} of {len(test):,} rows (25%)."
        ]
        + [f"**{name}**\n\n{md_table(t, 4)}" for name, t in tables.items()]
    ),
)
print(f"report updated: {REPORT}")
