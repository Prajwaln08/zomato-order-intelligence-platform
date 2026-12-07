"""Part D task 1: zero-shot versus few-shot ticket triage with the local model on the same 100 sampled tickets.

Run from the repository root:  PYTHONPATH=. python scripts/partD_triage.py
"""

import re

import numpy as np
import pandas as pd

from app.assistant import LABELS, PROMPTS, classify_ticket
from app.llm import MODEL_ID
from src.report import md_table, write_section

REPORT = "reports/partD_support_assistant.md"

tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)
examples = re.findall(r"^Ticket: (.+)\n\{", PROMPTS["triage_few_shot"], re.M)
assert len(examples) == 6 and not set(examples) & set(sample.text), (
    "a few-shot example text occurs in the evaluation sample"
)
print(
    f"few-shot examples: {len(examples)}, none of their texts among the {sample.text.nunique()} distinct texts of the "
    "100 evaluation tickets (asserted)"
)

sections, summary = [], []
for name in ("triage_zero_shot", "triage_few_shot"):
    pred = np.array([classify_ticket(t, PROMPTS[name]) or "INVALID" for t in sample.text], dtype=object)
    y = sample.category.to_numpy()
    valid = pred != "INVALID"
    per_class = pd.DataFrame(
        [
            {
                "category": c,
                "support": int((y == c).sum()),
                "predicted": int((pred == c).sum()),
                "precision": ((pred == c) & (y == c)).sum() / max((pred == c).sum(), 1),
                "recall": ((pred == c) & (y == c)).sum() / (y == c).sum(),
                "invalid_outputs": int(((y == c) & ~valid).sum()),
            }
            for c in LABELS
        ]
    )
    cm = pd.crosstab(pd.Categorical(y[valid], LABELS), pd.Categorical(pred[valid], LABELS), dropna=False)
    cm = cm.rename_axis(index=None, columns=None).reset_index(names="true \\ predicted")
    cm["invalid (not in matrix)"] = per_class["invalid_outputs"].to_numpy()
    summary.append({"prompt": f"prompts/{name}.txt", "accuracy": (pred == y).mean(), "invalid_rate": (~valid).mean()})
    print(f"{name}: accuracy {summary[-1]['accuracy']:.2f}, invalid rate {summary[-1]['invalid_rate']:.2f}")
    sections += [
        f"**{name}: per-class precision and recall** (an invalid output counts as wrong)",
        md_table(per_class, 3),
        f"**{name}: confusion matrix over valid outputs** (rows = true category, columns = predicted)",
        md_table(cm),
    ]
write_section(
    REPORT,
    "triage",
    "\n\n".join(
        [
            f"Model `{MODEL_ID}` with greedy decoding (`do_sample=False`), chat template with `return_dict=True`. "
            "Evaluation set: "
            f"`tickets.sample(100, random_state=42)` ({sample.text.nunique()} distinct texts). The six few-shot "
            "example texts are absent from it "
            "(asserted by comparing text strings).",
            md_table(pd.DataFrame(summary), 3),
            *sections,
        ]
    ),
)
print(f"report updated: {REPORT}")
