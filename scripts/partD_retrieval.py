"""Part D task 3: compare dense, BM25, hybrid (RRF, k = 60) and cross-encoder re-ranked retrieval on the 16 golden
questions.

Run from the repository root (after partD_build_index.py):  PYTHONPATH=. python scripts/partD_retrieval.py
"""

import json
from pathlib import Path

import pandas as pd

from app.retrieval import RERANK_ID, TEXTS, bm25, dense, hybrid, rerank, tokenize
from src.report import md_table, write_section

REPORT = "reports/partD_support_assistant.md"
RETRIEVERS = {"dense": dense, "bm25": bm25, "hybrid_rrf": hybrid, "rerank": rerank}

golden = json.loads(Path("data/golden_set.json").read_text())
rows = []
for n, g in enumerate(golden, 1):
    row = {"#": n, "question": g["question"], "expected": g["expected_doc_id"]}
    for name, fn in RETRIEVERS.items():
        ids = [d for d, _ in fn(g["question"], 10)]
        row[name] = ids.index(g["expected_doc_id"]) + 1 if g["expected_doc_id"] in ids else "miss"
        row[f"{name}_top1"] = ids[0] if ids else "-"
    rows.append(row)
ranks = pd.DataFrame(rows)

summary = pd.DataFrame(
    [
        {
            "retriever": name,
            "hit_rate_at_3": ranks[name].map(lambda r: r != "miss" and r <= 3).mean(),
            "mrr": ranks[name].map(lambda r: 0 if r == "miss" else 1 / r).mean(),
            "misses": int((ranks[name] == "miss").sum()),
        }
        for name in RETRIEVERS
    ]
)
best = summary.sort_values(["mrr", "hit_rate_at_3"], ascending=False).iloc[0].retriever
print(ranks[["#", "expected", *RETRIEVERS]].to_string(index=False))
print(summary.round(4).to_string(index=False))
print(f"best retriever by MRR (then Hit@3): {best}")

weak = ranks[ranks[list(RETRIEVERS)].apply(lambda r: any(v == "miss" or v > 3 for v in r), axis=1)]
detail = []
for r in weak.itertuples():
    q_tokens = set(tokenize(r.question))
    doc_tokens = set(tokenize(TEXTS[r.expected]))  # the indexed "<doc_id>: <text>" string
    detail.append(
        {
            "#": r[1],
            "question": r.question,
            "expected": r.expected,
            **{f"{k} rank (top-1)": f"{getattr(r, k)} ({getattr(r, k + '_top1')})" for k in RETRIEVERS},
            "shared_tokens_with_expected_doc": ", ".join(sorted(q_tokens & doc_tokens)) or "none",
        }
    )
write_section(
    REPORT,
    "retrieval",
    "\n\n".join(
        [
            'Rank of `expected_doc_id` in each retriever\'s top 10 ("miss" = not in the top 10). '
            'BM25 tokens: `re.findall(r"[a-z0-9]+", text.lower())`, positive scores only; '
            "hybrid = reciprocal rank fusion of the dense and BM25 top 10 with k = 60; re-rank = the hybrid top 10 "
            f"re-ordered by `{RERANK_ID}`.",
            md_table(ranks[["#", "question", "expected", *RETRIEVERS]]),
            "**Hit Rate at 3 and Mean Reciprocal Rank (computed from the table above)**",
            md_table(summary, 4),
            f"Best retriever (highest MRR, then Hit@3): **{best}**; it is the retriever used by `answer()`.",
            "**Questions that at least one retriever ranks outside the top 3** (top-1 document in brackets; shared "
            "tokens = letter-and-digit tokens the question has in common with the expected document)",
            md_table(pd.DataFrame(detail)) if detail else "None.",
        ]
    ),
)
print(f"report updated: {REPORT}")
