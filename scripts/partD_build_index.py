"""Part D task 2: build the persisted ChromaDB help-centre index (the chroma_store/ folder is gitignored).

Run from the repository root:  PYTHONPATH=. python scripts/partD_build_index.py
"""

import numpy as np
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.retrieval import DOCS, EMBED_DIM, EMBED_ID, IDS, TEXTS, build_index, dense
from src.report import md_table, write_section

REPORT = "reports/partD_support_assistant.md"

longest_text, longest_indexed = max(len(d["text"]) for d in DOCS), max(len(t) for t in TEXTS.values())
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
chunks_text = sum(len(splitter.split_text(d["text"])) for d in DOCS)
chunks_indexed = sum(len(splitter.split_text(TEXTS[i])) for i in IDS)
assert chunks_text == chunks_indexed == len(DOCS), "a document was split into several chunks"

col = build_index()
stored = col.get(include=["embeddings", "metadatas"])
vectors = np.asarray(stored["embeddings"])
assert vectors.shape == (len(DOCS), EMBED_DIM), f"unexpected embedding shape {vectors.shape}"
assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6), "embeddings are not unit length"
config = col.configuration.get("hnsw", {})
query = "I want my money back for my order"
filtered = dense(query, k=5, where={"category": "RF"})
print(
    f"documents {len(DOCS)} | longest text {longest_text} chars, indexed string {longest_indexed} chars | chunks "
    f"(chunk_size 300): {chunks_text} / {chunks_indexed}"
)
print(
    f"collection '{col.name}': count {col.count()}, space {config.get('space')}, vectors {vectors.shape}, unit length "
    "asserted"
)
print(f"filtered query (category = RF): {[(d, round(s, 4)) for d, s in filtered]}")
write_section(
    REPORT,
    "index",
    "\n\n".join(
        [
            f"Corpus: **{len(DOCS)}** documents from `data/help_center.json`, "
            'each indexed as the string `"<doc_id>: <text>"`. '
            f"Embedding model `{EMBED_ID}` with normalised embeddings for documents and queries: vectors "
            f"**{vectors.shape[0]} × {vectors.shape[1]}**, "
            "every vector unit length within 1e-6 (asserted).",
            md_table(
                pd.DataFrame(
                    [
                        {"measure": "longest policy text alone (characters)", "value": longest_text},
                        {"measure": 'longest indexed string "<doc_id>: <text>" (characters)', "value": longest_indexed},
                        {
                            "measure": "chunks from RecursiveCharacterTextSplitter(chunk_size=300) on the texts alone",
                            "value": chunks_text,
                        },
                        {"measure": "chunks from the same splitter on the indexed strings", "value": chunks_indexed},
                    ]
                )
            ),
            f"Chroma collection `{col.name}` persisted in `chroma_store/` with HNSW space **{config.get('space')}** "
            "(similarity = 1 − distance); "
            f"collection count **{col.count()}**; metadata `category` = the two letters after `ZPOL-`.",
            f'**Metadata-filtered query** `{query}` restricted to `where={{"category": "RF"}}` (refund policies only):',
            md_table(
                pd.DataFrame(
                    [
                        {"rank": r, "doc_id": d, "similarity": s, "document": TEXTS[d]}
                        for r, (d, s) in enumerate(filtered, 1)
                    ]
                )
            ),
        ]
    ),
)
print(f"report updated: {REPORT}")
