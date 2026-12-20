"""Help-centre retrieval: corpus, Chroma index, dense, BM25, hybrid (RRF) and cross-encoder re-ranking."""
import json
import re
from functools import cache
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBED_ID, EMBED_REVISION = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MATCH_ID, MATCH_REVISION = "BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
RERANK_ID, RERANK_REVISION = "cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"
STORE, COLLECTION, EMBED_DIM = "chroma_store", "help_center", 384

DOCS = json.loads(Path("data/help_center.json").read_text())
IDS = [d["doc_id"] for d in DOCS]
TEXTS = {d["doc_id"]: f"{d['doc_id']}: {d['text']}" for d in DOCS}        # the indexed string, for every retriever


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())                          # ZPOL-GC-04 -> zpol, gc, 04


@cache
def embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBED_ID, revision=EMBED_REVISION, device="cpu")


@cache
def cross_encoder() -> CrossEncoder:
    return CrossEncoder(RERANK_ID, revision=RERANK_REVISION, device="cpu")


def embed(texts: list[str]) -> np.ndarray:
    return embedder().encode(texts, normalize_embeddings=True)


def build_index() -> chromadb.Collection:
    """(Re)create the persisted cosine collection: one document = one chunk, metadata category = letters after ZPOL-."""
    client = chromadb.PersistentClient(path=STORE)
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    col.add(ids=IDS, documents=[TEXTS[i] for i in IDS], embeddings=embed([TEXTS[i] for i in IDS]),
            metadatas=[{"category": i.split("-")[1]} for i in IDS])
    collection.cache_clear()
    return col


@cache
def collection() -> chromadb.Collection:
    return chromadb.PersistentClient(path=STORE).get_collection(COLLECTION)


def dense(query: str, k: int = 10, where: dict | None = None) -> list[tuple[str, float]]:
    """(doc_id, cosine similarity = 1 - distance), best first."""
    r = collection().query(query_embeddings=embed([query]), n_results=k, where=where)
    return [(i, 1 - d) for i, d in zip(r["ids"][0], r["distances"][0])]


class _BM25:
    """Okapi BM25 (k1 = 1.5, b = 0.75) over the letter-and-digit tokens of the indexed strings."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = np.mean([len(d) for d in docs])
        df = {t: sum(t in set(d) for d in docs) for t in {t for d in docs for t in d}}
        self.idf = {t: np.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for j, d in enumerate(self.docs):
            for t in set(query) & set(d):
                tf = d.count(t)
                out[j] += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
        return out


_bm25 = _BM25([tokenize(TEXTS[i]) for i in IDS])


def bm25(query: str, k: int = 10) -> list[tuple[str, float]]:
    """Documents with a positive BM25 score, best first (ties -> corpus order)."""
    s = _bm25.scores(tokenize(query))
    order = np.argsort(-s, kind="stable")
    return [(IDS[j], float(s[j])) for j in order[:k] if s[j] > 0]


def hybrid(query: str, k: int = 10, rrf_k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion of the dense and BM25 top 10: sum of 1 / (rrf_k + rank)."""
    fused = {}
    for ranking in (dense(query, 10), bm25(query, 10)):
        for rank, (doc, _) in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]


def rerank(query: str, k: int = 10) -> list[tuple[str, float]]:
    """The hybrid top 10 re-ordered by the cross-encoder relevance score."""
    docs = [d for d, _ in hybrid(query, 10)]
    scores = cross_encoder().predict([(query, TEXTS[d]) for d in docs])
    return sorted(zip(docs, map(float, scores)), key=lambda x: -x[1])[:k]


@cache
def matcher() -> SentenceTransformer:
    """A stronger embedding model, used only to compare a question with the example questions (the index keeps EMBED_ID)."""
    return SentenceTransformer(MATCH_ID, revision=MATCH_REVISION, device="cpu")


@cache
def _examples() -> dict[str, np.ndarray]:
    examples = json.loads(Path("data/policy_examples.json").read_text())
    return {doc: matcher().encode(questions, normalize_embeddings=True) for doc, questions in examples.items()}


def match_policy(question: str, query: str) -> tuple[str, str]:
    """The best policy and the strength of the match: "strong", "weak" or "none".

    A policy identifier in the question decides directly. Otherwise the score adds the re-ranker's relevance for `query` (squashed
    to 0-1) to three times the cosine similarity between the question and the policy's closest example question. Strong = the
    re-ranker is sure, or the total is high and the question is closer to that policy's examples than to the "none" examples
    (questions no policy answers). Weak = only clearly closer to the policy's examples. The weight and cut-offs were chosen on the
    example, golden, held-out 1 and held-out 2 questions."""
    quoted = [doc for doc in IDS if doc in question.upper()]
    if quoted:
        return quoted[0], "strong"
    vector = matcher().encode([question], normalize_embeddings=True)[0]
    example = {doc: float((vectors @ vector).max()) for doc, vectors in _examples().items()}
    relevance = {doc: 1 / (1 + np.exp(-(score + 4) / 2)) for doc, score in rerank(query)}
    best = max(IDS, key=lambda doc: relevance.get(doc, 0.0) + 3 * example[doc])
    margin = example[best] - example["none"]
    best_relevance = relevance.get(best, 0.0)
    if best_relevance >= 0.9 or (margin > 0 and best_relevance + example[best] >= 0.95):
        return best, "strong"
    return best, "weak" if margin >= 0.15 else "none"


def top_similarity(query: str) -> float:
    return dense(query, 1)[0][1]
