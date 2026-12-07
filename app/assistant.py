"""Support assistant: ticket triage, grounded policy answers with a similarity-threshold guard, and the LLM judge."""
import json
import re
from pathlib import Path

from app.llm import generate
from app.retrieval import TEXTS, rerank, top_similarity

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
JUDGE_DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
REFUSAL = "I don't have information about that. Please contact support."
THRESHOLD = 0.30          # chosen by the sweep in scripts/partD_assistant.py (asserted there)
TOP_K_CONTEXT = 3          # the hit-at-3 documents are exactly the context the model sees
PROMPTS = {name: Path(f"prompts/{name}.txt").read_text() for name in ("triage_zero_shot", "triage_few_shot", "rag_answer", "judge_rubric")}


def _first_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def classify_ticket(text: str, prompt: str) -> str | None:
    """The label, or None when the output is not valid JSON with one of the six labels (counted as an error)."""
    obj = _first_json(generate(prompt.replace("{ticket}", text), max_new_tokens=20))
    label = obj.get("category") if isinstance(obj, dict) else None
    return label if label in LABELS else None


def answer(question: str, threshold: float = THRESHOLD) -> dict:
    """Refuse without generating when the top dense similarity is below the threshold; otherwise answer from the
    top re-ranked documents only."""
    similarity = top_similarity(question)
    if similarity < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "similarity": similarity}
    sources = [d for d, _ in rerank(question)[:TOP_K_CONTEXT]]
    prompt = PROMPTS["rag_answer"].replace("{context}", "\n".join(TEXTS[d] for d in sources)).replace("{question}", question)
    return {"answer": generate(prompt, max_new_tokens=120), "refused": False, "sources": sources, "similarity": similarity}


def judge(question: str, reply: str, context: str) -> dict | None:
    """{dimension: (score 1-5, reason)}, or None when the judge output is not valid."""
    prompt = PROMPTS["judge_rubric"].replace("{context}", context).replace("{question}", question).replace("{answer}", reply)
    obj = _first_json(generate(prompt, max_new_tokens=300))
    try:
        out = {d: (int(obj[d]["score"]), str(obj[d].get("reason", ""))) for d in JUDGE_DIMENSIONS}
    except (TypeError, KeyError, ValueError, AttributeError):
        return None
    return out if all(1 <= s <= 5 for s, _ in out.values()) else None
