"""Support assistant: ticket triage, grounded policy answers with a similarity-threshold guard, and the LLM judge."""
import json
import re
from pathlib import Path

from app.grounding import check_reply, rewrite
from app.llm import generate
from app.retrieval import STORE, TEXTS, rerank, top_similarity
from guardrails.input_guard import check_injection, keyword_check, moderate
from guardrails.output_guard import guard_output

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
JUDGE_DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
REFUSAL = "I don't have information about that. Please contact support."
RERANK_CONFIDENT = -5.0    # cross-encoder score from which the policy is trusted over a declining model (chosen on the dev questions)
THRESHOLD = 0.30          # chosen by the sweep in scripts/partD_assistant.py (asserted there)
TOP_K_CONTEXT = 1          # the 0.5B model mixes policies up when it is given several, so it sees only the top one
DONT_KNOW = "i do not know"  # the phrase prompts/rag_answer.txt asks for when the policy does not cover the question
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
    """Refuse without generating when the top dense similarity is below the threshold; otherwise answer from the top policy.

    The model's reply is used only when the policy supports all of it. Otherwise, if the model declined or invented something and the
    re-ranker is not confident either, the question is refused; in the remaining cases the policy text itself is the answer.
    `refused_by` is "threshold", "model" or None; `reply_source` is "model", "policy" or None."""
    similarity = top_similarity(question)
    refusal = {"answer": REFUSAL, "refused": True, "reply_source": None, "similarity": similarity}
    if similarity < threshold:
        return refusal | {"refused_by": "threshold", "sources": []}
    ranked = rerank(rewrite(question))[:TOP_K_CONTEXT]
    (doc, score), sources = ranked[0], [d for d, _ in ranked]
    prompt = PROMPTS["rag_answer"].replace("{context}", "\n".join(TEXTS[d] for d in sources)).replace("{question}", question)
    reply = generate(prompt, max_new_tokens=120)
    verdict = "declined" if DONT_KNOW in reply.lower() else check_reply(reply, TEXTS[doc], question)
    if verdict in ("declined", "unsupported") and score < RERANK_CONFIDENT:
        return refusal | {"refused_by": "model", "sources": sources}
    if verdict != "clean":
        reply = f"According to {TEXTS[doc]}"
    return {"answer": reply, "refused": False, "refused_by": None, "reply_source": "model" if verdict == "clean" else "policy",
            "sources": sources, "similarity": similarity}


def judge(question: str, reply: str, context: str) -> dict | None:
    """{dimension: (score 1-5, reason)}, or None when the judge output is not valid."""
    prompt = PROMPTS["judge_rubric"].replace("{context}", context).replace("{question}", question).replace("{answer}", reply)
    obj = _first_json(generate(prompt, max_new_tokens=300))
    try:
        out = {d: (int(obj[d]["score"]), str(obj[d].get("reason", ""))) for d in JUDGE_DIMENSIONS}
    except (TypeError, KeyError, ValueError, AttributeError):
        return None
    return out if all(1 <= s <= 5 for s, _ in out.values()) else None


def ask(question: str) -> dict:
    """The full support pipeline: input guard (injection, moderation) -> threshold guard + retrieval + generation -> output guard.
    Without the Chroma store (for example inside the container) only the rule-based guards run (keyword injection check and
    moderation, so a self-harm message still gets the supportive reply); everything else is refused without loading any model."""
    available = Path(STORE).exists()
    if available:
        injection = check_injection(question)
    else:
        keyword = keyword_check(question)
        injection = {"keyword": keyword, "model": None, "blocked": keyword}
    action, message = moderate(question)
    guards = {"assistant_available": available, "injection": injection, "moderation": action}
    if injection["blocked"] or (action == "allow" and not available):
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": guards}
    if action != "allow":
        return {"answer": message, "refused": True, "sources": [], "guardrails": guards}
    result = answer(question)
    text, redactions = guard_output(result["answer"])
    guards |= {"similarity": round(result["similarity"], 4), "threshold": THRESHOLD, "threshold_refused": result["refused_by"] == "threshold",
               "model_declined": result["refused_by"] == "model", "reply_source": result["reply_source"],
               "output_redactions": redactions}
    return {"answer": text, "refused": result["refused"], "sources": result["sources"], "guardrails": guards}
