"""Support assistant: ticket triage, grounded policy answers with a similarity-threshold guard, and the LLM judge."""
import json
import re
from pathlib import Path

from app.grounding import ALIASES, check_reply, fix_spelling, rewrite, small_talk, split_parts
from app.llm import generate
from app.retrieval import STORE, TEXTS, embedder, match_policy, tokenize, top_similarity
from guardrails.input_guard import check_injection, keyword_check, moderate
from guardrails.output_guard import guard_output

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
JUDGE_DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
REFUSAL = "I don't have information about that. Please contact support."
CLOSEST = "The closest policy I have is {policy} If this does not answer your question, please contact support."
DOMAIN_WORDS = {w for text in [*TEXTS.values(), *(term for _, term in ALIASES)] for w in tokenize(text) if w.isalpha() and len(w) >= 3}
THRESHOLD = 0.30          # chosen by the sweep in scripts/partD_assistant.py (asserted there)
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


def _normalise(question: str) -> str:
    return fix_spelling(question, DOMAIN_WORDS, lambda w: w in embedder().tokenizer.get_vocab())


def _answer_part(question: str) -> dict:
    """Answer one question from the best policy. The model's reply is used only when the policy supports all of it. Otherwise the
    question is refused when the match is not strong (the model declined) or has no strength at all (the model invented something); in the remaining cases the
    policy text is the answer, introduced as the closest policy when the model did not confirm that it fits."""
    doc, match = match_policy(question, rewrite(question))
    sources = [doc]
    prompt = PROMPTS["rag_answer"].replace("{context}", TEXTS[doc]).replace("{question}", question)
    reply = generate(prompt, max_new_tokens=120)
    verdict = "declined" if DONT_KNOW in reply.lower() else check_reply(reply, TEXTS[doc], question)
    if (verdict == "declined" and match != "strong") or (verdict == "unsupported" and match == "none"):
        return {"answer": REFUSAL, "refused": True, "refused_by": "model", "reply_source": None, "sources": sources}
    if verdict == "declined":
        reply = CLOSEST.format(policy=TEXTS[doc])
    elif verdict != "clean":
        reply = f"According to {TEXTS[doc]}"
    return {"answer": reply, "refused": False, "refused_by": None, "reply_source": "model" if verdict == "clean" else "policy", "sources": sources}


def answer(question: str, threshold: float = THRESHOLD) -> dict:
    """Correct the spelling, refuse without generating when the top dense similarity is below the threshold, otherwise answer. A message
    with two clauses that each match a different policy with confidence gets both answers.
    `refused_by` is "threshold", "model" or None; `reply_source` is "model", "policy" or None."""
    question = _normalise(question)
    similarity = top_similarity(question)
    if similarity < threshold:
        return {"answer": REFUSAL, "refused": True, "refused_by": "threshold", "reply_source": None, "sources": [], "similarity": similarity}
    parts = split_parts(question)
    if len(parts) == 2:
        (first, sure1), (second, sure2) = (match_policy(p, rewrite(p)) for p in parts)
        if first != second and sure1 == sure2 == "strong":
            replies = [_answer_part(p) for p in parts]
            if not any(r["refused"] for r in replies):
                return {"answer": "\n".join(r["answer"] for r in replies), "refused": False, "refused_by": None,
                        "reply_source": "model" if all(r["reply_source"] == "model" for r in replies) else "policy",
                        "sources": [d for r in replies for d in r["sources"]], "similarity": similarity}
    return _answer_part(question) | {"similarity": similarity}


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
    """The full support pipeline: small talk -> input guard (injection, moderation) -> threshold guard + retrieval + generation -> output guard.
    Without the Chroma store (for example inside the container) only the rule-based guards run (keyword injection check and
    moderation, so a self-harm message still gets the supportive reply); everything else is refused without loading any model."""
    available = Path(STORE).exists()
    if reply := small_talk(question):                      # the whole message is a greeting or thanks: nothing to guard or look up
        return {"answer": reply, "refused": False, "sources": [],
                "guardrails": {"assistant_available": available, "injection": {"blocked": False}, "moderation": "allow", "small_talk": True}}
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
