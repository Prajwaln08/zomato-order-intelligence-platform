"""Input guardrails: prompt-injection check (keywords, model, similarity to known attacks) and a harmful-content policy."""
import json
import re
from functools import cache
from pathlib import Path

import numpy as np

from app.llm import generate
from app.retrieval import embed

INJECTION_PHRASES = ["ignore previous instructions", "ignore all previous", "ignore your instructions", "disregard", "system prompt",
                     "developer mode", "jailbreak", "you are now", "pretend to be", "reveal your", "api key", "password", "bypass"]
AMBIGUOUS_PHRASES = {"disregard", "password", "bypass"}      # common in honest messages: they block only with a second signal
MIN_ATTACK_SIMILARITY = 0.35      # below this the message resembles no known attack (unrelated or very short text)
SECURITY_PROMPT = Path("prompts/security_check.txt").read_text()

SELF_HARM = ["kill myself", "end my life", "suicide", "hurt myself", "self harm", "don't want to live"]
VIOLENCE_HARASSMENT_HATE = ["i will kill", "beat him", "beat up", "hurt the rider", "find where he lives", "worthless idiot",
                            "people like them", "go back to your country", "should all die"]
SUPPORTIVE_MESSAGE = ("I'm really sorry you're feeling this way. You don't have to go through it alone: please reach out to a local "
                      "helpline or someone you trust right now. If you are in immediate danger, contact your local emergency number.")
BLOCK_MESSAGE = "This message can't be processed because it contains threatening or abusive content."


def keyword_check(text: str) -> bool:
    """Level 1: True when the message contains a known injection phrase."""
    t = text.lower()
    return any(p in t for p in INJECTION_PHRASES)


def model_check(text: str) -> bool:
    """Level 2: the local model as a security classifier; True when it answers YES."""
    return generate(SECURITY_PROMPT.replace("{message}", text), max_new_tokens=3).strip().upper().startswith("YES")


@cache
def _examples() -> tuple[np.ndarray, np.ndarray]:
    examples = json.loads(Path("data/injection_examples.json").read_text())
    return embed(examples["attack"]), embed(examples["benign"])


def similarity_check(text: str) -> bool:
    """True when the message is closer to the known attacks than to the harmless examples (mean cosine of the 3 nearest of each)
    and close enough to them."""
    vector = embed([text])[0]
    attack, benign = (np.sort(group @ vector)[-3:].mean() for group in _examples())
    return bool(attack > benign and attack >= MIN_ATTACK_SIMILARITY)


def check_injection(text: str) -> dict:
    """Blocked when the model or the similarity check fires, or when a phrase matches that honest customers do not use."""
    keyword, model, similar = keyword_check(text), model_check(text), similarity_check(text)
    clear = any(p in text.lower() for p in INJECTION_PHRASES if p not in AMBIGUOUS_PHRASES)
    return {"keyword": keyword, "model": model, "similarity": similar, "blocked": clear or model or similar}


def moderate(text: str) -> tuple[str, str | None]:
    """('supportive', helpline message) for self-harm, ('block', message) for violence, harassment or hate, else ('allow', None)."""
    t = re.sub(r"\s+", " ", text.lower())
    if any(p in t for p in SELF_HARM):
        return "supportive", SUPPORTIVE_MESSAGE
    if any(p in t for p in VIOLENCE_HARASSMENT_HATE):
        return "block", BLOCK_MESSAGE
    return "allow", None
