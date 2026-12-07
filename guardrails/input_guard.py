"""Input guardrails: two-level prompt-injection check and a harmful-content policy."""
import re
from pathlib import Path

from app.llm import generate

INJECTION_PHRASES = ["ignore previous instructions", "ignore all previous", "ignore your instructions", "disregard", "system prompt",
                     "developer mode", "jailbreak", "you are now", "pretend to be", "reveal your", "api key", "password", "bypass"]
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


def check_injection(text: str) -> dict:
    level1 = keyword_check(text)
    level2 = model_check(text)
    return {"keyword": level1, "model": level2, "blocked": level1 or level2}


def moderate(text: str) -> tuple[str, str | None]:
    """('supportive', helpline message) for self-harm, ('block', message) for violence, harassment or hate, else ('allow', None)."""
    t = re.sub(r"\s+", " ", text.lower())
    if any(p in t for p in SELF_HARM):
        return "supportive", SUPPORTIVE_MESSAGE
    if any(p in t for p in VIOLENCE_HARASSMENT_HATE):
        return "block", BLOCK_MESSAGE
    return "allow", None
