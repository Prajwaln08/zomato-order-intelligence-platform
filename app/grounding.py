"""Deterministic checks around the small generator: customer wording -> policy wording, and reply-versus-policy support."""
import re

# Added to the query before retrieval (the four retrievers of task 3 are measured without it).
ALIASES = [(re.compile(p), v) for p, v in [
    (r"\b(delivery (partner|guy|boy|man|person|agent|executive)|driver|courier)\b", "rider"),
    (r"\b(not (picking up|answering|responding)|isn't answering|unreachable|switched off|(cannot|can't|can not) (contact|reach))\b", "cannot be reached"),
    (r"\b(never received|not received|did not get|didn't get|never got|not in the (bag|packet|box))\b", "missing item"),
    (r"\b(someone else's (food|order)|different (dish|item|food)|instead of)\b", "wrong item"),
    (r"\b(compensated|compensation|money back|reimburse\w*)\b", "refund"),
    (r"\b(coupons?|(offer|discount|coupon) codes?)\b", "promo code"),
    (r"\bcod\b", "cash on delivery"),
    (r"\b(deducted|charged)\b", "debited"),
    (r"\b(order|food|delivery)\b.*\b(late|later|delayed)\b(?! night)", "delivery exceeds the promised arrival time"),
    (r"\b(started cooking|begun|began|already (being )?(prepared|cooking|cooked)|being (cooked|prepared))\b", "preparation has started"),
    (r"\b(erased?|remove my (profile|data)|close my account|personal data)\b", "account deletion"),
    (r"\b(mobile number|contact number|sim)\b", "registered phone number"),
]]
NEGATION = re.compile(r"\b(no|not|cannot|never|without)\b|n't\b")
FUNCTION_WORDS = set("""a an the and or but if of to in on at by for from with within as is are was were be been being it its this that these
those you your we our they their i my me he she his her do does did have has had will would can could may might must should shall when while
after before up than then there here any all so because due only not no cannot under per according policy id zpol states state says yes
please customer customers order orders""".split())


def rewrite(question: str) -> str:
    """The question followed by the policy terms its wording maps to."""
    terms = [term for pattern, term in ALIASES if pattern.search(question.lower())]
    return f"{question} ({', '.join(terms)})" if terms else question


def _words(text: str) -> set[str]:
    """Numbers whole, other words cut to five letters so that refund / refunded / refunds match."""
    tokens = re.findall(r"\d+|[a-z]+", re.sub(r"(?<=\d),(?=\d)", "", text.lower()))
    return {t if t.isdigit() else t[:5] for t in tokens if t not in FUNCTION_WORDS and (t.isdigit() or len(t) > 1)}


def check_reply(reply: str, policy: str, question: str) -> str:
    """"clean": every content word and number is in the policy, every policy number is kept, same polarity.
    "supported": as clean, but it repeats words of the question or drops a policy number. "unsupported": anything else."""
    said, source = _words(reply), _words(policy)
    if said - source - _words(question) or bool(NEGATION.search(reply.lower())) != bool(NEGATION.search(policy.lower())):
        return "unsupported"
    numbers = {w for w in source if w.isdigit()}
    return "clean" if said and said <= source and numbers <= said and len(said) >= 3 else "supported"
