"""Deterministic steps around the small generator: small talk, spelling, two-part questions, customer wording -> policy wording, and
reply-versus-policy support."""
import re
from difflib import get_close_matches

# Added to the query before retrieval (the four retrievers of task 3 are measured without it).
ALIASES = [(re.compile(p), v) for p, v in [
    (r"\b(delivery (partner|guy|boy|man|person|agent|executive)|driver|courier)\b", "rider"),
    (r"\b(not (picking up|answering|responding)|isn't answering|unreachable|switched off|(cannot|can't|can not) (contact|reach))\b", "cannot be reached"),
    (r"\b(never received|not received|did not get|didn't get|never got|not in the (bag|packet|box))\b", "refund for a missing item"),
    (r"\b(someone else's (food|order)|different (dish|item|food)|instead of)\b", "wrong item"),
    (r"\b(compensated|compensation|money back|reimburse\w*)\b", "refund"),
    (r"\b(coupons?|(offer|discount|coupon) codes?)\b", "promo code"),
    (r"\bcod\b|\bpay(ing|ment)?\b.*\bcash\b|\bin cash\b|\bcash (orders?|payments?)\b", "cash on delivery"),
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


SMALL_TALK = [(re.compile(p, re.I), reply) for p, reply in [
    (r"\W*((hi|hello|hey|hii+|namaste|good (morning|afternoon|evening))( there| team)?\W*)+",
     "Hello! Ask me about refunds, deliveries, payments, promo codes, gift cards or your account."),
    (r"\W*(ok(ay)?\W+)?(thanks|thank you|thankyou|thx|great|perfect)\b(\W+(so much|a lot|very much|that helped|for (the|your) help|thanks|thank you))*\W*",
     "You're welcome! Is there anything else I can help you with?"),
    (r"\W*(bye|goodbye|see you)\W*", "Goodbye, and thank you for contacting us."),
]]


def small_talk(text: str) -> str | None:
    """A fixed reply when the whole message is a greeting, a thank-you or a goodbye, else None."""
    return next((reply for pattern, reply in SMALL_TALK if pattern.fullmatch(text)), None)


def fix_spelling(question: str, domain_words: set[str], is_word) -> str:
    """Replace words that no dictionary knows (`is_word`) by the closest help-centre word, or split two joined words."""
    def fix(m: re.Match) -> str:
        w = m.group(0)
        low = w.lower()
        if low in domain_words or is_word(low):
            return w
        joined = [(low[:i], low[i:]) for i in range(3, len(low) - 2) if low[:i] in domain_words and low[i:] in domain_words]
        close = get_close_matches(low, sorted(domain_words), n=1, cutoff=0.8)
        return " ".join(joined[0]) if joined else close[0] if close else w
    return re.sub(r"[A-Za-z]{4,}", fix, question)


def split_parts(question: str) -> list[str]:
    """The clauses of a message that may ask about two things; [question] when there is only one."""
    parts = [p.strip(" ,.?!") for p in re.split(r"[?.!]\s+|,?\s+(?:and|also|plus)\s+", question) if p]
    parts = [p for p in parts if len(p.split()) >= 4]
    return parts if len(parts) == 2 and not re.search(r"\b(it|that|this)\b", parts[1], re.I) else [question]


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


def rule_accuracy(reply: str, policy: str) -> int:
    """A 1-5 accuracy score by rule: 1 for a number the policy does not have or for flipped polarity, otherwise 1 to 5 by the share of
    the policy's content words that the reply states."""
    reply = reply.split("If this does not answer your question")[0]          # the standard closing line is not a claim
    said, source = _words(reply), _words(policy)
    if {w for w in said - source if w.isdigit()} or bool(NEGATION.search(reply.lower())) != bool(NEGATION.search(policy.lower())):
        return 1
    return 1 + round(4 * len(said & source) / len(source))
