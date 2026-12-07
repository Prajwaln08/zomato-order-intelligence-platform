"""Output guardrail: mask personal data and remove links whose domain is not on the allow-list."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}                     # the domain and its subdomains
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?\d{10}(?!\d)")
LINK = re.compile(r"(?:https?://|www\.)[^\s<>()\"']+")


def mask_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for name, pattern, mask in (("email", EMAIL, "[EMAIL]"), ("card", CARD, "[CARD]"), ("phone", PHONE, "[PHONE]")):
        text, n = pattern.subn(mask, text)
        found += [name] * n
    return text, found


def _allowed(url: str) -> bool:
    host = urlparse(url if "://" in url else "https://" + url).hostname or ""
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def filter_links(text: str) -> tuple[str, list[str]]:
    removed = [u.rstrip(".,;") for u in LINK.findall(text) if not _allowed(u.rstrip(".,;"))]
    for u in removed:
        text = text.replace(u, "[link removed]")
    return text, ["link"] * len(removed)


def guard_output(text: str) -> tuple[str, list[str]]:
    """Mask emails, 16-digit card-like numbers and 10-digit phones, then drop off-allow-list links; returns (text, redactions)."""
    text, pii = mask_pii(text)
    text, links = filter_links(text)
    return text, pii + links
