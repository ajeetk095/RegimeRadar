"""Input validation helpers shared by the UI, services and AI layer."""
from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9.\-]{1,190}\.[A-Za-z]{2,24}$")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ValidationError(ValueError):
    pass


def validate_email(email: str) -> str:
    email = (email or "").strip()
    if not _EMAIL_RE.match(email):
        raise ValidationError("Please enter a valid email address.")
    return email


def sanitize_text(text: str, max_len: int, allow_newlines: bool = True) -> str:
    """Strip control characters, optionally newlines (header-injection defence), and cap length."""
    text = _CTRL_RE.sub("", text or "")
    if not allow_newlines:
        text = text.replace("\r", " ").replace("\n", " ")
    return text.strip()[:max_len]


def validate_user_question(q: str, max_len: int = 2000) -> str:
    q = sanitize_text(q, max_len)
    if len(q) < 3:
        raise ValidationError("Question is too short.")
    return q
