"""
Small page-level discussion forum. Posts are stored in a local JSON-lines file, so they are shared between visitors of the same running
app instance. On Streamlit Community Cloud the file is reset whenever the app restarts or redeploys; for permanent storage use an external
database. Input is validated and always displayed as plain text.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from ..utils.config import CACHE_DIR, get_secret
from ..utils.validation import ValidationError, sanitize_text

MAX_POSTS = 500
MAX_LEN = 600
COOLDOWN_S = 20
_URL = re.compile(r"(https?://|www\.|\.com\b|\.net\b|\.org\b|\.io\b)", re.I)
KINDS = ("Question", "Comment", "Suggestion")


def path() -> Path:
    return Path(CACHE_DIR) / "forum.jsonl"


def enabled() -> bool:
    return str(get_secret("FORUM_ENABLED", "true")).lower() not in ("0", "false", "no")


def _read() -> list[dict]:
    p = path()
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            d = json.loads(line)
            if isinstance(d, dict) and {"page", "text", "ts"} <= set(d):
                out.append(d)
        except ValueError:
            continue
    return out


def list_posts(page: str, limit: int = 30) -> list[dict]:
    return [d for d in _read() if d["page"] == page][-limit:][::-1]


def validate(name: str, text: str, kind: str, honeypot: str = "") -> tuple[str, str, str]:
    if honeypot:
        raise ValidationError("Submission rejected.")
    text = sanitize_text(text, MAX_LEN, allow_newlines=True)
    if len(text.strip()) < 5:
        raise ValidationError("Please write at least a few words.")
    if _URL.search(text):
        raise ValidationError("Links are not allowed in the forum.")
    name = sanitize_text(name, 40, allow_newlines=False).strip() or "Anonymous"
    if _URL.search(name) or "@" in name:
        raise ValidationError("Please use a plain display name (no emails or links).")
    if kind not in KINDS:
        kind = "Comment"
    return name, text.strip(), kind


def add_post(page: str, name: str, text: str, kind: str = "Comment", honeypot: str = "", last_post_time: float | None = None) -> dict:
    if not enabled():
        raise ValidationError("The forum is disabled.")
    if last_post_time and time.time() - last_post_time < COOLDOWN_S:
        raise ValidationError(f"Please wait {COOLDOWN_S} seconds between posts.")
    name, text, kind = validate(name, text, kind, honeypot)
    rec = {"page": page, "name": name, "kind": kind, "text": text, "ts": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
    p = path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        posts = _read() + [rec]
        posts = posts[-MAX_POSTS:]
        p.write_text("\n".join(json.dumps(d) for d in posts) + "\n", encoding="utf-8")
    except OSError as exc:
        raise ValidationError(f"Could not save the post ({type(exc).__name__}); storage may be read-only.") from exc
    return rec
