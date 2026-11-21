"""Textbereinigung, Qualitätsfilter und SHA-256-Deduplizierung."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Iterable

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MANY_NEWLINES_RE = re.compile(r"\n{4,}")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CTRL_RE.sub("", text)
    text = _MANY_NEWLINES_RE.sub("\n\n\n", text)
    return text.strip()


def is_high_quality(text: str, *, min_chars: int = 20, max_repeat_ratio: float = 0.85) -> bool:
    if len(text) < min_chars:
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    if len(lines) >= 8:
        unique_ratio = len(set(lines)) / len(lines)
        if (1.0 - unique_ratio) > max_repeat_ratio:
            return False
    return True


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def deduplicate_texts(
    texts: Iterable[str],
    *,
    min_chars: int = 20,
) -> tuple[list[str], dict[str, int]]:
    seen: set[str] = set()
    kept: list[str] = []
    total = 0
    dropped_quality = 0
    dropped_dup = 0

    for raw in texts:
        total += 1
        cleaned = clean_text(raw)
        if not is_high_quality(cleaned, min_chars=min_chars):
            dropped_quality += 1
            continue
        h = text_sha256(cleaned)
        if h in seen:
            dropped_dup += 1
            continue
        seen.add(h)
        kept.append(cleaned)

    return kept, {
        "total": total,
        "kept": len(kept),
        "dropped_quality": dropped_quality,
        "dropped_duplicate": dropped_dup,
    }
