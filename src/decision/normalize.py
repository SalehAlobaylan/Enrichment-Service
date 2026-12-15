"""Input redaction, Unicode NFC normalization, and content-addressable cache keys."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any

_BEARER_RE = re.compile(
    r"(?i)\b(?:bearer\s+[A-Za-z0-9._\-]{8,}|(?:sk|pk|monid|AIza)[A-Za-z0-9_\-]{10,})"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_HANDLE_RE = re.compile(r"@[A-Za-z0-9_\u0600-\u06FF.-]{2,}")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

CACHE_TTL_SEC = 7 * 86400  # 7 days (matches LLM_CACHE_TTL_SEC)


def redact_and_normalize_text(text: str, max_chars: int) -> str:
    """Strip secrets/PII, apply Unicode NFC, collapse control chars, and cap length."""
    cleaned = unicodedata.normalize("NFC", text or "")
    cleaned = _BEARER_RE.sub("[REDACTED_SECRET]", cleaned)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _HANDLE_RE.sub("[REDACTED_HANDLE]", cleaned)
    cleaned = _CTRL_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if max_chars > 0 and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].strip()
    return cleaned


def normalize_state(state: dict[str, Any], max_chars: int) -> dict[str, Any]:
    """Deterministically normalize and bound a task input dictionary."""
    out: dict[str, Any] = {}
    for key in sorted(state.keys()):
        if key == "subject_id":
            continue
        val = state[key]
        if isinstance(val, str):
            out[key] = redact_and_normalize_text(val, max_chars)
        elif isinstance(val, (int, float, bool)) or val is None:
            out[key] = val
        elif isinstance(val, list):
            out[key] = [
                redact_and_normalize_text(str(item), min(max_chars, 500))
                if isinstance(item, str)
                else item
                for item in val[:30]
            ]
        elif isinstance(val, dict):
            out[key] = normalize_state(val, min(max_chars, 500))
        else:
            out[key] = redact_and_normalize_text(str(val), min(max_chars, 500))
    return out


def decision_cache_key(
    task_key: str,
    task_version: str,
    backend_model: str,
    normalized_state: dict[str, Any],
) -> str:
    canonical = json.dumps(
        normalized_state, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"decision:v1:{task_key}:{task_version}:{backend_model}:{digest}"
