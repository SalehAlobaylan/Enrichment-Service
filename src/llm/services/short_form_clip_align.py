"""Plan 05 — Viral Short-Form Clip-to-Parent-Episode Timestamp Alignment.

Aligns a short-form viral clip transcript against timestamped windows of a
full-length parent podcast/YouTube episode using:
  1. Arabic & English text normalization (Unicode NFC, alef/teh-marbuta/alef-maksura
     canonicalization, diacritic & tatweel stripping).
  2. Character 4-gram Jaccard lexical overlap.
  3. Dense cosine similarity (Qwen3 embedder when available, or deterministic
     character-trigram/word TF cosine fallback when running without GPU/model).
  4. Top-5 candidate re-scoring:
       match_confidence = 0.65 * dense_cosine + 0.35 * lexical_overlap
  5. High-precision gate: matched iff match_confidence >= min_confidence (default 0.78).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Awaitable, Callable

from src.llm.schemas.short_form import (
    ClipAlignWindow,
    ClipAnchorAlignRequest,
    ClipAnchorAlignResponse,
)

EmbedBatchFn = Callable[[list[str]], Awaitable[list[list[float]]]]

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_NON_WORD_RE = re.compile(r"[^\w\s\u0600-\u06FF]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

_ALEF_TRANS = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ة": "ه",
    "ى": "ي",
    "ؤ": "و",
    "ئ": "ي",
})

_MAX_DENSE_CANDIDATES = 64
_TOP_K_RESCORE = 5


def normalize_align_text(text: str) -> str:
    """Normalize Arabic and English transcript text for robust cross-source matching."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text).lower()
    s = _ARABIC_DIACRITICS_RE.sub("", s)
    s = s.translate(_ALEF_TRANS)
    s = _NON_WORD_RE.sub(" ", s)
    return _WHITESPACE_RE.sub(" ", s).strip()


def char_ngrams(normalized: str, n: int = 4) -> set[str]:
    compact = normalized.replace(" ", "_")
    if not compact:
        return set()
    if len(compact) <= n:
        return {compact}
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def char_4gram_jaccard(norm_a: str, norm_b: str) -> float:
    """Compute character 4-gram Jaccard similarity in [0, 1]."""
    grams_a = char_ngrams(norm_a, 4)
    grams_b = char_ngrams(norm_b, 4)
    if not grams_a or not grams_b:
        return 0.0
    inter = len(grams_a & grams_b)
    union = len(grams_a | grams_b)
    return inter / union if union > 0 else 0.0


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _lexical_vector_cosine(norm_a: str, norm_b: str) -> float:
    """Deterministic bag-of-words + char-3gram cosine fallback when no dense model is loaded."""
    if not norm_a or not norm_b:
        return 0.0
    tokens_a = Counter(norm_a.split())
    tokens_b = Counter(norm_b.split())
    for g in char_ngrams(norm_a, 3):
        tokens_a[f"#{g}"] += 1
    for g in char_ngrams(norm_b, 3):
        tokens_b[f"#{g}"] += 1
    common = set(tokens_a.keys()) & set(tokens_b.keys())
    if not common:
        return 0.0
    dot = sum(tokens_a[k] * tokens_b[k] for k in common)
    na = math.sqrt(sum(v * v for v in tokens_a.values()))
    nb = math.sqrt(sum(v * v for v in tokens_b.values()))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def _select_candidate_indices(
    lexical_scores: list[float], total: int
) -> list[int]:
    if total <= _MAX_DENSE_CANDIDATES:
        return list(range(total))
    ranked = sorted(range(total), key=lambda i: lexical_scores[i], reverse=True)
    selected = set(ranked[:40])
    step = max(1, total // 24)
    for idx in range(0, total, step):
        selected.add(idx)
        if len(selected) >= _MAX_DENSE_CANDIDATES:
            break
    return sorted(selected)


async def align_clip_anchor(
    request: ClipAnchorAlignRequest,
    embed_fn: EmbedBatchFn | None = None,
) -> ClipAnchorAlignResponse:
    """Align a viral clip transcript against parent episode timestamped windows."""
    norm_clip = normalize_align_text(request.clip_transcript)
    if not norm_clip or not request.parent_windows:
        return ClipAnchorAlignResponse(
            matched=False,
            matched_start_ms=None,
            matched_end_ms=None,
            match_confidence=0.0,
            matched_window_index=None,
            dense_cosine=0.0,
            lexical_overlap=0.0,
        )

    windows: list[ClipAlignWindow] = request.parent_windows
    norm_windows = [normalize_align_text(w.text) for w in windows]
    lexical_scores = [char_4gram_jaccard(norm_clip, nw) for nw in norm_windows]

    candidate_indices = _select_candidate_indices(lexical_scores, len(windows))
    dense_scores: dict[int, float] = {}

    if embed_fn is not None:
        texts = [request.clip_transcript] + [windows[i].text for i in candidate_indices]
        vectors = await embed_fn(texts)
        if len(vectors) == len(texts):
            clip_vec = vectors[0]
            for pos, win_idx in enumerate(candidate_indices):
                dense_scores[win_idx] = _cosine_similarity(clip_vec, vectors[pos + 1])

    if not dense_scores:
        for win_idx in candidate_indices:
            dense_scores[win_idx] = _lexical_vector_cosine(norm_clip, norm_windows[win_idx])

    top_k = sorted(
        candidate_indices,
        key=lambda i: dense_scores.get(i, 0.0),
        reverse=True,
    )[:_TOP_K_RESCORE]

    best_idx = top_k[0]
    best_dense = dense_scores.get(best_idx, 0.0)
    best_lexical = lexical_scores[best_idx]
    best_conf = 0.65 * best_dense + 0.35 * best_lexical

    for idx in top_k[1:]:
        d = dense_scores.get(idx, 0.0)
        lex = lexical_scores[idx]
        conf = 0.65 * d + 0.35 * lex
        if conf > best_conf:
            best_idx = idx
            best_dense = d
            best_lexical = lex
            best_conf = conf

    best_conf = round(max(0.0, min(1.0, best_conf)), 4)
    best_dense = round(max(0.0, min(1.0, best_dense)), 4)
    best_lexical = round(max(0.0, min(1.0, best_lexical)), 4)

    if best_conf < request.min_confidence:
        return ClipAnchorAlignResponse(
            matched=False,
            matched_start_ms=None,
            matched_end_ms=None,
            match_confidence=best_conf,
            matched_window_index=None,
            dense_cosine=best_dense,
            lexical_overlap=best_lexical,
        )

    matched_win = windows[best_idx]
    start_ms = max(0, int(round(matched_win.start_sec * 1000)))
    end_ms = max(start_ms, int(round(matched_win.end_sec * 1000)))

    return ClipAnchorAlignResponse(
        matched=True,
        matched_start_ms=start_ms,
        matched_end_ms=end_ms,
        match_confidence=best_conf,
        matched_window_index=matched_win.index,
        dense_cosine=best_dense,
        lexical_overlap=best_lexical,
    )
