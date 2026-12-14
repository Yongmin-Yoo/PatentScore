"""Robust parser for extracting numerical scores (1-5) from LLM outputs."""

from __future__ import annotations

import json
import re
from typing import Optional

from patentscore.config import SCORE_MAX, SCORE_MIN


class ScoreParseError(ValueError):
    """Raised when a valid score in [1, 5] cannot be parsed from LLM output."""


# Ordered from most explicit to least explicit.
_EXPLICIT_PATTERNS = (
    re.compile(
        r"(?:final\s+numerical\s+score|final\s+score)\s*[:=\-]\s*\*{0,2}\s*([1-5](?:\.\d+)?)\s*(?:/\s*5|points?|pts?)?\*{0,2}",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:overall\s+score|score|rating)\s*[:=\-]\s*\*{0,2}\s*([1-5](?:\.\d+)?)\s*(?:/\s*5|points?|pts?)?\*{0,2}",
        re.IGNORECASE,
    ),
    re.compile(
        r"\*{0,2}\b([1-5](?:\.\d+)?)\s*/\s*5\b\*{0,2}",
        re.IGNORECASE,
    ),
    re.compile(
        r"\*{0,2}\b([1-5](?:\.\d+)?)\s*(?:out\s+of\s+5|points?)\b\*{0,2}",
        re.IGNORECASE,
    ),
)

_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\"(?:final_)?score\"[^{}]*\}", re.IGNORECASE | re.DOTALL)


def _validate_bounds(value: float) -> Optional[float]:
    if SCORE_MIN <= value <= SCORE_MAX:
        return float(value)
    return None


def parse_score(text: str) -> float:
    """Extract a numerical score in ``[1.0, 5.0]`` from an LLM response.

    Extraction priority:
    1. Embedded JSON object containing ``"final_score"`` or ``"score"``.
    2. Explicit labeled score patterns (taking the *last* match, since
       Chain-of-Thought responses may discuss rubric levels before the final
       verdict).
    3. Bare numeric value on the final non-empty line.

    Raises:
        ScoreParseError: If no valid score in ``[1.0, 5.0]`` can be extracted.
    """
    if not text or not text.strip():
        raise ScoreParseError("Empty LLM response; cannot extract score.")

    stripped = text.strip()

    # 1. Check JSON payload (whole response or trailing JSON block).
    for candidate_json in (stripped, *_JSON_BLOCK_RE.findall(stripped)[::-1]):
        try:
            obj = json.loads(candidate_json)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            for key in ("final_score", "score", "rating"):
                if key in obj and isinstance(obj[key], (int, float, str)):
                    try:
                        val = _validate_bounds(float(obj[key]))
                    except ValueError:
                        val = None
                    if val is not None:
                        return val

    # 2. Check explicit patterns (prefer the last occurrence in CoT output).
    for pattern in _EXPLICIT_PATTERNS:
        matches = list(pattern.finditer(stripped))
        if matches:
            for match in reversed(matches):
                val = _validate_bounds(float(match.group(1)))
                if val is not None:
                    return val

    # 3. Fallback: bare number on the final non-empty line (e.g., "4" or "4.0").
    last_line = [ln.strip() for ln in stripped.splitlines() if ln.strip()][-1]
    bare = re.fullmatch(r"\*{0,2}([1-5](?:\.\d+)?)\*{0,2}\.?", last_line)
    if bare:
        val = _validate_bounds(float(bare.group(1)))
        if val is not None:
            return val

    snippet = stripped[-200:] if len(stripped) > 200 else stripped
    raise ScoreParseError(
        f"Could not extract a score in [{SCORE_MIN}, {SCORE_MAX}] from response tail: {snippet!r}"
    )
