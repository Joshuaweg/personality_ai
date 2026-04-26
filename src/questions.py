"""IPIP Big Five Factor Markers (Goldberg, 1992) — loader and scoring.

Each item has: id (int), text (str), factor (E|A|C|N|O), keying (+|-).
Negatively keyed items are reverse-scored before summing into the factor total.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

FACTORS: tuple[str, ...] = ("E", "A", "C", "N", "O")
_REQUIRED_FIELDS = {"id", "text", "factor", "keying"}


def load_questions(path: str | Path) -> list[dict]:
    """Load IPIP-50 items from a JSON file. Validates structure on load."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        items = json.load(fh)

    if not isinstance(items, list):
        raise ValueError(f"Expected a JSON list at {path}, got {type(items).__name__}")

    for item in items:
        missing = _REQUIRED_FIELDS - set(item.keys())
        if missing:
            raise ValueError(f"Question {item.get('id')!r} missing fields: {missing}")
        if item["factor"] not in FACTORS:
            raise ValueError(f"Question {item['id']} has invalid factor: {item['factor']!r}")
        if item["keying"] not in ("+", "-"):
            raise ValueError(f"Question {item['id']} has invalid keying: {item['keying']!r}")

    return items


def reverse_score(score: int) -> int:
    """Reverse a 1-5 Likert score: 1<->5, 2<->4, 3<->3."""
    if not isinstance(score, int) or score < 1 or score > 5:
        raise ValueError(f"score must be int in [1,5], got {score!r}")
    return 6 - score


def compute_factor_scores(
    responses: Iterable[dict],
    questions: Iterable[dict],
) -> dict[str, int]:
    """Aggregate per-respondent Likert scores into Big Five factor totals.

    Args:
        responses: iterable of dicts with at least {"question_id", "score"}.
        questions: the IPIP item list (used to look up factor/keying).

    Returns:
        Mapping of factor letter -> total (each factor in range 10-50 if all 10
        items are answered; partial responses produce smaller totals).
    """
    by_id = {q["id"]: q for q in questions}
    totals = {f: 0 for f in FACTORS}

    for resp in responses:
        qid = resp["question_id"]
        score = resp["score"]
        if qid not in by_id:
            # Skip stray responses with no matching question
            continue
        q = by_id[qid]
        if not isinstance(score, int) or score < 1 or score > 5:
            raise ValueError(f"response for question {qid} has invalid score: {score!r}")
        effective = reverse_score(score) if q["keying"] == "-" else score
        totals[q["factor"]] += effective

    return totals
