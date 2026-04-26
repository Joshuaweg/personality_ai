"""Tests for src/questions.py and data/questions.json.

Validates the IPIP Big Five Factor Markers (50 items, Goldberg 1992) loader
and the scoring algorithm (reverse scoring + per-factor totals).
"""
from pathlib import Path

import pytest

from src.questions import compute_factor_scores, load_questions, reverse_score

QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "questions.json"
FACTORS = ("E", "A", "C", "N", "O")


# ---------- load_questions ----------

def test_load_questions_returns_50_items():
    items = load_questions(QUESTIONS_PATH)
    assert isinstance(items, list)
    assert len(items) == 50


def test_each_question_has_required_fields():
    items = load_questions(QUESTIONS_PATH)
    for item in items:
        assert set(item.keys()) >= {"id", "text", "factor", "keying"}
        assert isinstance(item["id"], int)
        assert isinstance(item["text"], str) and item["text"].strip()
        assert item["factor"] in FACTORS
        assert item["keying"] in ("+", "-")


def test_question_ids_are_unique_and_sequential():
    items = load_questions(QUESTIONS_PATH)
    ids = [item["id"] for item in items]
    assert ids == list(range(1, 51))


def test_factor_counts_ten_per_factor():
    items = load_questions(QUESTIONS_PATH)
    counts = {f: 0 for f in FACTORS}
    for item in items:
        counts[item["factor"]] += 1
    for factor in FACTORS:
        assert counts[factor] == 10, f"factor {factor} has {counts[factor]} items, expected 10"


def test_each_factor_has_mix_of_keying():
    """Every factor should have both + and - keyed items."""
    items = load_questions(QUESTIONS_PATH)
    by_factor: dict[str, set[str]] = {f: set() for f in FACTORS}
    for item in items:
        by_factor[item["factor"]].add(item["keying"])
    for factor in FACTORS:
        assert by_factor[factor] == {"+", "-"}, f"factor {factor} missing keying mix: {by_factor[factor]}"


# ---------- reverse_score ----------

@pytest.mark.parametrize("raw,expected", [(1, 5), (2, 4), (3, 3), (4, 2), (5, 1)])
def test_reverse_score(raw, expected):
    assert reverse_score(raw) == expected


# ---------- compute_factor_scores ----------

def test_compute_factor_scores_all_threes_yields_thirty_per_factor():
    """All neutral 3s: 10 items * 3 = 30 per factor (reverse-scoring 3 is still 3)."""
    items = load_questions(QUESTIONS_PATH)
    responses = [{"question_id": q["id"], "score": 3} for q in items]
    totals = compute_factor_scores(responses, items)
    assert set(totals.keys()) == set(FACTORS)
    for factor in FACTORS:
        assert totals[factor] == 30


def test_compute_factor_scores_applies_reverse_keying():
    """Crafted responses: + items = 5, - items = 1. After reverse, all become 5.
    Total per factor should be 10 * 5 = 50.
    """
    items = load_questions(QUESTIONS_PATH)
    responses = []
    for q in items:
        raw = 5 if q["keying"] == "+" else 1
        responses.append({"question_id": q["id"], "score": raw})
    totals = compute_factor_scores(responses, items)
    for factor in FACTORS:
        assert totals[factor] == 50


def test_compute_factor_scores_low_extreme():
    """+ items = 1, - items = 5. After reverse, all become 1. Total = 10."""
    items = load_questions(QUESTIONS_PATH)
    responses = []
    for q in items:
        raw = 1 if q["keying"] == "+" else 5
        responses.append({"question_id": q["id"], "score": raw})
    totals = compute_factor_scores(responses, items)
    for factor in FACTORS:
        assert totals[factor] == 10


def test_compute_factor_scores_in_valid_range():
    items = load_questions(QUESTIONS_PATH)
    responses = [{"question_id": q["id"], "score": 4} for q in items]
    totals = compute_factor_scores(responses, items)
    for factor in FACTORS:
        assert 10 <= totals[factor] <= 50
