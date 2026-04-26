"""Tests for src/collector.py (chained response-then-score collection).

The Ollama Client is mocked — no real network calls during tests.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.collector import (
    collect_respondent,
    get_response_then_score,
    parse_score,
    safe_append_jsonl,
)


# ---------- parse_score ----------

@pytest.mark.parametrize("text,expected", [
    ("3", 3),
    ("  4  ", 4),
    ("5\n", 5),
    ("Score: 3", 3),
    ("I would rate this a 2.", 2),
    ("Definitely 1!", 1),
])
def test_parse_score_valid(text, expected):
    assert parse_score(text) == expected


@pytest.mark.parametrize("text", ["abc", "", "   ", "no number here", "0", "9"])
def test_parse_score_falls_back_to_three(text):
    assert parse_score(text) == 3


# ---------- get_response_then_score ----------

def _make_mock_client(sentence_reply: str, score_reply: str) -> MagicMock:
    """Mock Client whose .chat() returns sentence then score in order."""
    client = MagicMock()
    client.chat.side_effect = [
        {"message": {"content": sentence_reply}},
        {"message": {"content": score_reply}},
    ]
    return client


def test_get_response_then_score_makes_two_chat_calls():
    client = _make_mock_client("I love parties.", "5")
    sentence, score = get_response_then_score(
        client, "Am the life of the party.", "You are extraverted."
    )
    assert client.chat.call_count == 2
    assert sentence == "I love parties."
    assert score == 5


def test_get_response_then_score_first_call_no_score_options():
    """First chat must NOT mention 1-5 score options (avoid anchor bias)."""
    client = _make_mock_client("Sure do.", "4")
    get_response_then_score(client, "Am always prepared.", "You are conscientious.")
    first_call_args = client.chat.call_args_list[0]
    messages = first_call_args.kwargs.get("messages") or first_call_args.args[1] if first_call_args.args else first_call_args.kwargs["messages"]
    first_msg = " ".join(m["content"] for m in messages)
    assert "Very Inaccurate" not in first_msg and "Very Accurate" not in first_msg
    assert not any(phrase in first_msg for phrase in ["1 (Very", "5 (Very", "scale of 1", "1-5", "1 to 5"])


def test_get_response_then_score_second_call_includes_sentence():
    """Second chat must include the generated sentence so the score is conditioned on it."""
    client = _make_mock_client("Absolutely yes.", "5")
    get_response_then_score(client, "Am full of ideas.", "You are open.")
    second_call = client.chat.call_args_list[1]
    messages = second_call.kwargs["messages"]
    combined = " ".join(m["content"] for m in messages)
    assert "Absolutely yes." in combined
    assert "Am full of ideas." in combined


def test_get_response_then_score_handles_messy_score_text():
    client = _make_mock_client("It depends.", "Score: 3 (neutral)")
    _, score = get_response_then_score(client, "Like order.", "You are conscientious.")
    assert score == 3


def test_get_response_then_score_default_three_on_garbage():
    client = _make_mock_client("Hmm.", "no number whatsoever")
    _, score = get_response_then_score(client, "Worry about things.", "You are neurotic.")
    assert score == 3


def test_get_response_then_score_retries_on_exception(monkeypatch):
    """If the first chat call raises twice then succeeds, we should still get a result."""
    client = MagicMock()
    err = RuntimeError("transient")
    client.chat.side_effect = [
        err,
        err,
        {"message": {"content": "Yes I do."}},
        {"message": {"content": "4"}},
    ]
    # neutralise sleep to keep tests fast
    import src.collector as coll_mod
    monkeypatch.setattr(coll_mod.time, "sleep", lambda *_: None)
    sentence, score = get_response_then_score(client, "Have a soft heart.", "You are agreeable.")
    assert sentence == "Yes I do."
    assert score == 4


# ---------- safe_append_jsonl ----------

def test_safe_append_jsonl_creates_and_appends(tmp_path: Path):
    target = tmp_path / "out.jsonl"
    safe_append_jsonl(target, {"a": 1})
    safe_append_jsonl(target, {"a": 2})
    lines = target.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["a"] for line in lines] == [1, 2]


def test_safe_append_jsonl_skips_corrupt_lines(tmp_path: Path):
    target = tmp_path / "out.jsonl"
    target.write_text('{"a": 1}\nNOT_VALID_JSON\n{"a": 2}\n', encoding="utf-8")
    safe_append_jsonl(target, {"a": 3})
    lines = target.read_text(encoding="utf-8").splitlines()
    parsed = [json.loads(line) for line in lines]
    assert [p["a"] for p in parsed] == [1, 2, 3]


# ---------- collect_respondent ----------

def _all_questions(n: int = 3) -> list[dict]:
    return [
        {"id": i + 1, "text": f"Q{i+1}", "factor": "E", "keying": "+"} for i in range(n)
    ]


def _profile() -> dict:
    return {"profile_id": 1, "label": "High E, Low N",
            "traits": {"E": "high", "A": "mid", "C": "mid", "N": "low", "O": "mid"}}


def test_collect_respondent_writes_records_with_required_fields(tmp_path: Path, monkeypatch):
    out = tmp_path / "responses.jsonl"
    questions = _all_questions(2)

    client = MagicMock()
    # 2 questions * 2 calls each = 4 replies
    client.chat.side_effect = [
        {"message": {"content": "Yes."}}, {"message": {"content": "5"}},
        {"message": {"content": "No."}}, {"message": {"content": "1"}},
    ]
    import src.collector as coll_mod
    monkeypatch.setattr(coll_mod.time, "sleep", lambda *_: None)

    collect_respondent(client, "1_0", _profile(), questions, out)

    lines = out.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert len(records) == 2
    required = {"respondent_id", "profile_id", "profile_label", "question_id",
                "factor", "keying", "response", "score", "timestamp"}
    for rec in records:
        assert required.issubset(rec.keys())
        assert rec["respondent_id"] == "1_0"
        assert rec["profile_id"] == 1


def test_collect_respondent_skips_already_collected(tmp_path: Path, monkeypatch):
    """If the JSONL already has question_id=1 for this respondent, we should skip it."""
    out = tmp_path / "responses.jsonl"
    questions = _all_questions(2)

    # Pre-seed Q1 already collected for this respondent
    seed = {"respondent_id": "1_0", "profile_id": 1, "profile_label": "High E, Low N",
            "question_id": 1, "factor": "E", "keying": "+",
            "response": "Already done.", "score": 4, "timestamp": "seed"}
    out.write_text(json.dumps(seed) + "\n", encoding="utf-8")

    client = MagicMock()
    # Only Q2 should be queried -> 2 chat calls
    client.chat.side_effect = [
        {"message": {"content": "New."}}, {"message": {"content": "2"}},
    ]
    import src.collector as coll_mod
    monkeypatch.setattr(coll_mod.time, "sleep", lambda *_: None)

    collect_respondent(client, "1_0", _profile(), questions, out)

    assert client.chat.call_count == 2  # only the un-collected question

    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    qids = sorted(r["question_id"] for r in records)
    assert qids == [1, 2]
