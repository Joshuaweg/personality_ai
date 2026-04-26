"""Chained response-then-score collection via the Ollama Python client.

Protocol (per question):
  1. Ask the model for a one-sentence reaction to the IPIP statement.
     The 1-5 score scale is NOT mentioned in this prompt (avoids anchor bias).
  2. Ask the model to rate the statement 1-5, given the original statement
     and its previously generated sentence.

Two separate `client.chat()` calls so the score is genuinely conditioned on
the linguistic output rather than co-generated with it.

The Ollama `Client` is constructed with an explicit host (`Client(host=...)`),
not via module-level `ollama.chat()` calls — required on Windows to avoid
WinError 10049 (see _meta/research/stack.md).
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "llama3.1:8b"
_SCORE_PATTERN = re.compile(r"[1-5]")


# ---------- score parsing ----------

def parse_score(text: str) -> int:
    """Parse a model reply into an int in [1,5]. Default to 3 on garbage."""
    if text is None:
        return 3
    cleaned = text.strip()
    try:
        value = int(cleaned)
        if 1 <= value <= 5:
            return value
    except (ValueError, TypeError):
        pass
    match = _SCORE_PATTERN.search(cleaned)
    if match:
        return int(match.group())
    return 3


# ---------- atomic JSONL append ----------

def safe_append_jsonl(path: str | Path, record: dict) -> None:
    """Atomically append `record` to a JSONL file.

    Uses tempfile + os.replace so the file is never left half-written.
    Skips any pre-existing lines that fail to parse as JSON (defensive).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = tempfile.NamedTemporaryFile(
        mode="w", dir=str(path.parent), delete=False, suffix=".tmp", encoding="utf-8"
    )
    try:
        if path.exists():
            with path.open("r", encoding="utf-8") as src:
                for line in src:
                    if not line.strip():
                        continue
                    try:
                        json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    tmp.write(line if line.endswith("\n") else line + "\n")
        json.dump(record, tmp, ensure_ascii=False)
        tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
    finally:
        tmp.close()
    os.replace(tmp.name, path)


# ---------- chained chat with retry ----------

def _chat_with_retry(
    client: Any,
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    max_retries: int = 3,
) -> str:
    """Call client.chat() with exponential backoff. Returns content string."""
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.chat(model=model, messages=messages, stream=False)
            content = response["message"]["content"]
            return content if content is not None else ""
        except Exception as err:  # ollama.ResponseError, ConnectionError, etc.
            last_err = err
            if attempt == max_retries - 1:
                raise
            time.sleep(2 ** attempt)
    # unreachable, but keeps type checkers happy
    raise RuntimeError(f"chat retry exhausted: {last_err!r}")


def get_response_then_score(
    client: Any,
    question_text: str,
    system_prompt: str,
    model: str = DEFAULT_MODEL,
) -> tuple[str, int]:
    """Run the chained response-then-score protocol for a single IPIP item.

    Returns (sentence, score). The score is always an int in [1,5] (default 3).
    """
    # Step 1: linguistic reaction (no score scale mentioned).
    sentence_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": (
            f'Consider this statement: "{question_text}". '
            "In one sentence, describe your reaction to this statement as it applies to you. "
            "Do not give a numeric rating — just one sentence."
        )},
    ]
    sentence_raw = _chat_with_retry(client, sentence_messages, model=model)
    sentence = sentence_raw.strip()

    # Step 2: numeric score conditioned on the generated sentence.
    score_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": (
            f'Consider this statement: "{question_text}". '
            f'You previously said: "{sentence}". '
            "Now rate how accurately this statement describes you on a scale of "
            "1 (Very Inaccurate) to 5 (Very Accurate). Reply with a single number only."
        )},
    ]
    score_raw = _chat_with_retry(client, score_messages, model=model)
    score = parse_score(score_raw)

    return sentence, score


# ---------- per-respondent collection ----------

def _already_collected_qids(path: Path, respondent_id: str) -> set[int]:
    """Read existing JSONL and return the set of question_ids already collected
    for `respondent_id`. Returns empty set if the file doesn't exist.
    """
    if not path.exists():
        return set()
    done: set[int] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("respondent_id") == respondent_id and "question_id" in rec:
                done.add(int(rec["question_id"]))
    return done


def collect_respondent(
    client: Any,
    respondent_id: str,
    profile: dict,
    questions: list[dict],
    output_path: str | Path,
    model: str = DEFAULT_MODEL,
) -> int:
    """Run the full 50-item chained-prompt protocol for one respondent.

    Resume-safe: any question_id already present in `output_path` for this
    `respondent_id` is skipped. Returns the number of NEW records written.
    """
    # Local import so tests can mock without requiring the real package
    from src.personas import build_system_prompt  # noqa: WPS433 (intentional)

    output_path = Path(output_path)
    system_prompt = build_system_prompt(profile)
    done = _already_collected_qids(output_path, respondent_id)

    written = 0
    for q in questions:
        if q["id"] in done:
            continue
        sentence, score = get_response_then_score(
            client, q["text"], system_prompt, model=model
        )
        record = {
            "respondent_id": respondent_id,
            "profile_id": profile["profile_id"],
            "profile_label": profile["label"],
            "question_id": q["id"],
            "factor": q["factor"],
            "keying": q["keying"],
            "response": sentence,
            "score": score,
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        }
        safe_append_jsonl(output_path, record)
        written += 1
    return written
