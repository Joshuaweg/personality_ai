"""Embed collected response sentences with sentence-transformers (CPU only).

Reads `responses.jsonl`, embeds the `response` field of each record using
all-mpnet-base-v2 on CPU, and writes a parallel `embeddings.jsonl` whose
records carry every original field plus an `embedding: list[float]`.

Resume-safe: any (respondent_id, question_id) already present in the
embeddings file is skipped on subsequent runs.

Constraints (from _meta/research/stack.md):
  - device='cpu' (Ollama owns the GPU during generation)
  - torch.set_num_threads(4)
  - batch_size=32 (CPU-friendly)
  - convert_to_numpy=True (avoid GPU tensor blowup)
"""
from __future__ import annotations

import json
from pathlib import Path

from src.collector import safe_append_jsonl

EMBEDDING_MODEL = "all-mpnet-base-v2"
BATCH_SIZE = 32
NUM_THREADS = 4


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _already_embedded(embeddings_path: Path) -> set[tuple]:
    """Return set of (respondent_id, question_id) keys already embedded."""
    keys: set[tuple] = set()
    for rec in _read_jsonl(embeddings_path):
        rid = rec.get("respondent_id")
        qid = rec.get("question_id")
        if rid is not None and qid is not None:
            keys.add((rid, int(qid)))
    return keys


def embed_responses(
    responses_path: str | Path,
    embeddings_path: str | Path,
    model_name: str = EMBEDDING_MODEL,
    batch_size: int = BATCH_SIZE,
) -> int:
    """Embed all un-embedded responses. Returns number of new embeddings written."""
    # Imports kept local so the test suite + lightweight tooling don't have to
    # load torch / sentence_transformers eagerly.
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(NUM_THREADS)

    responses_path = Path(responses_path)
    embeddings_path = Path(embeddings_path)

    responses = _read_jsonl(responses_path)
    if not responses:
        print(f"[embedder] no responses found at {responses_path}")
        return 0

    done = _already_embedded(embeddings_path)
    pending = [
        r for r in responses
        if (r.get("respondent_id"), int(r.get("question_id", -1))) not in done
        and isinstance(r.get("response"), str) and r["response"].strip()
    ]

    if not pending:
        print(f"[embedder] all {len(responses)} responses already embedded")
        return 0

    print(f"[embedder] embedding {len(pending)} responses with {model_name} (CPU)")
    model = SentenceTransformer(model_name, device="cpu")
    sentences = [r["response"] for r in pending]
    vectors = model.encode(
        sentences,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    written = 0
    for rec, vec in zip(pending, vectors):
        out_record = dict(rec)
        out_record["embedding"] = [float(x) for x in vec.tolist()]
        safe_append_jsonl(embeddings_path, out_record)
        written += 1

    print(f"[embedder] wrote {written} new embeddings to {embeddings_path}")
    return written
