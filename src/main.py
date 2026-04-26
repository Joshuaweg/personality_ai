"""End-to-end orchestrator for the Phase 1 POC pipeline.

Pipeline:
  1. Load IPIP-50 questions
  2. For each of 5 personas, generate 5 mock respondents via Ollama
     (chained response-then-score protocol)
  3. Embed all collected response sentences with all-mpnet-base-v2 (CPU)
  4. Run UMAP+KMeans cluster analysis and save POC validation summary

Windows-safe: every entry point sits behind `if __name__ == '__main__'`
so UMAP / sentence-transformers multiprocessing children import cleanly.

Run:
  python src/main.py            # full POC run
  python src/main.py --dry-run  # 1 respondent x 1 question smoke test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make project root importable when run as `python src/main.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.analysis import run_analysis
from src.collector import DEFAULT_MODEL, collect_respondent
from src.embedder import embed_responses
from src.personas import get_all_profiles
from src.questions import load_questions

DATA_DIR = _PROJECT_ROOT / "data"
QUESTIONS_PATH = DATA_DIR / "questions.json"
RESPONSES_PATH = DATA_DIR / "responses.jsonl"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.jsonl"

OLLAMA_HOST = "http://localhost:11434"
RESPONDENTS_PER_PROFILE = 5


def _build_client():
    """Construct an Ollama Client with explicit host (Windows-safe)."""
    from ollama import Client  # local import keeps tests light
    return Client(host=OLLAMA_HOST)


def run_collection(
    profiles: list[dict],
    questions: list[dict],
    output_path: Path,
    respondents_per_profile: int,
    model: str = DEFAULT_MODEL,
) -> int:
    client = _build_client()
    total_written = 0
    for profile in profiles:
        for rep in range(respondents_per_profile):
            respondent_id = f"{profile['profile_id']}_{rep}"
            print(f"[main] collecting {respondent_id} ({profile['label']})")
            written = collect_respondent(
                client, respondent_id, profile, questions, output_path, model=model
            )
            print(f"[main]   wrote {written} new responses for {respondent_id}")
            total_written += written
    return total_written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1 POC pipeline")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Smoke test: 1 profile, 1 respondent, 1 question. Skips embed/analysis.",
    )
    parser.add_argument(
        "--skip-collect", action="store_true",
        help="Skip Ollama collection (use existing responses.jsonl)",
    )
    parser.add_argument(
        "--skip-embed", action="store_true",
        help="Skip embedding step",
    )
    parser.add_argument(
        "--skip-analysis", action="store_true",
        help="Skip analysis step",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model tag")
    args = parser.parse_args(argv)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    questions = load_questions(QUESTIONS_PATH)
    profiles = get_all_profiles()
    print(f"[main] loaded {len(questions)} questions, {len(profiles)} profiles")

    if args.dry_run:
        print("[main] DRY RUN: 1 respondent, 1 question, no embedding/analysis")
        if not args.skip_collect:
            run_collection(
                profiles=profiles[:1],
                questions=questions[:1],
                output_path=RESPONSES_PATH,
                respondents_per_profile=1,
                model=args.model,
            )
        return 0

    if not args.skip_collect:
        run_collection(
            profiles=profiles,
            questions=questions,
            output_path=RESPONSES_PATH,
            respondents_per_profile=RESPONDENTS_PER_PROFILE,
            model=args.model,
        )

    if not args.skip_embed:
        embed_responses(RESPONSES_PATH, EMBEDDINGS_PATH)

    if not args.skip_analysis:
        run_analysis(EMBEDDINGS_PATH)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
