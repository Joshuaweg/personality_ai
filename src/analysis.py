"""POC validation analysis: factor distributions + UMAP/KMeans cluster check.

Loads `embeddings.jsonl`, computes per-profile Big Five factor totals, then
runs UMAP (10-dim cosine) + KMeans for cluster separation, plus a 2D UMAP
projection that gets saved as `data/umap_viz.png`.

POC PASS criterion (silhouette > 0.1 on the cluster space).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from src.questions import FACTORS, compute_factor_scores, load_questions

_DEFAULT_QUESTIONS = Path(__file__).resolve().parent.parent / "data" / "questions.json"
_DEFAULT_VIZ = Path(__file__).resolve().parent.parent / "data" / "umap_viz.png"
_DEFAULT_SUMMARY = Path(__file__).resolve().parent.parent / "data" / "analysis_summary.json"


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _factor_distributions_per_profile(
    records: list[dict], questions: list[dict]
) -> dict:
    """Compute per-profile factor totals (one total per respondent), then
    summarize each (profile, factor) cell as mean/std across respondents.
    """
    by_resp: dict[str, list[dict]] = defaultdict(list)
    profile_of: dict[str, tuple] = {}
    for rec in records:
        rid = rec["respondent_id"]
        by_resp[rid].append(rec)
        profile_of[rid] = (rec["profile_id"], rec["profile_label"])

    profile_totals: dict[tuple, dict[str, list[int]]] = defaultdict(
        lambda: {f: [] for f in FACTORS}
    )
    for rid, recs in by_resp.items():
        totals = compute_factor_scores(recs, questions)
        for f in FACTORS:
            profile_totals[profile_of[rid]][f].append(totals[f])

    summary: dict = {}
    for (pid, label), per_factor in sorted(profile_totals.items()):
        cell = {}
        for f in FACTORS:
            vals = per_factor[f]
            cell[f] = {
                "n": len(vals),
                "mean": round(mean(vals), 2) if vals else None,
                "std": round(stdev(vals), 2) if len(vals) > 1 else 0.0,
            }
        summary[f"{pid}:{label}"] = cell
    return summary


def run_analysis(
    embeddings_path: str | Path,
    questions_path: str | Path = _DEFAULT_QUESTIONS,
    viz_path: str | Path = _DEFAULT_VIZ,
    summary_path: str | Path = _DEFAULT_SUMMARY,
) -> dict:
    """Run full POC analysis. Returns summary dict (also printed + saved)."""
    import numpy as np
    import umap
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    import matplotlib
    matplotlib.use("Agg")  # no display required
    import matplotlib.pyplot as plt

    embeddings_path = Path(embeddings_path)
    viz_path = Path(viz_path)
    summary_path = Path(summary_path)

    records = _read_jsonl(embeddings_path)
    if not records:
        print(f"[analysis] no embeddings found at {embeddings_path}")
        return {"status": "no_data"}

    questions = load_questions(questions_path)
    factor_summary = _factor_distributions_per_profile(records, questions)

    # Build matrix + metadata
    vectors = np.array([rec["embedding"] for rec in records], dtype=float)
    profile_ids = np.array([rec["profile_id"] for rec in records])

    print(f"[analysis] loaded {len(records)} embeddings of dim {vectors.shape[1]}")

    # Cluster space (10-dim cosine UMAP)
    cluster_reducer = umap.UMAP(
        n_neighbors=min(40, max(2, len(records) - 1)),
        min_dist=0.0,
        n_components=min(10, max(2, len(records) - 2)),
        metric="cosine",
        random_state=42,
        n_jobs=1,
    )
    cluster_emb = cluster_reducer.fit_transform(vectors)

    n_clusters = min(5, max(2, len(np.unique(profile_ids))))
    kmeans = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init="auto",
        random_state=42,
    )
    labels = kmeans.fit_predict(cluster_emb)

    sil: float | None = None
    if len(np.unique(labels)) > 1 and len(records) > n_clusters:
        sil = float(silhouette_score(cluster_emb, labels, metric="euclidean"))

    # Viz space (2D)
    viz_reducer = umap.UMAP(
        n_neighbors=min(15, max(2, len(records) - 1)),
        min_dist=0.1,
        n_components=min(2, max(2, len(records) - 2)),
        metric="cosine",
        random_state=42,
        n_jobs=1,
    )
    viz_emb = viz_reducer.fit_transform(vectors)

    viz_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(viz_emb[:, 0], viz_emb[:, 1], c=profile_ids, cmap="tab10", s=20, alpha=0.8)
    ax.set_title("IPIP responses — UMAP 2D (colored by profile_id)")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    fig.colorbar(scatter, ax=ax, label="profile_id")
    fig.tight_layout()
    fig.savefig(viz_path, dpi=120)
    plt.close(fig)

    pass_threshold = 0.1
    poc_pass = bool(sil is not None and sil > pass_threshold)

    summary = {
        "n_records": len(records),
        "n_profiles": int(len(np.unique(profile_ids))),
        "factor_distributions": factor_summary,
        "silhouette": sil,
        "silhouette_threshold": pass_threshold,
        "poc_pass": poc_pass,
        "viz_path": str(viz_path),
    }

    # Pretty print
    print("\n=== POC Validation Summary ===")
    print(f"records: {summary['n_records']}, profiles: {summary['n_profiles']}")
    print("\nFactor totals per profile (mean +/- std), n=respondents:")
    for profile_key, cell in factor_summary.items():
        bits = []
        for f in FACTORS:
            c = cell[f]
            bits.append(f"{f}={c['mean']:.1f}+/-{c['std']:.1f}")
        n_resp = next(iter(cell.values()))["n"]
        print(f"  [{profile_key}] (n={n_resp}) " + " ".join(bits))
    print(f"\nSilhouette score: {sil}")
    print(f"POC pass (>{pass_threshold}): {poc_pass}")
    print(f"Viz saved: {viz_path}")

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary saved: {summary_path}")

    return summary
