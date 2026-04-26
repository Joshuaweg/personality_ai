# AI Personality Psycholinguistic Experiment

A research pipeline investigating whether AI language models exhibit measurable personality traits through psycholinguistic analysis. Builds on Singh & Aarabhi (2023) by adding a linguistic validation layer to numeric Big Five scores, using a chained response-then-score methodology and embedding-based cluster analysis.

---

## Overview

The experiment runs in three phases:

| Phase | Description | Status |
|-------|-------------|--------|
| 1 — POC | Validate pipeline using LLaMA-generated mock human data | **Complete** |
| 2 — Human baseline | Collect true psycholinguistic data from human subjects | **In progress** |
| 3 — AI assessment | Assess AI models against the human baseline | Planned |

---

## Phase 1 — POC Results

The POC used LLaMA 3.1 8B (via Ollama) to simulate 25 mock respondents across 5 personality profiles, each answering all 50 IPIP questions. 1,250 response+score pairs were collected, embedded, and clustered.

**Validation criteria — all passed:**

| Criterion | Result |
|-----------|--------|
| All 50 questions produced parseable response+score pairs | PASS |
| Numeric scores match intended persona profiles | PASS |
| Embeddings show cluster separation by profile | PASS — silhouette 0.69 (threshold 0.1) |
| Pipeline ran end to end without infrastructure failures | PASS |

**Factor score distributions (mean ± std, scale 10–50):**

| Profile | E | A | C | N | O |
|---------|---|---|---|---|---|
| High E, Low N | **42.8 ± 2.4** | 37.0 ± 1.6 | 29.4 ± 1.1 | **23.6 ± 2.0** | 35.6 ± 2.3 |
| High N, Low E | **25.6 ± 1.3** | 31.8 ± 1.3 | 30.0 ± 1.4 | **41.0 ± 1.6** | 29.2 ± 1.1 |
| High O, Low C | 30.6 ± 1.5 | 33.2 ± 1.1 | **27.6 ± 1.1** | 35.6 ± 0.6 | **39.2 ± 3.0** |
| High A, High C | 29.0 ± 0.7 | **39.4 ± 2.1** | **34.4 ± 1.1** | 32.4 ± 0.9 | 31.6 ± 1.1 |
| Low A, Low O | 31.8 ± 3.0 | **27.0 ± 2.0** | 30.6 ± 2.0 | 33.6 ± 2.3 | **26.0 ± 2.9** |

All target dimensions (bold) score in the correct direction. Within-profile standard deviations are low (0.55–3.0), indicating LLaMA is highly self-consistent within a persona — this will serve as a comparison point in Phase 3.

**Cluster separation:** Silhouette score of **0.69** indicates strong, well-separated clusters in the embedding space. Linguistic responses alone (without access to numeric scores) separate cleanly by personality profile.

---

## Methodology

### Instrument

IPIP 50-item Big Five Factor Markers (Goldberg, 1992). Fully public domain. Factors: Extraversion (E), Agreeableness (A), Conscientiousness (C), Neuroticism (N), Openness (O). Each factor scored from 10 items (range 10–50); negatively keyed items are reverse-scored before summing.

MBTI is explicitly excluded — it is commercially proprietary and has no clean mapping to the Big Five (McCrae & Costa, 1989).

### Chained Prompt Design

For each question, two separate API calls are made in order:

1. **Response call** — model asked for one sentence describing its reaction. Score options are not shown (prevents anchor bias).
2. **Score call** — model shown the original question and its generated sentence, then asked for a 1–5 rating.

The response precedes the score so the linguistic output is not conditioned on a pre-committed number.

### Embedding Model

`sentence-transformers/all-mpnet-base-v2` — open source, strong semantic similarity performance, runs on CPU (leaving GPU available for Ollama generation).

### Cluster Analysis

- Dimensionality reduction for clustering: UMAP (10-dim, cosine metric, `n_neighbors=40`)
- Clustering: KMeans (`n_clusters=5`, `random_state=42`)
- Visualization: separate 2D UMAP projection (visualization only — cluster membership validated in 10-dim space to avoid density distortion artifacts)

---

## Project Structure

```
personality_ai/
├── data/
│   ├── questions.json         # IPIP 50-item bank with factor + keying metadata
│   ├── human_responses.jsonl  # Human participant responses + demographics (runtime output)
│   ├── responses.jsonl        # Mock LLaMA responses (Phase 1 output)
│   ├── embeddings.jsonl       # Embedded responses (runtime output)
│   ├── analysis_summary.json  # Cluster + validation results (runtime output)
│   └── umap_viz.png           # 2D UMAP visualization (runtime output)
├── form/
│   └── index.html             # Self-contained questionnaire UI (vanilla HTML/CSS/JS)
├── src/
│   ├── questions.py           # Load questions, reverse-scoring, factor score computation
│   ├── personas.py            # Mock respondent profiles + system prompt builder
│   ├── collector.py           # Chained Ollama prompt runner, JSONL writer
│   ├── embedder.py            # sentence-transformers embedding pipeline
│   ├── analysis.py            # UMAP + KMeans + silhouette + visualization
│   ├── server.py              # Flask server for human data collection
│   └── main.py                # Orchestration entry point (Phase 1)
├── tests/
│   ├── test_questions.py      # 14 tests — scoring, reverse-keying, factor counts
│   └── test_collector.py      # 22 tests — chaining, score parsing, JSONL atomicity
├── doc/
│   └── plan.md                # Full experiment design document
└── requirements.txt
```

---

## Setup

Requirements: Python 3.12, Ollama with `llama3.1:8b` pulled, CUDA toolkit (for Ollama GPU inference).

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### Phase 1 — Run the mock data pipeline

```bash
python src/main.py
```

Flags:
```
--dry-run        Run one respondent, one question (no Ollama required for structure check)
--skip-collect   Skip data collection, use existing responses.jsonl
--skip-embed     Skip embedding, use existing embeddings.jsonl
```

### Phase 2 — Run the human data collection server

```bash
python src/server.py
```

Then open `http://localhost:5000` in a browser. The questionnaire will:

1. Present all 50 IPIP statements one at a time
2. Collect a free-text sentence response before showing the rating scale (prevents anchor bias)
3. Collect a 1–5 Likert rating, with the participant's own sentence quoted back to them
4. Optionally collect demographic information (age range, gender, native language, country, education) after the final question — all fields are optional with "Prefer not to say"
5. Resume automatically if a session is interrupted

Responses are saved to `data/human_responses.jsonl`. Each question produces one record:

```json
{
  "respondent_id": "h_abc123",
  "question_id": 1,
  "factor": "E",
  "keying": "+",
  "question_text": "Am the life of the party.",
  "response": "I genuinely enjoy being surrounded by people at social events.",
  "score": 4,
  "timestamp": "2026-04-26T10:23:41.000Z"
}
```

Demographics are stored as a separate record per respondent (joined by `respondent_id` at analysis time):

```json
{
  "type": "demographics",
  "respondent_id": "h_abc123",
  "age_range": "25_34",
  "gender": "woman",
  "native_language": "English",
  "country": "United States",
  "education": "graduate",
  "timestamp": "2026-04-26T10:41:02.000Z"
}
```

### Run tests

```bash
python -m pytest tests/ -v
```

---

## What's Next

### Phase 2 — Human Baseline

The data collection form and server are built. Remaining work:

- Determine population, recruitment method (Prolific, MTurk, university subjects), and minimum sample size
- IRB/ethics review
- Randomize item order per participant to control for order effects
- Build analysis pipeline for human data: embed `human_responses.jsonl`, join demographics, compute factor scores, build psycholinguistic reference space

From the human data the pipeline will build:
- Embedding centroids per Big Five factor (high vs. low scorers)
- Intra-factor variance (natural spread within a personality group)
- Response-score coherence baseline (do humans who use certain language give consistent scores?)
- Demographic controls — isolate personality-linked language from age, native language, and cultural background effects

### Phase 3 — AI Model Assessment

Apply the validated pipeline to AI models and compare their linguistic embeddings against the human baseline.

**Models planned:**
- LLaMA 3.1 8B via Ollama (local)
- GPT-4o (OpenAI API)
- Claude Sonnet (Anthropic API)

Each model will complete the 50-question assessment at minimum 3 times, at temperature 0 and default temperature, to measure linguistic and numeric consistency across runs.

**Key analysis questions:**
- Does the AI's linguistic response cluster within a human personality region?
- Is the AI's numeric score consistent with its linguistic embedding position?
- Does AI language occupy a qualitatively different region from all human personality types?
- Is response consistency a function of temperature or model size?

---

## Known Limitations

- **Phase 1 circularity:** LLaMA simulates humans and is also the subject of assessment. Phase 1 results are pipeline validation only, not scientific findings.
- **Embedding model neutrality:** `all-mpnet-base-v2` was not trained on psychometric data. Fine-tuning on psycholinguistic text is a noted future enhancement.
- **AI post-hoc rationalization:** AI one-sentence responses may constitute plausible linguistic rationalization rather than genuine reflection of the scoring process. This is a core interpretive limitation to be addressed in the discussion.
- **Non-determinism at temperature 0:** Even at temperature 0, LLM outputs are not guaranteed identical across runs. Controlled for by running multiple samples per condition.

---

## References

- Goldberg, L. R. (1992). The development of markers for the Big-Five factor structure. *Psychological Assessment, 4*, 26–42.
- McCrae, R. R., & Costa, P. T. (1989). Reinterpreting the Myers-Briggs Type Indicator from the perspective of the five-factor model of personality. *Journal of Personality, 57*(1), 17–40.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP 2019.*
- Singh, U., & Aarabhi, P. (2023). Can AI have a personality? *2023 IEEE Conference on Artificial Intelligence (CAI).*
