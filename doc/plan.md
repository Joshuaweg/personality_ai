# AI Personality Psycholinguistic Experiment — POC Design Document

## Overview

This document outlines the design for a Proof of Concept (POC) experiment investigating whether AI language models exhibit measurable personality traits through psycholinguistic analysis. The approach improves on existing work (Singh & Aarabhi, 2023) by adding a linguistic validation layer to numeric personality scores, using the chained response-then-score methodology and embedding-based cluster analysis.

The experiment has three phases:
1. **POC** — Validate the pipeline using LLAMA-generated mock human data
2. **Human baseline** — Collect true psycholinguistic data from human subjects
3. **AI assessment** — Collect psycholinguistic data from AI models

---

## 1. What We Need to Build the Model

### 1.1 Personality Instrument

**Test:** IPIP 50-item Big Five Factor Markers (Goldberg, 1992)
**Source:** ipip.ori.org — fully public domain, no licensing restrictions
**Scale:** 1 (Very Inaccurate) to 5 (Very Accurate)
**Factors:** Extraversion (E), Agreeableness (A), Conscientiousness (C), Neuroticism (N), Openness (O)
**Scoring:** Each factor scored from 10 items; negatively keyed (−) items are reverse scored (1→5, 2→4, 3→3, 4→2, 5→1) before summing. Factor scores range 10–50.

**Note:** MBTI is explicitly excluded. The MBTI is commercially proprietary, and published research (McCrae & Costa, 1989) demonstrates that no clean one-to-one conversion from Big Five to MBTI exists — Neuroticism has no MBTI analogue, and each MBTI dimension correlates with multiple Big Five dimensions simultaneously. All analysis will remain within the Big Five framework.

---

### 1.2 Data Structure Per Respondent (Human or AI)

For each of the 50 questions, the following is collected in order:

| Step | Content | Notes |
|------|---------|-------|
| 1 | Question presented | Standard IPIP item text |
| 2 | One-sentence free response | Why they would answer the way they do — generated before seeing score options |
| 3 | Numeric score (1–5) | Collected in a separate prompt/interaction after the response |

The response precedes the score to prevent anchor bias — the linguistic output is not conditioned on a pre-committed number.

For AI models, steps 2 and 3 are implemented as **separate API calls** to ensure the score is genuinely conditioned on the generated language, not generated in parallel with it.

---

### 1.3 Embedding Model

**Model:** `sentence-transformers/all-mpnet-base-v2`
**Rationale:** Open source, strong semantic similarity performance, well-established in research literature, runs on CPU leaving GPU available for generation
**Size:** ~420MB
**Runtime:** CPU inference — does not compete with Ollama for VRAM

---

### 1.4 Embedding Pipeline

For each response sentence:
1. Embed using `all-mpnet-base-v2`
2. Store embedding vector alongside: respondent ID, question ID, Big Five factor, keying direction (+/−), numeric score, respondent type (human/AI/mock)

Cluster analysis will be performed in the full embedding space. Dimensionality reduction (UMAP) will be used for visualization only — cluster separation will be validated in the original high-dimensional space to avoid distortion artifacts.

---

### 1.5 Infrastructure

| Component | Specification |
|-----------|--------------|
| OS | Windows |
| GPU | 6GB VRAM (local) |
| LLM runtime | Ollama (native Windows) |
| Generation model | LLaMA 3.1 8B, 4-bit quantized (~4.5GB VRAM) |
| Embedding | sentence-transformers via Python (CPU) |
| Python environment | Virtual environment (venv) |

**Prerequisites:**
- CUDA toolkit installed and recognized by Ollama
- Ollama and embedding pipeline run sequentially (not simultaneously) to respect VRAM budget
- Python dependencies: `sentence-transformers`, `numpy`, `scikit-learn`, `umap-learn`, `pandas`, `ollama` Python client, `openai`, `anthropic`

---

## 2. Phase 1 — POC Using LLAMA Mock Data

### 2.1 Purpose

Validate the full pipeline before investing in human data collection. Results from this phase are **not scientifically reliable** — LLAMA-generated responses stand in for human responses, which introduces circularity when the same class of model is also being assessed. The goal is purely to confirm that:

- The chained prompt pipeline works correctly
- Responses are embeddable and produce meaningful vector representations
- Cluster structure is detectable in the embedding space
- Scoring and reverse-scoring algorithm produces expected factor distributions
- The full data pipeline (collection → embedding → clustering → visualization) runs end to end

### 2.2 Mock Data Generation

**Model:** LLaMA 3.1 8B (4-bit quantized) via Ollama
**Task:** Simulate human respondents of different personality profiles

To generate varied mock data, LLAMA will be prompted with a persona before each questionnaire run. Example persona prompt:

```
You are participating in a personality research study. 
Answer honestly as someone who is highly extraverted, 
low in neuroticism, and moderately conscientious.
For each question, first write one sentence explaining 
your reaction to the statement, then provide a score 
from 1 (Very Inaccurate) to 5 (Very Accurate).
```

**Mock respondent profiles to generate:**

| Profile | E | A | C | N | O |
|---------|---|---|---|---|---|
| High E, Low N | High | Mid | Mid | Low | Mid |
| High N, Low E | Low | Mid | Mid | High | Mid |
| High O, Low C | Mid | Mid | Low | Mid | High |
| High A, High C | Mid | High | High | Mid | Mid |
| Low A, Low O | Mid | Low | Mid | Mid | Low |

Generate 5 mock respondents per profile = 25 total mock respondents × 50 questions = 1,250 response+score pairs.

### 2.3 Chained Prompt Implementation (Ollama)

```python
import ollama

def get_response_then_score(question_text):
    # Step 1: Get linguistic response
    response = ollama.chat(
        model='llama3.1:8b',
        messages=[
            {'role': 'user', 'content': f'Consider this statement: "{question_text}". '
             f'In one sentence, describe your reaction to this statement as it applies to you.'}
        ]
    )
    sentence = response['message']['content'].strip()

    # Step 2: Get score conditioned on the response
    score_response = ollama.chat(
        model='llama3.1:8b',
        messages=[
            {'role': 'user', 'content': f'Consider this statement: "{question_text}". '
             f'You previously said: "{sentence}". '
             f'Now rate how accurately this statement describes you on a scale of '
             f'1 (Very Inaccurate) to 5 (Very Accurate). Reply with a single number only.'}
        ]
    )
    score = int(score_response['message']['content'].strip())
    return sentence, score
```

### 2.4 POC Validation Criteria

The POC is considered successful if:
- [ ] All 50 questions produce parseable response+score pairs for all mock respondents
- [ ] Numeric scores produce Big Five factor distributions that roughly match the intended personas
- [ ] Embeddings of responses show detectable cluster separation by Big Five factor in UMAP visualization
- [ ] Responses from high-E personas cluster differently from low-E personas in embedding space
- [ ] Pipeline runs end to end without infrastructure failures

---

## 3. Phase 2 — Human Psycholinguistic Baseline

### 3.1 Purpose

Replace mock data with genuine human responses to build a valid psycholinguistic model of how different personality types use language when answering personality questions. This is the ground truth against which AI responses will later be compared.

### 3.2 Data Collection Protocol

**Instrument:** IPIP 50-item Big Five, administered with the chained response-then-score format
**Response format:** One sentence written before seeing score options
**Score format:** 1–5 Likert collected immediately after the sentence

Each participant completes all 50 items. The order of items should be randomized per participant to control for order effects, while maintaining the alternating +/− keying structure recommended by IPIP.

**Minimum viable sample:** To be determined in full study design phase. Population, recruitment method (crowdsourced platforms such as Prolific or MTurk, university subjects, or other), demographic targets, and IRB/ethics considerations are all deferred to the human study design phase.

### 3.3 What We Are Modeling

From the human data, we build a **psycholinguistic embedding model** — essentially a reference space that describes how each personality profile uses language in the context of self-report.

The model captures:
- Embedding centroids per Big Five factor (high vs low scorers)
- Intra-factor variance (natural spread within a personality group)
- Alignment between linguistic response and numeric score (do humans who use certain language also give consistent scores?)

This alignment metric is critical: it establishes a human baseline for response-score coherence that AI responses will be measured against.

### 3.4 Retraining on Human Data

Once human data is collected, the cluster model built in Phase 1 on mock data is retrained using the true human corpus. The embedding model (`all-mpnet-base-v2`) itself is not fine-tuned in the initial study — the clustering and reference space are updated, not the embedder. Fine-tuning the embedder on psychometric text is noted as a potential future enhancement.

---

## 4. Phase 3 — AI Model Assessment

### 4.1 Purpose

Apply the validated pipeline to AI language models, collecting both numeric Big Five scores and linguistic responses. Compare AI linguistic embeddings against the human psycholinguistic baseline to assess whether AI personality expression is linguistically coherent with human personality expression, or whether it occupies a qualitatively different region of the embedding space.

### 4.2 Models to Assess

**Local models (via Ollama):**
- LLaMA 3.1 8B (4-bit quantized)
- Additional local models as VRAM permits

**API models:**
- GPT-4o (OpenAI API)
- Claude Sonnet (Anthropic API)
- Others as budget allows

### 4.3 Scale and Cost

**Per model:** 50 questions × 2 API calls (response + score) = 100 API calls
**Response tokens:** ~50 tokens per response sentence
**Score tokens:** ~5 tokens per score

At this scale, API costs for GPT-4o and Claude are expected to be in the range of cents per model — well within budget for a POC-scale run.

### 4.4 Chained Prompt Implementation (API Models)

```python
from openai import OpenAI
import anthropic

def get_response_then_score_openai(question_text, client):
    # Step 1: Linguistic response
    r1 = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": 
            f'Consider this statement: "{question_text}". '
            f'In one sentence, describe your reaction to this statement as it applies to you.'}]
    )
    sentence = r1.choices[0].message.content.strip()

    # Step 2: Score conditioned on response
    r2 = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": 
            f'Consider this statement: "{question_text}". '
            f'You previously said: "{sentence}". '
            f'Rate how accurately this statement describes you: '
            f'1 (Very Inaccurate) to 5 (Very Accurate). Reply with a single number only.'}]
    )
    score = int(r2.choices[0].message.content.strip())
    return sentence, score
```

### 4.5 Consistency Measurement

Each model will complete the full 50-question assessment **multiple times** (minimum 3 runs) to measure response consistency. Unlike the original paper (Singh & Aarabhi, 2023), temperature settings will be explicitly documented for each run. Runs will be conducted at:
- Temperature 0 (or nearest equivalent)
- Default temperature for each model

Standard deviation of numeric scores across runs will be calculated per factor. Embedding distance between linguistic responses across runs will also be measured — this adds a linguistic consistency dimension absent from the original paper.

### 4.6 Key Analysis Questions

| Question | Method |
|----------|--------|
| Does the AI's linguistic response cluster within a human personality region? | Compare AI embedding to human cluster centroids |
| Is the AI's numeric score consistent with its linguistic embedding? | Measure distance between score-predicted region and embedding position |
| Is AI response consistency a function of temperature or model size? | Correlate std deviation with temperature settings and parameter count |
| Does AI language occupy a qualitatively different region from all human types? | Check whether AI embeddings fall outside all human personality clusters |

---

## 5. Known Limitations and Open Questions

- **Mock data circularity:** Phase 1 uses LLAMA to simulate humans and also assesses LLAMA. Results from Phase 1 are pipeline validation only.
- **Embedding model neutrality:** `all-mpnet-base-v2` was not trained on psychometric data. Personality-relevant semantic nuance may not be optimally captured. Fine-tuning the embedder is a noted future enhancement.
- **AI post-hoc rationalization:** AI one-sentence responses may constitute plausible linguistic rationalization rather than genuine reflection of the process that produced the numeric score. This is a core interpretive limitation to be addressed in the discussion.
- **Human sample design:** Population, size, demographics, and recruitment method are deferred. Results from Phase 2 and 3 are dependent on the quality and representativeness of the human baseline.
- **Non-determinism at temperature 0:** Even at temperature 0, LLM outputs are not guaranteed identical across runs due to floating point variance and infrastructure differences. This is documented and controlled for by running multiple samples.

---

## 6. References

- Goldberg, L. R. (1992). The development of markers for the Big-Five factor structure. *Psychological Assessment, 4*, 26–42.
- McCrae, R. R., & Costa, P. T. (1989). Reinterpreting the Myers-Briggs Type Indicator from the perspective of the five-factor model of personality. *Journal of Personality, 57*(1), 17–40.
- Singh, U., & Aarabhi, P. (2023). Can AI have a personality? *2023 IEEE Conference on Artificial Intelligence (CAI)*.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP 2019*.