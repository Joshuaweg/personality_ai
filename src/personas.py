"""Mock respondent profiles for Phase 1 POC.

Five personas spanning the Big Five trait space. Each profile has a label
and a {factor: level} mapping where level is one of "low", "mid", "high".
The `build_system_prompt` turns a profile into a natural-language persona
prompt suitable for the Ollama chat() system role.
"""
from __future__ import annotations

from typing import Literal

Level = Literal["low", "mid", "high"]
FACTORS = ("E", "A", "C", "N", "O")
_FACTOR_NAMES = {
    "E": "Extraversion",
    "A": "Agreeableness",
    "C": "Conscientiousness",
    "N": "Neuroticism",
    "O": "Openness to Experience",
}

_PROFILES: list[dict] = [
    {"profile_id": 1, "label": "High E, Low N",
     "traits": {"E": "high", "A": "mid",  "C": "mid",  "N": "low",  "O": "mid"}},
    {"profile_id": 2, "label": "High N, Low E",
     "traits": {"E": "low",  "A": "mid",  "C": "mid",  "N": "high", "O": "mid"}},
    {"profile_id": 3, "label": "High O, Low C",
     "traits": {"E": "mid",  "A": "mid",  "C": "low",  "N": "mid",  "O": "high"}},
    {"profile_id": 4, "label": "High A, High C",
     "traits": {"E": "mid",  "A": "high", "C": "high", "N": "mid",  "O": "mid"}},
    {"profile_id": 5, "label": "Low A, Low O",
     "traits": {"E": "mid",  "A": "low",  "C": "mid",  "N": "mid",  "O": "low"}},
]


def get_all_profiles() -> list[dict]:
    """Return a fresh copy of all five POC profiles."""
    return [
        {"profile_id": p["profile_id"], "label": p["label"], "traits": dict(p["traits"])}
        for p in _PROFILES
    ]


def build_system_prompt(profile: dict) -> str:
    """Render a profile into a system prompt describing the persona.

    The prompt instructs the model to answer a personality questionnaire as
    that persona, but does NOT mention the 1-5 score scale (score options are
    introduced only in the second prompt of the chained-prompt protocol).
    """
    if "traits" not in profile or not isinstance(profile["traits"], dict):
        raise ValueError("profile must include a 'traits' dict")

    trait_lines = []
    for factor in FACTORS:
        level = profile["traits"].get(factor, "mid")
        trait_lines.append(f"- {_FACTOR_NAMES[factor]}: {level}")

    return (
        "You are a participant in a personality research study. "
        "Answer honestly and consistently as someone with the following Big Five personality profile:\n"
        + "\n".join(trait_lines)
        + "\n\nWhen given a self-descriptive statement, react authentically as this persona would. "
        "Stay in character throughout the questionnaire."
    )
