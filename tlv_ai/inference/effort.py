"""Effort-Stufen: wie lange das Modell vor und während der Antwort „nachdenkt“.

- low    – Standard: direktes Antworten wie bisher.
- medium – Das Modell beginnt jede Antwort mit einem <|think|>-Block (Denkbudget),
           darf die Antwort erst nach einer Mindestlänge beenden und bekommt mehr Tokens.
- high   – Wie medium, aber mit deutlich größerem Denk- und Antwortbudget und etwas
           niedrigerer Temperatur für konzentriertere, kohärentere Antworten.

Das Denkbudget wird im Generator erzwungen („Budget Forcing“): Vor `min_tokens` kann das
Modell den Denkblock nicht schließen, ab `max_tokens` wird <|/think|> automatisch eingefügt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from tlv_ai.core.config import SamplingConfig

EffortLevel = Literal["low", "medium", "high"]
EFFORT_LEVELS: tuple[str, ...] = ("low", "medium", "high")
DEFAULT_EFFORT: EffortLevel = "low"
THINK_PREFIX = "<|think|>\n"
_MAX_NEW_TOKENS = 4096  # Obergrenze aus SamplingConfig


@dataclass(frozen=True)
class ThinkBudget:
    """Grenzen für den erzwungenen <|think|>-Block (in Tokens)."""

    min_tokens: int
    max_tokens: int


@dataclass(frozen=True)
class EffortProfile:
    level: str
    label: str
    description: str
    think: ThinkBudget | None
    min_answer_tokens: int
    token_factor: float
    temperature_factor: float


EFFORT_PROFILES: dict[str, EffortProfile] = {
    "low": EffortProfile(
        level="low",
        label="Low",
        description="Schnell, direkte Antwort",
        think=None,
        min_answer_tokens=6,
        token_factor=1.0,
        temperature_factor=1.0,
    ),
    "medium": EffortProfile(
        level="medium",
        label="Medium",
        description="Denkt kurz nach",
        think=ThinkBudget(min_tokens=32, max_tokens=256),
        min_answer_tokens=40,
        token_factor=2.0,
        temperature_factor=0.9,
    ),
    "high": EffortProfile(
        level="high",
        label="High",
        description="Denkt gründlich nach",
        think=ThinkBudget(min_tokens=96, max_tokens=768),
        min_answer_tokens=96,
        token_factor=4.0,
        temperature_factor=0.8,
    ),
}


def get_effort(level: str | None) -> EffortProfile:
    """Liefert das Profil zur Stufe; Unbekanntes/None fällt auf den Standard (low) zurück."""
    return EFFORT_PROFILES.get((level or DEFAULT_EFFORT).lower(), EFFORT_PROFILES[DEFAULT_EFFORT])


def effort_sampling(base: SamplingConfig, level: str | None) -> SamplingConfig:
    """Skaliert Antwortlänge und Temperatur passend zur Effort-Stufe (low = unverändert)."""
    prof = get_effort(level)
    if prof.level == DEFAULT_EFFORT:
        return base
    think_tokens = prof.think.max_tokens if prof.think else 0
    max_new = min(_MAX_NEW_TOKENS, int(base.max_new_tokens * prof.token_factor) + think_tokens)
    return base.model_copy(
        update={
            "max_new_tokens": max(base.max_new_tokens, max_new),
            "temperature": round(base.temperature * prof.temperature_factor, 4),
        }
    )
