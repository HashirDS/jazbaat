"""Rule-based sentiment scoring with negation and intensifiers.

Works with no training data, which makes it a useful baseline and a fallback
when a trained model is not available.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .lexicon import Lexicon
from .normalize import Script, detect_script, normalize, tokenize

Label = str  # "positive" | "negative" | "neutral"

# Look this many tokens after a sentiment word for a negator
# ("acha nahi hai"), and this many before ("nahi acha").
NEGATION_AFTER = 2
NEGATION_BEFORE = 2
NEUTRAL_BAND = 0.05
_ALPHA = 15.0  # squashes the raw sum into (-1, 1), as in VADER


@dataclass
class Hit:
    token: str
    weight: float
    negated: bool = False
    intensity: float = 1.0

    @property
    def value(self) -> float:
        sign = -1.0 if self.negated else 1.0
        return sign * self.weight * self.intensity


@dataclass
class SentimentResult:
    label: Label
    score: float  # -1 (negative) .. +1 (positive)
    script: Script
    hits: list[Hit] = field(default_factory=list)
    method: str = "lexicon"

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "score": round(self.score, 4),
            "script": self.script,
            "method": self.method,
            "hits": [
                {"token": h.token, "value": round(h.value, 3), "negated": h.negated}
                for h in self.hits
            ],
        }


def label_for(score: float) -> Label:
    if score > NEUTRAL_BAND:
        return "positive"
    if score < -NEUTRAL_BAND:
        return "negative"
    return "neutral"


class LexiconScorer:
    """Score text by summing lexicon weights, with negation and intensity."""

    def __init__(self, lexicon: Lexicon | None = None) -> None:
        self.lexicon = lexicon or Lexicon.default()

    def score(self, text: str) -> SentimentResult:
        script = detect_script(text)
        tokens = tokenize(normalize(text))
        hits: list[Hit] = []
        lex = self.lexicon

        for i, tok in enumerate(tokens):
            weight = lex.weight(tok)
            if weight is None:
                continue
            hit = Hit(token=tok, weight=weight)

            before = tokens[max(0, i - NEGATION_BEFORE) : i]
            after = tokens[i + 1 : i + 1 + NEGATION_AFTER]
            negated = any(lex.is_negator(t, before=True) for t in before) or any(
                lex.is_negator(t, before=False) for t in after
            )
            hit.negated = negated

            if i > 0:
                hit.intensity = lex.intensity(tokens[i - 1])
            hits.append(hit)

        raw = sum(h.value for h in hits)
        score = raw / math.sqrt(raw * raw + _ALPHA)
        return SentimentResult(label=label_for(score), score=score, script=script, hits=hits)
