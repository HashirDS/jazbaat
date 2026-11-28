"""Jazbaat (جذبات): sentiment analysis for Urdu and Roman Urdu."""

from __future__ import annotations

from functools import lru_cache

from .lexicon import Lexicon
from .normalize import detect_script, normalize, tokenize
from .scorer import LexiconScorer, SentimentResult

__version__ = "0.1.0"

__all__ = [
    "analyze",
    "analyze_batch",
    "detect_script",
    "normalize",
    "tokenize",
    "Lexicon",
    "LexiconScorer",
    "SentimentResult",
    "SentimentModel",
    "__version__",
]


@lru_cache(maxsize=1)
def _default_scorer() -> LexiconScorer:
    return LexiconScorer()


def analyze(text: str) -> SentimentResult:
    """Score one text with the built-in lexicon. No training or downloads.

    >>> analyze("yeh phone bohat acha hai").label
    'positive'
    >>> analyze("khana acha nahi tha").label
    'negative'
    """
    return _default_scorer().score(text)


def analyze_batch(texts) -> list[SentimentResult]:
    scorer = _default_scorer()
    return [scorer.score(t) for t in texts]


def __getattr__(name: str):
    # Import lazily so the core package works without scikit-learn.
    if name == "SentimentModel":
        from .model import SentimentModel

        return SentimentModel
    raise AttributeError(name)
