"""Trainable classifier: character n-gram TF-IDF + logistic regression.

Character n-grams are a good fit for Roman Urdu: "acha", "achha" and
"achaa" share most of their n-grams, so spelling variants the model never
saw still land close to ones it did.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from .normalize import detect_script, normalize
from .scorer import SentimentResult

LABELS = ("negative", "neutral", "positive")

_LABEL_ALIASES = {
    "neg": "negative", "negative": "negative", "-1": "negative",
    "neu": "neutral", "neutral": "neutral", "neutal": "neutral", "0": "neutral",
    "pos": "positive", "positive": "positive", "1": "positive",
}


def _require_sklearn():
    try:
        import joblib  # noqa: F401
        from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "The trainable model needs scikit-learn: pip install 'jazbaat[ml]'"
        ) from exc


def canonical_label(raw: str) -> str:
    key = raw.strip().lower()
    if key not in _LABEL_ALIASES:
        raise ValueError(f"Unknown label {raw!r}; expected one of {LABELS}")
    return _LABEL_ALIASES[key]


def load_csv(
    path: str | Path, text_col: str = "text", label_col: str = "label"
) -> tuple[list[str], list[str]]:
    """Read a CSV with text and label columns. Rows with empty text are skipped."""
    texts, labels = [], []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = {text_col, label_col} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing column(s) {sorted(missing)}")
        for row in reader:
            text = (row[text_col] or "").strip()
            if not text:
                continue
            texts.append(text)
            labels.append(canonical_label(row[label_col]))
    return texts, labels


@dataclass
class EvalReport:
    accuracy: float
    macro_f1: float
    report: str

    def __str__(self) -> str:
        return f"accuracy={self.accuracy:.3f}  macro_f1={self.macro_f1:.3f}\n{self.report}"


class SentimentModel:
    """Scikit-learn pipeline wrapped with Jazbaat's normalization."""

    def __init__(self, pipeline=None) -> None:
        _require_sklearn()
        self.pipeline = pipeline or self._build()

    @staticmethod
    def _build():
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        return Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(2, 5),
                        min_df=1,
                        sublinear_tf=True,
                        preprocessor=normalize,
                    ),
                ),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0)),
            ]
        )

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "SentimentModel":
        self.pipeline.fit(list(texts), [canonical_label(l) for l in labels])
        return self

    def predict(self, texts: Iterable[str]) -> list[SentimentResult]:
        texts = list(texts)
        probs = self.pipeline.predict_proba(texts)
        classes = list(self.pipeline.classes_)
        out = []
        for text, p in zip(texts, probs):
            best = max(range(len(classes)), key=lambda k: p[k])
            pos = p[classes.index("positive")] if "positive" in classes else 0.0
            neg = p[classes.index("negative")] if "negative" in classes else 0.0
            out.append(
                SentimentResult(
                    label=classes[best],
                    score=float(pos - neg),
                    script=detect_script(text),
                    method="model",
                )
            )
        return out

    def evaluate(self, texts: Sequence[str], labels: Sequence[str]) -> EvalReport:
        from sklearn.metrics import accuracy_score, classification_report, f1_score

        gold = [canonical_label(l) for l in labels]
        pred = list(self.pipeline.predict(list(texts)))
        return EvalReport(
            accuracy=accuracy_score(gold, pred),
            macro_f1=f1_score(gold, pred, average="macro"),
            report=classification_report(gold, pred, zero_division=0),
        )

    def save(self, path: str | Path) -> None:
        import joblib

        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path: str | Path) -> "SentimentModel":
        """Load a model saved with :meth:`save`. Only load files you trust:
        joblib files can run code when opened."""
        import joblib

        return cls(joblib.load(path))
