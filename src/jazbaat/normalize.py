"""Text normalization for Urdu script and Roman Urdu.

Urdu text from social media is messy: the same word can be typed with
Arabic or Urdu code points, with or without diacritics, and Roman Urdu has
no fixed spelling at all ("acha", "achha", "achaaa"). Everything here is
about making equivalent text look identical before scoring.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

Script = Literal["urdu", "roman", "mixed", "unknown"]

# Arabic code points that look the same as Urdu ones but are different
# characters. Keyboards and copy-paste mix them freely.
_CHAR_MAP = {
    "ي": "ی",  # ARABIC YEH            -> FARSI/URDU YEH
    "ى": "ی",  # ALEF MAKSURA          -> FARSI/URDU YEH
    "ك": "ک",  # ARABIC KAF            -> KEHEH (Urdu kaf)
    "ه": "ہ",  # ARABIC HEH            -> HEH GOAL (Urdu heh)
    "ۀ": "ۂ",  # HEH WITH YEH ABOVE    -> HEH GOAL WITH HAMZA
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
}
_TRANSLATE = str.maketrans(_CHAR_MAP)

# Diacritics (zabar, zer, pesh, tashdeed, sukun...), superscript alef,
# tatweel, zero-width characters and the emoji variation selector.
_STRIP_RE = re.compile("[ً-ْٰـ​-‍﻿️]")

# Runs of 3+ identical letters: "achaaaa" -> "achaa" (then handled below),
# "بہتتتت" -> "بہت". Elongation is common in informal writing.
_ELONGATION_RE = re.compile(r"(.)\1{2,}")

_URDU_CHAR_RE = re.compile("[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
_LATIN_CHAR_RE = re.compile("[A-Za-z]")

# Words, or single non-space symbols (punctuation, emoji). Urdu punctuation
# (۔ ، ؟ ؛) is not matched by \w, so it becomes its own token.
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"[@#](\w+)")


def detect_script(text: str) -> Script:
    """Return which writing system dominates ``text``.

    "mixed" means both scripts make up at least 20% of the letters, which is
    common in code-switched posts.
    """
    urdu = len(_URDU_CHAR_RE.findall(text))
    latin = len(_LATIN_CHAR_RE.findall(text))
    total = urdu + latin
    if total == 0:
        return "unknown"
    share = urdu / total
    if share >= 0.8:
        return "urdu"
    if share <= 0.2:
        return "roman"
    return "mixed"


def normalize_urdu(text: str) -> str:
    """Unify Urdu script: one code point per letter, no diacritics."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_TRANSLATE)
    text = _STRIP_RE.sub("", text)
    return text


def normalize_roman(text: str) -> str:
    """Lowercase Roman Urdu.

    Elongation ("ACHAAAA") is squashed to two letters in :func:`normalize`.
    Two-letter runs are kept because they are often real spelling ("accha",
    "pyaar"); the lexicon matches spelling variants itself.
    """
    return text.lower()


def normalize(text: str, *, strip_urls: bool = True) -> str:
    """Normalize mixed Urdu / Roman Urdu / English text for analysis."""
    if strip_urls:
        text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(r"\1", text)  # keep hashtag words, drop the sign
    text = normalize_urdu(text)
    text = normalize_roman(text)
    text = _ELONGATION_RE.sub(r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Split normalized text into word and symbol tokens."""
    return _TOKEN_RE.findall(text)
