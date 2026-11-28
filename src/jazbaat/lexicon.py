"""Seed sentiment lexicon for Urdu script and Roman Urdu.

Weights run from -3 (very negative) to +3 (very positive). Each entry lists
the Urdu-script form first, then common Roman Urdu spellings. The lexicon is
deliberately small and hand-checked; extend it with :func:`Lexicon.add` or a
TSV file (``word<TAB>weight``) rather than auto-generated word lists.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from .normalize import normalize

# (weight, [spellings...])
_SENTIMENT: list[tuple[float, list[str]]] = [
    # ---- positive -------------------------------------------------------
    (2.0, ["اچھا", "اچھی", "اچھے", "acha", "accha", "achha", "achi", "achhi", "ache", "achay", "achy"]),
    (3.0, ["بہترین", "behtareen", "behtreen", "bahtareen", "behtarin", "behtreen"]),
    (2.0, ["بہتر", "behtar", "behter"]),
    (3.0, ["شاندار", "shandar", "shaandaar", "shandaar"]),
    (3.0, ["زبردست", "zabardast", "zbrdst", "zaberdast"]),
    (3.0, ["کمال", "kamaal", "kamal", "kmaal"]),
    (2.0, ["خوبصورت", "khubsurat", "khoobsurat", "khubsoorat", "khobsurat"]),
    (2.0, ["خوش", "khush", "khoosh"]),
    (2.0, ["خوشی", "khushi"]),
    (2.0, ["پسند", "pasand", "psnd"]),
    (2.0, ["مزہ", "مزے", "maza", "mazaa", "mazay", "maze", "mazy"]),
    (2.0, ["شکریہ", "shukriya", "shukria", "shukriyaa", "shukrya"]),
    (3.0, ["محبت", "mohabbat", "muhabbat", "mohabat", "muhabat"]),
    (2.0, ["پیار", "pyar", "pyaar", "piyar"]),
    (2.0, ["پیارا", "پیاری", "pyara", "pyari", "pyaara", "pyaari"]),
    (2.0, ["عمدہ", "umda", "umdah"]),
    (2.0, ["کامیاب", "kamyab", "kaamyab", "kamiyab"]),
    (2.0, ["کامیابی", "kamyabi", "kaamyabi", "kamiyabi"]),
    (1.0, ["آسان", "asaan", "asan", "aasaan"]),
    (2.0, ["مفید", "mufeed", "mufid"]),
    (2.0, ["لاجواب", "lajawab", "laajawab"]),
    (2.0, ["مبارک", "mubarak", "mubarik"]),
    (1.0, ["سستا", "سستی", "sasta", "sasti"]),
    (2.0, ["ماشاءاللہ", "ماشاللہ", "mashallah", "mashaallah", "mashaAllah"]),
    (1.0, ["جیت", "jeet", "jeeta"]),
    (2.0, ["خوشگوار", "khushgawar", "khushgwar"]),
    (2.0, ["مطمئن", "mutmain", "mutmaeen"]),
    # ---- negative -------------------------------------------------------
    (-2.0, ["برا", "بری", "برے", "bura", "buri", "buray", "bure", "bury"]),
    (-3.0, ["بدترین", "badtareen", "badtreen", "badtarin"]),
    (-2.0, ["خراب", "kharab", "kharaab", "khrab"]),
    (-2.0, ["گندا", "گندی", "ganda", "gandi"]),
    (-3.0, ["نفرت", "nafrat"]),
    (-2.0, ["ناراض", "naraz", "naraaz", "naaraz"]),
    (-2.0, ["افسوس", "afsos", "afsoos"]),
    (-2.0, ["غصہ", "ghussa", "gussa", "ghusa"]),
    (-2.0, ["مایوس", "mayoos", "mayus", "maayoos"]),
    (-2.0, ["مایوسی", "mayoosi", "mayusi"]),
    (-2.0, ["ناکام", "nakam", "nakaam", "naakaam"]),
    (-2.0, ["فضول", "fazool", "fazul", "fuzool"]),
    (-2.0, ["بیکار", "bekar", "bekaar", "baikar"]),
    (-1.0, ["مشکل", "mushkil", "mushkel"]),
    (-2.0, ["دکھ", "dukh", "dukhi"]),
    (-3.0, ["ظلم", "zulm"]),
    (-2.0, ["جھوٹ", "jhoot", "jhot", "jhooth", "jhuth"]),
    (-2.0, ["جھوٹا", "jhoota", "jhota", "jhuta"]),
    (-3.0, ["بکواس", "bakwas", "bakwaas", "bkwas"]),
    (-1.0, ["مہنگا", "مہنگی", "mehnga", "mehngi", "mehenga", "mehangi"]),
    (-2.0, ["پریشان", "pareshan", "preshan", "pareshaan"]),
    (-2.0, ["پریشانی", "pareshani", "preshani"]),
    (-2.0, ["ہار"]),  # Roman "haar" left out: "har" also means "every"
    (-2.0, ["دھوکہ", "دھوکا", "dhoka", "dhokha", "dhoka"]),
    (-2.0, ["بدتمیز", "badtameez", "badtmeez", "badtamiz"]),
    (-2.0, ["تکلیف", "takleef", "taklif"]),
    (-2.0, ["کرپشن", "corruption", "karapshan"]),
    (-2.0, ["چور", "chor"]),
    (-1.0, ["سست", "sust"]),
    (-2.0, ["رونا", "rona"]),
    (-2.0, ["ڈر"]),
    # ---- English words common in Roman Urdu posts -----------------------
    (2.0, ["good", "nice", "great", "love", "best", "awesome", "amazing", "excellent", "happy", "thanks"]),
    (-2.0, ["bad", "worst", "hate", "poor", "terrible", "awful", "sad", "useless", "fake", "angry"]),
    # ---- emoji ----------------------------------------------------------
    (2.0, ["😊", "😀", "😃", "😁", "😍", "🥰", "❤", "👍", "👏", "🔥", "💯", "🎉", "🙏"]),
    (-2.0, ["😡", "😠", "🤬", "😢", "😭", "😞", "👎", "💔", "🤮", "😤"]),
]

# Negators flip the sentiment of a nearby word. In Urdu the negator usually
# comes AFTER the adjective ("acha nahi hai" = not good), so we look both
# ways. "na"/"نا" is also a question tag ("acha hai na?"), so it only
# negates when it comes BEFORE the word.
NEGATORS_BOTH_WAYS = {
    "نہیں", "nahi", "nahin", "nai", "nhi", "ni", "nahee",
    "not", "no", "never",
}
NEGATORS_BEFORE_ONLY = {"نہ", "مت", "na", "mat", "matt"}

# Intensifiers scale the next sentiment word.
INTENSIFIERS = {
    "بہت": 1.5, "انتہائی": 1.8, "بےحد": 1.8, "بیحد": 1.8, "زیادہ": 1.3, "کافی": 1.2,
    "bohat": 1.5, "bahut": 1.5, "bohot": 1.5, "boht": 1.5, "bht": 1.5, "bhot": 1.5,
    "buhat": 1.5, "intehai": 1.8, "behad": 1.8, "ziada": 1.3, "zyada": 1.3,
    "kaafi": 1.2, "kafi": 1.2, "very": 1.5, "so": 1.3, "too": 1.3, "really": 1.3,
}

_DOUBLE_RE = re.compile(r"(.)\1")

# Collapsed forms that are real, unrelated words ("good" -> "god").
_UNSAFE_COLLAPSED = {"god", "har", "dar", "bar", "mar", "to", "so"}


def _collapse(word: str) -> str:
    """Fold doubled letters so "accha", "achha" and "acha" meet."""
    return _DOUBLE_RE.sub(r"\1", word)


def _key(word: str) -> str:
    return normalize(word, strip_urls=False)


@dataclass
class Lexicon:
    """Word -> weight lookup that tolerates Roman Urdu spelling variants."""

    weights: dict[str, float] = field(default_factory=dict)
    negators_both: set[str] = field(default_factory=set)
    negators_before: set[str] = field(default_factory=set)
    intensifiers: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._index: dict[str, float] = {}
        for word, weight in self.weights.items():
            self._index_word(word, weight)
        self.negators_both = {_key(w) for w in self.negators_both}
        self.negators_before = {_key(w) for w in self.negators_before}
        self.intensifiers = {_key(w): v for w, v in self.intensifiers.items()}

    def _index_word(self, word: str, weight: float) -> None:
        key = _key(word)
        self._index[key] = weight
        collapsed = _collapse(key)
        if collapsed not in _UNSAFE_COLLAPSED:
            self._index.setdefault(collapsed, weight)

    @classmethod
    def default(cls) -> "Lexicon":
        weights = {w: weight for weight, words in _SENTIMENT for w in words}
        return cls(
            weights=weights,
            negators_both=set(NEGATORS_BOTH_WAYS),
            negators_before=set(NEGATORS_BEFORE_ONLY),
            intensifiers=dict(INTENSIFIERS),
        )

    def add(self, word: str, weight: float) -> None:
        """Add or override one word."""
        self.weights[word] = weight
        self._index_word(word, weight)

    def load_tsv(self, path: str | Path) -> None:
        """Merge a ``word<TAB>weight`` file into this lexicon."""
        with open(path, encoding="utf-8", newline="") as fh:
            for row in csv.reader(fh, delimiter="\t"):
                if not row or row[0].startswith("#"):
                    continue
                self.add(row[0], float(row[1]))

    def weight(self, token: str) -> float | None:
        if token in self._index:
            return self._index[token]
        collapsed = _collapse(token)
        if collapsed in _UNSAFE_COLLAPSED:
            return None
        return self._index.get(collapsed)

    def is_negator(self, token: str, *, before: bool) -> bool:
        if token in self.negators_both:
            return True
        return before and token in self.negators_before

    def intensity(self, token: str) -> float:
        return self.intensifiers.get(token, 1.0)

    def __len__(self) -> int:
        return len(self.weights)
