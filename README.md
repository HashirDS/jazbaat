<div align="center">

# Jazbaat · جذبات

**Sentiment analysis for Urdu and Roman Urdu.**
Works out of the box with no downloads, understands Urdu word order for negation, and can be trained on your own data.

[![CI](https://github.com/HashirDS/jazbaat/actions/workflows/ci.yml/badge.svg)](https://github.com/HashirDS/jazbaat/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

```python
>>> from jazbaat import analyze
>>> analyze("yeh phone bohat acha hai").label
'positive'
>>> analyze("khana acha nahi tha").label        # negation after the word
'negative'
>>> analyze("یہ فلم بکواس تھی").label
'negative'
>>> analyze("acha hai na?").label               # "na" as a question tag, not "not"
'positive'
```

## Why this exists

More than 230 million people speak Urdu, and most of what they post online is in **Roman Urdu**: Urdu typed in Latin letters with no fixed spelling (`acha`, `achha`, `accha`, `achaaa`). Most sentiment tools either don't support Urdu or only handle the Urdu script. Jazbaat handles both, plus code-switched posts with English mixed in.

## Features

- **Both scripts:** Urdu (`اچھا`), Roman Urdu (`acha`), English and mixed text, with automatic script detection.
- **Normalization that matters for Urdu:** unifies Arabic and Urdu code points (`ي→ی`, `ك→ک`, `ه→ہ`), strips diacritics and tatweel, converts Urdu digits, squashes elongation (`zabardaaaast`).
- **Urdu-aware negation:** Urdu puts the negator *after* the adjective (`acha nahi`), so Jazbaat looks both ways. The question tag `na` (`acha hai na?`) is not treated as negation.
- **Intensifiers:** `bohat`, `bahut`, `bht`, `انتہائی`, `very`...
- **Explainable:** every result lists the words that drove the score.
- **Trainable:** a character n-gram TF-IDF + logistic regression model, which copes well with Roman Urdu spelling variety. Train it on your own CSV with one command.
- **Zero dependencies** for the lexicon scorer. scikit-learn is only needed for training.
- **CLI and Gradio demo** included.

## Install

```bash
pip install git+https://github.com/HashirDS/jazbaat.git          # lexicon only
pip install "jazbaat[ml] @ git+https://github.com/HashirDS/jazbaat.git"   # + trainable model
```

## Usage

### Python

```python
from jazbaat import analyze

r = analyze("service bohat kharab thi 😡")
r.label    # 'negative'
r.score    # -0.79   (-1 .. +1)
r.script   # 'roman'
r.to_dict()["hits"]
# [{'token': 'kharab', 'value': -3.0, 'negated': False},
#  {'token': '😡',     'value': -2.0, 'negated': False}]
```

Add your own words:

```python
from jazbaat import Lexicon, LexiconScorer

lex = Lexicon.default()
lex.add("jhakkas", 2.0)
lex.load_tsv("my_words.tsv")      # word<TAB>weight per line
scorer = LexiconScorer(lex)
```

### Command line

```bash
jazbaat "yeh drama bohat pasand aya"
# positive  +0.613  [roman]  yeh drama bohat pasand aya

cat comments.txt | jazbaat --json > scored.jsonl
```

### Train on your own data

Any CSV with `text` and `label` columns works (labels: `positive` / `negative` / `neutral`, or `pos/neg/neu`, or `1/0/-1`).

```bash
jazbaat train my_data.csv -o model.joblib          # holds out 20% and prints a report
jazbaat analyze --model model.joblib "kya baat hai"
jazbaat eval test.csv --model model.joblib
```

```python
from jazbaat import SentimentModel
from jazbaat.model import load_csv

texts, labels = load_csv("my_data.csv")
model = SentimentModel().fit(texts, labels)
model.predict(["zabardast kaam kiya"])[0].label
```

### Demo

```bash
pip install -e ".[demo]"
python app.py
```

`app.py` plus `requirements.txt` also deploy as-is to a Hugging Face Space.

## How it works

```
text ─► normalize ─► tokenize ─► lexicon lookup ─► negation window ─► intensifiers ─► score
         │                         │
         │                         └─ spelling-variant fallback (accha → acha)
         └─ Urdu code points, diacritics, digits, elongation, URLs
```

The score is the sum of word weights squashed into (-1, 1). Anything within ±0.05 is neutral.

## Results

`data/sample.csv` is a small hand-written set (59 sentences, both scripts) used for tests. It shows that the pipeline works; it is **not** a benchmark.

| Method | Data | Accuracy |
|---|---|---|
| Lexicon (no training) | `data/sample.csv` | 59 / 59 (100%) |

For real numbers, train and evaluate on a public dataset such as the *Roman Urdu Data Set* in the UCI Machine Learning Repository, or an Urdu-script tweet corpus. Check each dataset's license before you redistribute it.

The 100% above is expected: the lexicon and the sample were written together, so treat it as a regression test, not a measure of accuracy.

## Limitations

- The lexicon is small (about 60 concepts, 260+ spellings) and hand-checked. It misses sarcasm, domain slang and sentiment that depends on context.
- Negation is a fixed two-token window. Long or nested sentences can fool it.
- The trained model is only as good as its data. The sample set is far too small for production.

## Roadmap

- [ ] Benchmark on public Roman Urdu and Urdu datasets
- [ ] Fine-tuned transformer model on the Hugging Face Hub
- [ ] Larger community lexicon (contributions welcome)
- [ ] Emotion labels (joy, anger, sadness...) beyond positive/negative
- [ ] Publish to PyPI

## Contributing

Lexicon additions are the easiest way to help. Add words to `src/jazbaat/lexicon.py` with a test that shows them working, and open a PR.

```bash
git clone https://github.com/HashirDS/jazbaat && cd jazbaat
pip install -e ".[dev]"
pytest
```

## License

MIT © Asher Mehfooz
