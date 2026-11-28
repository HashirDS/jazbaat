from pathlib import Path

import pytest

from jazbaat.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample.csv"

sklearn = pytest.importorskip("sklearn")


def test_lexicon_baseline_on_sample(capsys):
    assert main(["eval", str(SAMPLE)]) == 0
    out = capsys.readouterr().out
    acc = float(out.split("accuracy=")[1])
    assert acc >= 0.85  # the lexicon should handle the hand-written sample


def test_train_save_load_predict(tmp_path, capsys):
    from jazbaat import SentimentModel
    from jazbaat.model import load_csv

    out = tmp_path / "m.joblib"
    assert main(["train", str(SAMPLE), "-o", str(out), "--test-size", "0"]) == 0
    model = SentimentModel.load(out)

    texts, labels = load_csv(SAMPLE)
    report = model.evaluate(texts, labels)
    assert report.accuracy > 0.9  # training-set fit; real eval needs real data

    [res] = model.predict(["bohat zabardast"])
    assert res.method == "model"
    assert -1 <= res.score <= 1



def test_bad_label_rejected(tmp_path):
    from jazbaat.model import load_csv

    p = tmp_path / "bad.csv"
    p.write_text("text,label\nacha,great\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_csv(p)
