import pytest

from jazbaat import Lexicon, LexiconScorer, analyze


@pytest.mark.parametrize(
    "text,label",
    [
        ("یہ فون بہت اچھا ہے", "positive"),
        ("yeh phone bohat acha hai", "positive"),
        ("YEH PHONE BOHAT ACHAAAA HAI", "positive"),
        ("accha laga", "positive"),
        ("کھانا بدترین تھا", "negative"),
        ("khana badtareen tha", "negative"),
        ("kya bakwas movie thi 😡", "negative"),
        ("main kal lahore ja raha hun", "neutral"),
        ("میٹنگ تین بجے ہے", "neutral"),
    ],
)
def test_basic_labels(text, label):
    assert analyze(text).label == label


def test_negation_after_word_urdu_order():
    # Urdu puts the negator after the adjective
    assert analyze("khana acha nahi tha").label == "negative"
    assert analyze("یہ اچھا نہیں ہے").label == "negative"


def test_negation_before_word():
    assert analyze("nahi acha").label == "negative"
    assert analyze("na pasand").label == "negative"


def test_question_tag_na_does_not_negate():
    # "acha hai na?" = "it's good, isn't it?"
    assert analyze("acha hai na").label == "positive"


def test_negated_negative_becomes_positive():
    assert analyze("bura nahi tha").label == "positive"


def test_intensifier_increases_score():
    assert analyze("bohat acha").score > analyze("acha").score


def test_spelling_variants_share_weight():
    s = LexiconScorer()
    assert s.score("acha").score == s.score("achha").score == s.score("accha").score


def test_collapse_does_not_create_false_hits():
    # "har" (every) must not match "haar" (defeat); "god" must not match "good"
    assert analyze("har din").label == "neutral"
    assert analyze("god").label == "neutral"


def test_custom_lexicon_word():
    lex = Lexicon.default()
    lex.add("jhakkas", 2.0)
    assert LexiconScorer(lex).score("jhakkas hai").label == "positive"


def test_load_tsv(tmp_path):
    path = tmp_path / "extra.tsv"
    path.write_text("# comment\nphaddu\t-2\n", encoding="utf-8")
    lex = Lexicon.default()
    lex.load_tsv(path)
    assert LexiconScorer(lex).score("phaddu").label == "negative"


def test_result_to_dict():
    d = analyze("bohat acha").to_dict()
    assert d["label"] == "positive"
    assert d["hits"][0]["token"] == "acha"
    assert -1 <= d["score"] <= 1
