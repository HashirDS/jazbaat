from jazbaat import detect_script, normalize, tokenize


def test_arabic_codepoints_become_urdu():
    # Arabic yeh/kaf/heh typed instead of the Urdu letters
    assert normalize("كيا") == normalize("کیا")
    assert "ه" not in normalize("الله")


def test_diacritics_removed():
    assert normalize("مُحَبَّت") == normalize("محبت")


def test_urdu_digits_and_tatweel():
    assert normalize("۱۲۳") == "123"
    assert normalize("بـــہت") == normalize("بہت")


def test_roman_lowercase_and_elongation():
    assert normalize("ACHAAAAA") == "achaa"
    assert normalize("bohaaaat") == "bohaat"


def test_urls_and_mentions():
    assert normalize("dekho https://x.com/a @ali #Pakistan") == "dekho ali pakistan"


def test_tokenize_splits_urdu_punctuation():
    assert tokenize("اچھا، بہت اچھا۔") == ["اچھا", "،", "بہت", "اچھا", "۔"]


def test_detect_script():
    assert detect_script("یہ اچھا ہے") == "urdu"
    assert detect_script("yeh acha hai") == "roman"
    assert detect_script("یہ phone اچھا hai") == "mixed"
    assert detect_script("123 !!") == "unknown"
