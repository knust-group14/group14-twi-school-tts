import pytest

from normalise import apply, count_special, stripped


def test_stripped_mirrors_split_script():
    assert stripped("Onyankopɔn yɛ kɛse") == "onyankop n y k se"


def test_full_keeps_twi_letters():
    assert apply("Ɔdɔ  YƐ", "full") == "ɔdɔ yɛ"


def test_respelled_whole_words_only():
    lex = {"computer": "kɔmputa"}
    assert apply("Computer ho asɛm", "respelled", lex) == "kɔmputa ho asɛm"
    assert apply("computers", "respelled", lex) == "computers"


def test_unknown_variant():
    with pytest.raises(ValueError):
        apply("x", "other")


def test_t1_counts():
    c = count_special("yɛ kɔ 12 tc1")
    assert c["eps_open_o"] == 2 and c["digits"] == 3 and c["verse_tags"] == 1
