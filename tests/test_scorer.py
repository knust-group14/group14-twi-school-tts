import pytest

from scorer import cer, edit_distance, norm_for_cer, rtf, words_per_minute


def test_edit_distance_textbook():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("same", "same") == 0


def test_cer_rules():
    assert cer("Yɛ kɔ!", "yɛ kɔ") == 0.0                      # case and punctuation ignored
    assert cer("yɛ kɔ", "ye ko") == pytest.approx(200 / 5)    # two wrong characters of five
    assert cer("yɛ kɔ", "ye ko", merge_special=True) == 0.0   # supporting score merges ɛ->e, ɔ->o


def test_norm_keeps_twi_letters():
    assert norm_for_cer("Ɔdɔ, ɛ!") == "ɔdɔ ɛ"


def test_rtf_and_wpm():
    assert rtf(2.0, 4.0) == 0.5
    with pytest.raises(ValueError):
        rtf(1.0, 0.0)
    assert words_per_minute("a b c", 3.0) == 60.0


def test_empty_reference_rejected():
    with pytest.raises(ValueError):
        cer("", "x")
