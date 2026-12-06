import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from cmi import cmi, english_ratio
from metrics import align, score, token_lang
from text_norm import normalise


# ---------- text normalisation ----------
def test_removes_danda_and_punctuation():
    assert normalise("म घर जान्छु।") == "म घर जान्छु"
    assert normalise("Hello, World!") == "hello world"


def test_collapses_whitespace_and_zero_width():
    assert normalise("  म‍   project   गर्दैछु ") == "म project गर्दैछु"


def test_none_and_empty():
    assert normalise(None) == ""
    assert normalise("   ") == ""


# ---------- language tagging ----------
@pytest.mark.parametrize("tok,lang", [("घर", "ne"), ("project", "en"), ("2026", "other"), ("१२", "ne")])
def test_token_lang(tok, lang):
    assert token_lang(tok) == lang


# ---------- alignment / WER / CER ----------
def test_perfect_match():
    s = score(["म आज class जान्छु"], ["म आज class जान्छु"])
    assert s.wer == 0 and s.cer == 0


def test_one_substitution_wer():
    s = score(["a b c d"], ["a b x d"])
    assert s.wer == pytest.approx(0.25)


def test_insertion_and_deletion():
    ops = [op for op, _, _ in align("a b c".split(), "a b".split())]
    assert ops == ["C", "C", "D"]
    ops = [op for op, _, _ in align("a b".split(), "a x b".split())]
    assert ops == ["C", "I", "C"]
    # minimum edit distance is 2 either way
    ops = [op for op, _, _ in align("a b c".split(), "a c d".split())]
    assert len([o for o in ops if o != "C"]) == 2


def test_corpus_wer_is_weighted_by_words():
    # 1 error in 4 words + 0 errors in 1 word = 1/5, not the mean of 0.25 and 0
    s = score(["a b c d", "e"], ["a b x d", "e"])
    assert s.wer == pytest.approx(0.2)


def test_punctuation_does_not_count_as_error():
    s = score(["म घर जान्छु।"], ["म घर जान्छु"])
    assert s.wer == 0


def test_per_language_wer_and_script_confusion():
    # English word 'meeting' transcribed as Devanagari 'मिटिङ' -> English error + script confusion
    s = score(["आज meeting छ"], ["आज मिटिङ छ"])
    assert s.per_lang_wer["en"] == pytest.approx(1.0)
    assert s.per_lang_wer["ne"] == pytest.approx(0.0)
    assert s.script_confusions == 1


# ---------- code-mixing index ----------
def test_cmi_monolingual_is_zero():
    assert cmi("म घर जान्छु") == 0


def test_cmi_mixed():
    # 3 Nepali + 1 English -> 100 * (1 - 3/4) = 25
    assert cmi("म आज office जान्छु") == pytest.approx(25.0)


def test_cmi_ignores_numbers():
    assert cmi("2026 मा project") == pytest.approx(50.0)


def test_english_ratio():
    assert english_ratio("म आज office जान्छु") == pytest.approx(0.25)
