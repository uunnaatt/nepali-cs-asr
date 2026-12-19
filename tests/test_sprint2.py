import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import pytest

from bootstrap import bootstrap_ci, paired_bootstrap_diff, utterance_counts
from cs_metadata import clip_stats, is_mixed_token, summarise


# ---------- per-utterance counts ----------
def test_utterance_counts_words_and_chars():
    assert utterance_counts(["a b c"], ["a x c"]) == [(1, 3)]
    assert utterance_counts(["ab"], ["ab"], unit="char") == [(0, 2)]


def test_counts_sum_to_corpus_wer():
    refs, hyps = ["a b c d", "e"], ["a b x d", "e"]
    c = utterance_counts(refs, hyps)
    assert sum(e for e, _ in c) / sum(n for _, n in c) == pytest.approx(0.2)


# ---------- bootstrap ----------
def test_bootstrap_perfect_system_has_zero_interval():
    counts = [(0, 3)] * 50
    est, lo, hi = bootstrap_ci(counts, n_boot=200)
    assert est == lo == hi == 0.0


def test_bootstrap_interval_contains_estimate():
    counts = [(i % 3, 4) for i in range(100)]
    est, lo, hi = bootstrap_ci(counts, n_boot=300)
    assert lo <= est <= hi


def test_bootstrap_is_reproducible_with_seed():
    counts = [(i % 4, 5) for i in range(60)]
    assert bootstrap_ci(counts, n_boot=200, seed=7) == bootstrap_ci(counts, n_boot=200, seed=7)


def test_paired_diff_clear_improvement():
    worse = [(3, 4)] * 40
    better = [(1, 4)] * 40
    diff, lo, hi, p = paired_bootstrap_diff(worse, better, n_boot=200)
    assert diff == pytest.approx(0.5)
    assert lo > 0 and p == 0.0


def test_paired_diff_identical_systems():
    counts = [(i % 2, 3) for i in range(40)]
    diff, lo, hi, p = paired_bootstrap_diff(counts, counts, n_boot=200)
    assert diff == lo == hi == 0.0 and p == 1.0


def test_paired_diff_needs_same_length():
    with pytest.raises(AssertionError):
        paired_bootstrap_diff([(1, 2)], [(1, 2), (0, 2)])


# ---------- code-switched metadata ----------
def test_mixed_token_detection():
    assert is_mixed_token("projectमा")
    assert not is_mixed_token("project")
    assert not is_mixed_token("घर")


def test_clip_stats_counts_english_and_mixed():
    s = clip_stats("आज मेरो projectमा meeting छ।")
    assert s["n_tokens"] == 5
    assert s["n_english"] == 1
    assert s["mixed_tokens"] == "projectमा"
    assert s["english_ratio"] == pytest.approx(0.2)


def test_summary_totals():
    df = pd.DataFrame([clip_stats("आज meeting छ"), clip_stats("म घर जान्छु")])
    s = summarise(df)
    assert s["clips"] == 2 and s["tokens"] == 6 and s["english_tokens"] == 1
    assert s["clips_with_any_english"] == 1


# ---------- podcast segmentation (pure planning step, no audio needed) ----------
def _plan(intervals_sec, **kw):
    import importlib, types
    sys.modules.setdefault("librosa", types.ModuleType("librosa"))
    sys.modules.setdefault("soundfile", types.ModuleType("soundfile"))
    plan_segments = importlib.import_module("segment_audio").plan_segments
    sr = 16000
    segs = plan_segments([(int(s * sr), int(e * sr)) for s, e in intervals_sec], sr=sr, **kw)
    return [(round(s / sr, 2), round(e / sr, 2)) for s, e in segs]


def test_segments_merge_short_pauses():
    assert _plan([(0, 3), (3.3, 6)]) == [(0.0, 6.0)]


def test_segments_keep_long_pauses_and_drop_short_clips():
    assert _plan([(0, 3), (5, 6)]) == [(0.0, 3.0)]


def test_segments_split_long_regions_under_max():
    segs = _plan([(0, 70)])
    assert len(segs) == 3 and all(e - s <= 30 for s, e in segs)
    assert segs[0][0] == 0.0 and segs[-1][1] == 70.0
