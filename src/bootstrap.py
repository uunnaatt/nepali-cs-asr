"""Paired bootstrap confidence intervals for WER/CER and for differences between systems.

Corpus WER = total word errors / total reference words, so resampling is done over
utterances and the ratio is recomputed for every resample (not the mean of
per-utterance WERs). Pairing means both systems are scored on the same resampled
utterances, which is what makes the difference interval meaningful.
"""
import random

from metrics import align
from text_norm import normalise


def utterance_counts(refs: list, hyps: list, unit: str = "word") -> list:
    """Per-utterance (errors, reference_length) pairs, after normalisation."""
    out = []
    for r, h in zip(refs, hyps):
        r, h = normalise(r), normalise(h)
        rt, ht = (r.split(), h.split()) if unit == "word" else (list(r), list(h))
        errors = sum(op != "C" for op, _, _ in align(rt, ht))
        out.append((errors, len(rt)))
    return out


def _rate(counts, idx) -> float:
    e = sum(counts[i][0] for i in idx)
    n = sum(counts[i][1] for i in idx)
    return e / n if n else 0.0


def bootstrap_ci(counts: list, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42):
    """Point estimate and (1 - alpha) percentile interval for one system's error rate."""
    rng = random.Random(seed)
    n = len(counts)
    full = _rate(counts, range(n))
    stats = sorted(_rate(counts, [rng.randrange(n) for _ in range(n)]) for _ in range(n_boot))
    lo = stats[int((alpha / 2) * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return full, lo, hi


def paired_bootstrap_diff(counts_a: list, counts_b: list, n_boot: int = 1000,
                          alpha: float = 0.05, seed: int = 42):
    """Difference (A - B) in error rate with a paired percentile interval.

    Returns (diff, lo, hi, p_b_not_better): the last value is the share of resamples
    where B is not better than A, a simple one-sided bootstrap p-value.
    """
    assert len(counts_a) == len(counts_b), "systems must be scored on the same utterances"
    rng = random.Random(seed)
    n = len(counts_a)
    diff = _rate(counts_a, range(n)) - _rate(counts_b, range(n))
    stats = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        stats.append(_rate(counts_a, idx) - _rate(counts_b, idx))
    stats.sort()
    lo = stats[int((alpha / 2) * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    p = sum(s <= 0 for s in stats) / n_boot
    return diff, lo, hi, p
