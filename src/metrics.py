"""WER, CER and per-language WER for Nepali-English ASR.

Self-contained (no jiwer needed) so the unit tests run anywhere.
The evaluation scripts cross-check corpus WER/CER against jiwer when it is installed.

Language of a token is decided by script, following the transcription guidelines:
Nepali words are written in Devanagari, English words in Latin script.
"""
from collections import Counter
from dataclasses import dataclass, field

from text_norm import normalise


def token_lang(token: str) -> str:
    """'ne' if the token contains Devanagari, 'en' if it contains Latin letters, else 'other'."""
    if any(0x0900 <= ord(ch) <= 0x097F for ch in token):
        return "ne"
    if any(("a" <= ch <= "z") or ("A" <= ch <= "Z") for ch in token):
        return "en"
    return "other"


def align(ref: list, hyp: list) -> list:
    """Levenshtein alignment. Returns ops as (op, ref_tok, hyp_tok); op in {'C','S','D','I'}."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(("C" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("I", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


@dataclass
class Scores:
    wer: float
    cer: float
    n_ref_words: int
    per_lang_wer: dict = field(default_factory=dict)
    per_lang_counts: dict = field(default_factory=dict)
    script_confusions: int = 0  # English ref word replaced by a Devanagari hyp word, or vice versa
    top_substitutions: list = field(default_factory=list)


def score(refs: list, hyps: list, top_k: int = 20) -> Scores:
    """Corpus-level scores over parallel lists of reference and hypothesis strings."""
    assert len(refs) == len(hyps), "refs and hyps must be the same length"
    w_err = w_n = c_err = c_n = 0
    lang_err, lang_n = Counter(), Counter()
    subs = Counter()
    confusions = 0
    for r, h in zip(refs, hyps):
        r, h = normalise(r), normalise(h)
        rw, hw = r.split(), h.split()
        ops = align(rw, hw)
        w_err += sum(op != "C" for op, _, _ in ops)
        w_n += len(rw)
        for tok in rw:
            lang_n[token_lang(tok)] += 1
        for op, rt, ht in ops:
            if op in ("S", "D"):
                lang_err[token_lang(rt)] += 1
            elif op == "I":
                lang_err[token_lang(ht)] += 1
            if op == "S":
                subs[(rt, ht)] += 1
                lr, lh = token_lang(rt), token_lang(ht)
                if {lr, lh} == {"ne", "en"}:
                    confusions += 1
        c_ops = align(list(r), list(h))
        c_err += sum(op != "C" for op, _, _ in c_ops)
        c_n += len(r)
    per_lang = {k: (lang_err[k] / lang_n[k]) for k in lang_n if lang_n[k] > 0}
    return Scores(
        wer=w_err / w_n if w_n else 0.0,
        cer=c_err / c_n if c_n else 0.0,
        n_ref_words=w_n,
        per_lang_wer=per_lang,
        per_lang_counts=dict(lang_n),
        script_confusions=confusions,
        top_substitutions=subs.most_common(top_k),
    )
