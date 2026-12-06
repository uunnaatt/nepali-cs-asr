"""Code-Mixing Index (Gambäck & Das, 2014), utterance level.

CMI = 100 * (1 - max_lang_tokens / (n - u))   if n > u, else 0
  n = total tokens, u = language-independent tokens (numbers, symbols).
0 = monolingual; higher = more mixed (max 50 for two languages).
Used to describe how much English each code-switched clip contains.
"""
from collections import Counter

from metrics import token_lang
from text_norm import normalise


def cmi(text: str) -> float:
    tokens = normalise(text).split()
    langs = Counter(token_lang(t) for t in tokens)
    n = len(tokens)
    u = langs.pop("other", 0)
    if n - u <= 0:
        return 0.0
    return 100.0 * (1 - max(langs.values()) / (n - u))


def english_ratio(text: str) -> float:
    """Share of language-tagged tokens that are English (Latin script)."""
    tokens = [token_lang(t) for t in normalise(text).split()]
    tagged = [t for t in tokens if t != "other"]
    return tagged.count("en") / len(tagged) if tagged else 0.0
