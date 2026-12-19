"""Add code-mixing statistics to the code-switched test set metadata.

Input: a CSV with at least `clip_id` and `transcript` columns
(see data/codeswitched/metadata_template.csv). Output: the same rows plus
n_tokens, n_english, english_ratio, cmi and mixed_tokens, and a short summary.

A "mixed token" is a single word that contains both Latin and Devanagari letters,
for example an English stem with a Nepali suffix (projectमा). The guidelines ask
transcribers to write these without a space, so they are counted separately.

Usage:
    python src/cs_metadata.py data/codeswitched/metadata.csv --out data/codeswitched/metadata_scored.csv
"""
import argparse
import json

import pandas as pd

from cmi import cmi, english_ratio
from metrics import token_lang
from text_norm import normalise


def is_mixed_token(token: str) -> bool:
    has_dev = any(0x0900 <= ord(ch) <= 0x097F for ch in token)
    has_lat = any(("a" <= ch <= "z") or ("A" <= ch <= "Z") for ch in token)
    return has_dev and has_lat


def clip_stats(transcript: str) -> dict:
    tokens = normalise(transcript).split()
    return {
        "n_tokens": len(tokens),
        "n_english": sum(token_lang(t) == "en" for t in tokens),
        "english_ratio": round(english_ratio(transcript), 4),
        "cmi": round(cmi(transcript), 2),
        "mixed_tokens": " ".join(t for t in tokens if is_mixed_token(t)),
    }


def summarise(df: pd.DataFrame) -> dict:
    return {
        "clips": int(len(df)),
        "tokens": int(df.n_tokens.sum()),
        "english_tokens": int(df.n_english.sum()),
        "english_token_share": round(df.n_english.sum() / max(1, df.n_tokens.sum()), 4),
        "clips_with_any_english": int((df.n_english > 0).sum()),
        "mean_cmi": round(float(df.cmi.mean()), 2) if len(df) else 0.0,
        "clips_with_mixed_tokens": int((df.mixed_tokens.str.len() > 0).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("metadata")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    df = pd.read_csv(args.metadata).fillna("")
    stats = pd.DataFrame([clip_stats(t) for t in df.transcript])
    df = pd.concat([df.drop(columns=[c for c in stats.columns if c in df.columns]), stats], axis=1)
    df.to_csv(args.out, index=False)
    print(json.dumps(summarise(df), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
