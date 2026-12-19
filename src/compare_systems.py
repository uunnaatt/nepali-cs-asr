"""Compare two systems' predictions on the same utterances with paired bootstrap CIs.

Each predictions CSV needs columns: utt_id, text, hypothesis
(the format written by baseline_whisper.py).

Usage:
    python src/compare_systems.py results/baseline/predictions.csv results/finetuned/predictions.csv \
        --names zero-shot fine-tuned --out results/comparison.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from bootstrap import bootstrap_ci, paired_bootstrap_diff, utterance_counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_a")
    ap.add_argument("pred_b")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out", default="results/comparison.json")
    args = ap.parse_args()

    a = pd.read_csv(args.pred_a).fillna("")
    b = pd.read_csv(args.pred_b).fillna("")
    m = a.merge(b, on="utt_id", suffixes=("_a", "_b"))
    if len(m) < max(len(a), len(b)):
        print(f"note: comparing the {len(m)} utterances present in both files")

    result = {"n_utterances": len(m), "n_boot": args.n_boot}
    for unit in ("word", "char"):
        ca = utterance_counts(m.text_a.tolist(), m.hypothesis_a.tolist(), unit)
        cb = utterance_counts(m.text_a.tolist(), m.hypothesis_b.tolist(), unit)
        key = "wer" if unit == "word" else "cer"
        for name, counts in zip(args.names, (ca, cb)):
            est, lo, hi = bootstrap_ci(counts, args.n_boot)
            result[f"{key}_{name}"] = {"value": round(est, 4), "ci95": [round(lo, 4), round(hi, 4)]}
        diff, lo, hi, p = paired_bootstrap_diff(ca, cb, args.n_boot)
        result[f"{key}_diff_{args.names[0]}_minus_{args.names[1]}"] = {
            "value": round(diff, 4), "ci95": [round(lo, 4), round(hi, 4)], "p_one_sided": round(p, 4)}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
