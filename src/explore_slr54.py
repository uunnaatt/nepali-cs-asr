"""Data understanding for SLR54 (CRISP-DM phase 2).

Reads the manifests from prepare_slr54.py and saves summary numbers and plots
to results/data_understanding/ — these go straight into the log sheet and report.

Usage:
    python src/explore_slr54.py --manifests data/manifests
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from cmi import english_ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default="data/manifests")
    ap.add_argument("--out", default="results/data_understanding")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.concat([pd.read_csv(Path(args.manifests) / f"{s}.csv").assign(split=s)
                    for s in ("train", "val", "test")])
    df["n_words"] = df.text_norm.str.split().str.len()
    df["has_latin"] = df.text_norm.map(lambda t: english_ratio(t) > 0)

    chars = Counter("".join(df.text_norm))
    summary = {
        "utterances": len(df),
        "hours": round(df.duration.sum() / 3600, 2),
        "speakers": int(df.spk_id.nunique()),
        "duration_sec": df.duration.describe().round(2).to_dict(),
        "words_per_utt": df.n_words.describe().round(2).to_dict(),
        "vocabulary_size": int(len(set(" ".join(df.text_norm).split()))),
        "distinct_characters": len(chars),
        "utts_with_latin_script_pct": round(100 * df.has_latin.mean(), 2),
        "utts_per_speaker_median": float(df.groupby("spk_id").size().median()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    df.duration.plot.hist(bins=50, ax=ax[0])
    ax[0].set(title="Utterance duration", xlabel="seconds", ylabel="count")
    df.groupby("spk_id").size().plot.hist(bins=50, ax=ax[1])
    ax[1].set(title="Utterances per speaker", xlabel="utterances", ylabel="speakers")
    fig.tight_layout()
    fig.savefig(out / "distributions.png", dpi=150)

    # The point for the project: SLR54 is almost entirely monolingual Nepali,
    # which is why a separate code-switched test set is needed.
    print(f"\n{summary['utts_with_latin_script_pct']}% of SLR54 utterances contain any Latin-script word.")
    print("Most common characters:", "".join(c for c, _ in chars.most_common(60)))


if __name__ == "__main__":
    main()
