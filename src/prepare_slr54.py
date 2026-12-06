"""Build train/val/test manifests for OpenSLR SLR54 (Nepali).

Expected layout after unzipping one or more asr_nepali_*.zip files:
    <root>/utt_spk_text.tsv          (utt_id \t speaker_id \t transcript)
    <root>/data/<xx>/<utt_id>.flac   (.wav also accepted; any sub-folder works)

Only utterances whose audio is present are used, so this works on a partial
download (e.g. 1-2 zips while exploring) as well as the full corpus.

Splits are speaker-disjoint: no speaker appears in more than one split, so the
test score is not inflated by voices the model has already heard.

Usage:
    python src/prepare_slr54.py --root /kaggle/input/slr54/asr_nepali --out data/manifests
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd
import soundfile as sf

from text_norm import normalise

MIN_SEC, MAX_SEC = 0.5, 30.0  # Whisper takes at most 30 s of audio per input


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder containing utt_spk_text.tsv and data/")
    ap.add_argument("--out", default="data/manifests")
    ap.add_argument("--val", type=float, default=0.05, help="share of speakers for validation")
    ap.add_argument("--test", type=float, default=0.05, help="share of speakers for test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_utts", type=int, default=0, help="cap for quick experiments (0 = all)")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tsv = pd.read_csv(root / "utt_spk_text.tsv", sep="\t", header=None,
                      names=["utt_id", "spk_id", "text"], dtype=str, quoting=3)
    audio = {p.stem: p for p in root.rglob("*") if p.suffix.lower() in (".flac", ".wav")}
    print(f"transcripts: {len(tsv):,}  audio files found: {len(audio):,}")

    df = tsv[tsv.utt_id.isin(audio)].copy()
    df["path"] = df.utt_id.map(lambda u: str(audio[u]))
    if args.max_utts:
        df = df.sample(n=min(args.max_utts, len(df)), random_state=args.seed)

    durations, rates = [], []
    for p in df.path:
        info = sf.info(p)
        durations.append(info.frames / info.samplerate)
        rates.append(info.samplerate)
    df["duration"], df["sample_rate"] = durations, rates
    df["text_norm"] = df.text.map(normalise)

    before = len(df)
    df = df[(df.duration >= MIN_SEC) & (df.duration <= MAX_SEC) & (df.text_norm.str.len() > 0)]
    print(f"kept {len(df):,} / {before:,} after duration and empty-text filters")

    speakers = sorted(df.spk_id.unique())
    random.Random(args.seed).shuffle(speakers)
    n_val = max(1, int(len(speakers) * args.val))
    n_test = max(1, int(len(speakers) * args.test))
    split_of = {s: "test" for s in speakers[:n_test]}
    split_of.update({s: "val" for s in speakers[n_test:n_test + n_val]})
    df["split"] = df.spk_id.map(lambda s: split_of.get(s, "train"))

    stats = {"total_utts": len(df), "total_hours": round(df.duration.sum() / 3600, 2),
             "speakers": len(speakers), "sample_rates": sorted(set(df.sample_rate))}
    for name in ("train", "val", "test"):
        part = df[df.split == name]
        part[["path", "utt_id", "spk_id", "text", "text_norm", "duration"]].to_csv(
            out / f"{name}.csv", index=False)
        stats[name] = {"utts": len(part), "hours": round(part.duration.sum() / 3600, 2),
                       "speakers": part.spk_id.nunique()}
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if any(r != 16000 for r in stats["sample_rates"]):
        print("note: some audio is not 16 kHz; loaders resample with librosa (sr=16000).")


if __name__ == "__main__":
    main()
