"""Cut long recordings (podcast episodes) into 2-30 second clips at pauses.

For every input file: load as 16 kHz mono, find speech regions with an energy-based
detector (librosa.effects.split), merge regions separated by short pauses, split any
region longer than the maximum into equal parts, drop clips shorter than the
minimum, and write cs_<speaker>_<nnnn>.wav plus a transcription sheet with one row
per clip (the transcript column is left empty for a human to fill in).

Usage:
    python src/segment_audio.py data/codeswitched/raw/*.wav \
        --out data/codeswitched/audio --sheet data/codeswitched/metadata.csv \
        --source podcast --speaker-prefix P
"""
import argparse
import csv
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SR = 16000


def plan_segments(intervals, min_sec=2.0, max_sec=30.0, merge_gap=0.6, sr=SR):
    """Turn raw non-silent intervals (sample indices) into clip boundaries.

    Pure function so it can be unit-tested without audio:
    1. merge intervals whose gap is shorter than merge_gap seconds,
    2. split merged regions longer than max_sec into near-equal parts,
    3. drop regions shorter than min_sec.
    """
    merged = []
    for s, e in intervals:
        if merged and (s - merged[-1][1]) / sr < merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    out = []
    for s, e in merged:
        dur = (e - s) / sr
        if dur > max_sec:
            n = int(np.ceil(dur / max_sec))
            step = (e - s) // n
            out.extend((s + i * step, s + (i + 1) * step if i < n - 1 else e) for i in range(n))
        else:
            out.append((s, e))
    return [(s, e) for s, e in out if (e - s) / sr >= min_sec]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="data/codeswitched/audio")
    ap.add_argument("--sheet", default="data/codeswitched/metadata.csv")
    ap.add_argument("--source", default="podcast")
    ap.add_argument("--speaker-prefix", default="P", help="one code per input file: P01, P02, ...")
    ap.add_argument("--top_db", type=float, default=35.0, help="silence threshold below peak")
    ap.add_argument("--min_sec", type=float, default=2.0)
    ap.add_argument("--max_sec", type=float, default=30.0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, path in enumerate(sorted(args.inputs), start=1):
        spk = f"{args.speaker_prefix}{k:02d}"
        y, _ = librosa.load(path, sr=SR, mono=True)
        segs = plan_segments(librosa.effects.split(y, top_db=args.top_db), args.min_sec, args.max_sec)
        for i, (s, e) in enumerate(segs, start=1):
            clip_id = f"cs_{spk}_{i:04d}"
            sf.write(out / f"{clip_id}.wav", y[s:e], SR, subtype="PCM_16")
            rows.append({"clip_id": clip_id, "speaker_id": spk, "gender": "", "age_band": "",
                         "source": args.source, "licence": "", "duration_sec": round((e - s) / SR, 2),
                         "domain": "", "noise": "", "transcript": "", "transcriber": "",
                         "reviewed_by": "", "original_file": Path(path).name,
                         "start_sec": round(s / SR, 2)})
        print(f"{Path(path).name}: {len(y) / SR / 60:.1f} min -> {len(segs)} clips ({spk})")

    Path(args.sheet).parent.mkdir(parents=True, exist_ok=True)
    with open(args.sheet, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["clip_id"])
        w.writeheader()
        w.writerows(rows)
    total = sum(r["duration_sec"] for r in rows) / 3600
    print(f"total: {len(rows)} clips, {total:.2f} h -> {args.sheet}")


if __name__ == "__main__":
    main()
