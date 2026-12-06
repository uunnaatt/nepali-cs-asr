"""Zero-shot baseline: base Whisper-small on SLR54 (no fine-tuning yet).

This is the "before" number that fine-tuning must beat.

Usage (Kaggle/Colab GPU):
    python src/baseline_whisper.py --manifest data/manifests/test.csv --n 500
"""
import argparse
import json
import time
from pathlib import Path

import librosa
import pandas as pd
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from metrics import score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifests/test.csv")
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--n", type=int, default=500, help="number of utterances (0 = all)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/baseline")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.manifest)
    if args.n and args.n < len(df):
        df = df.sample(n=args.n, random_state=args.seed).reset_index(drop=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    print(f"model={args.model} device={device} utterances={len(df)}")

    hyps, t0 = [], time.time()
    for i in range(0, len(df), args.batch):
        audio = [librosa.load(p, sr=16000)[0] for p in df.path[i:i + args.batch]]
        feats = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype)
        with torch.no_grad():
            ids = model.generate(feats, language="ne", task="transcribe", max_new_tokens=225)
        hyps.extend(processor.batch_decode(ids, skip_special_tokens=True))
        print(f"  {min(i + args.batch, len(df))}/{len(df)}", end="\r")
    elapsed = time.time() - t0

    df["hypothesis"] = hyps
    df[["utt_id", "text", "hypothesis"]].to_csv(out / "predictions.csv", index=False)

    s = score(df.text.tolist(), hyps)
    results = {"model": args.model, "manifest": args.manifest, "n": len(df),
               "wer": round(s.wer, 4), "cer": round(s.cer, 4),
               "per_lang_wer": {k: round(v, 4) for k, v in s.per_lang_wer.items()},
               "seconds": round(elapsed, 1),
               "top_substitutions": [[r, h, c] for (r, h), c in s.top_substitutions]}
    try:  # cross-check against jiwer on the same normalised text
        import jiwer
        from text_norm import normalise
        R, H = [normalise(t) for t in df.text], [normalise(t) for t in hyps]
        results["jiwer_wer"] = round(jiwer.wer(R, H), 4)
        results["jiwer_cer"] = round(jiwer.cer(R, H), 4)
    except ImportError:
        pass
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nWER={results['wer']:.2%}  CER={results['cer']:.2%}  ({elapsed:.0f}s)")
    print("saved", out / "results.json")


if __name__ == "__main__":
    main()
