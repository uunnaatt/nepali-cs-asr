#!/usr/bin/env bash
# Sprint 2 pipeline: more SLR54 data -> speaker-disjoint split -> zero-shot baseline
# -> fine-tune Whisper-small -> evaluate on the same test set -> paired bootstrap comparison.
#
# Usage from the repo root (Kaggle GPU):
#   bash scripts/run_sprint2.sh             # full run (about 2-3 hours on one T4)
#   SMOKE=1 bash scripts/run_sprint2.sh     # quick check that every step runs (a few minutes)
set -euo pipefail

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}   # one GPU keeps generation during eval simple
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = "1" ]; then
  PARTS=${PARTS:-"0"}; MAX_STEPS=20; EVAL_STEPS=10; EVAL_MAX=16; TEST_N=20; OUT=results/smoke
else
  PARTS=${PARTS:-"0 1 2 3"}; MAX_STEPS=${MAX_STEPS:-3000}; EVAL_STEPS=500; EVAL_MAX=400; TEST_N=0; OUT=results/sprint2
fi
CKPT=checkpoints/whisper-small-ne
[ "$SMOKE" = "1" ] && CKPT=checkpoints/smoke
mkdir -p "$OUT"

echo "== 1. download SLR54 parts: $PARTS"
mkdir -p data/raw
( cd data/raw
  [ -f utt_spk_text.tsv ] || wget -q https://www.openslr.org/resources/54/utt_spk_text.tsv
  for p in $PARTS; do
    if [ ! -f ".part_$p" ]; then
      wget -q "https://www.openslr.org/resources/54/asr_nepali_$p.zip"
      unzip -q -n "asr_nepali_$p.zip" && rm "asr_nepali_$p.zip" && touch ".part_$p"
    fi
  done
  du -sh . )

echo "== 2. speaker-disjoint split + data understanding"
python src/prepare_slr54.py --root data/raw --out data/manifests
python src/explore_slr54.py --manifests data/manifests --out "$OUT/data_understanding"
cp data/manifests/stats.json "$OUT/split_stats.json"

echo "== 3. zero-shot Whisper-small on the test set"
python src/baseline_whisper.py --manifest data/manifests/test.csv --n "$TEST_N" --out "$OUT/zero_shot"

echo "== 4. fine-tune Whisper-small ($MAX_STEPS steps)"
python src/finetune_whisper.py --manifests data/manifests --out "$CKPT" \
  --max_steps "$MAX_STEPS" --eval_steps "$EVAL_STEPS" --eval_max "$EVAL_MAX"
cp "$CKPT/log_history.json" "$CKPT/run_config.json" "$OUT/"

echo "== 5. fine-tuned model on the same test set"
python src/baseline_whisper.py --model "$CKPT/final" --manifest data/manifests/test.csv --n "$TEST_N" --out "$OUT/finetuned"

echo "== 6. paired bootstrap comparison"
python src/compare_systems.py "$OUT/zero_shot/predictions.csv" "$OUT/finetuned/predictions.csv" \
  --names zero_shot finetuned --out "$OUT/comparison.json"

echo "== done: results in $OUT"
