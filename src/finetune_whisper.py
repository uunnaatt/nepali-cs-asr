"""Fine-tune Whisper on SLR54 Nepali (sprint 2).

Reads the manifests written by prepare_slr54.py, fine-tunes all model weights with
Seq2SeqTrainer, evaluates WER/CER on a fixed validation subset during training,
keeps the best checkpoint by validation WER, and saves the final model + processor
so baseline_whisper.py can evaluate it with exactly the same decoding settings.

Usage (Kaggle, one GPU):
    python src/finetune_whisper.py --manifests data/manifests --out checkpoints/whisper-small-ne \
        --max_steps 3000

Quick check that everything runs (a few minutes):
    python src/finetune_whisper.py --manifests data/manifests --out checkpoints/smoke \
        --max_steps 20 --eval_steps 10 --eval_max 16
"""
import argparse
import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          WhisperForConditionalGeneration, WhisperProcessor)

from metrics import score


class ManifestDataset(torch.utils.data.Dataset):
    """One item per utterance: audio path and normalised transcript."""

    def __init__(self, csv_path, max_items=0, seed=42):
        df = pd.read_csv(csv_path)
        if max_items and max_items < len(df):
            df = df.sample(n=max_items, random_state=seed)
        self.items = df[["path", "text_norm"]].to_dict("records")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


@dataclass
class WhisperCollator:
    """Loads audio, makes log-Mel features and padded label ids (-100 = ignored)."""
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, batch):
        audio = [librosa.load(b["path"], sr=16000)[0] for b in batch]
        feats = self.processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt")
        labels = self.processor.tokenizer([b["text_norm"] for b in batch], padding=True,
                                          return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        # the model adds the start token itself, so drop it from the labels if present
        if (ids[:, 0] == self.decoder_start_token_id).all():
            ids = ids[:, 1:]
        return {"input_features": feats["input_features"], "labels": ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default="data/manifests")
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--out", default="checkpoints/whisper-small-ne")
    ap.add_argument("--max_steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--eval_steps", type=int, default=500)
    ap.add_argument("--eval_max", type=int, default=400, help="validation utterances used during training")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps(vars(args), indent=2))

    processor = WhisperProcessor.from_pretrained(args.model, language="nepali", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.generation_config.language = "nepali"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    model.config.use_cache = False

    train = ManifestDataset(Path(args.manifests) / "train.csv")
    val = ManifestDataset(Path(args.manifests) / "val.csv", max_items=args.eval_max, seed=args.seed)
    print(f"train={len(train)} val={len(val)} model={args.model}")

    collator = WhisperCollator(processor, model.config.decoder_start_token_id)
    tok = processor.tokenizer

    def compute_metrics(pred):
        label_ids = np.where(pred.label_ids != -100, pred.label_ids, tok.pad_token_id)
        hyps = tok.batch_decode(pred.predictions, skip_special_tokens=True)
        refs = tok.batch_decode(label_ids, skip_special_tokens=True)
        s = score(refs, hyps)
        return {"wer": s.wer, "cer": s.cer}

    targs = dict(
        output_dir=str(out),
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup,
        max_steps=args.max_steps,
        gradient_checkpointing=True,
        fp16=torch.cuda.is_available(),
        save_strategy="steps",
        save_steps=args.eval_steps,
        eval_steps=args.eval_steps,
        save_total_limit=2,
        logging_steps=25,
        predict_with_generate=True,
        generation_max_length=128,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        seed=args.seed,
    )
    # the argument name changed between transformers versions
    params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    targs["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "steps"
    training_args = Seq2SeqTrainingArguments(**targs)

    tkw = dict(model=model, args=training_args, train_dataset=train, eval_dataset=val,
               data_collator=collator, compute_metrics=compute_metrics)
    tparams = inspect.signature(Seq2SeqTrainer.__init__).parameters
    tkw["processing_class" if "processing_class" in tparams else "tokenizer"] = processor.feature_extractor
    trainer = Seq2SeqTrainer(**tkw)

    resume = any(p.name.startswith("checkpoint-") for p in out.iterdir())
    trainer.train(resume_from_checkpoint=resume or None)

    final = out / "final"
    trainer.save_model(str(final))
    processor.save_pretrained(str(final))
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    best = trainer.state.best_metric
    print(f"best validation WER: {best}  checkpoint: {trainer.state.best_model_checkpoint}")
    print("saved final model to", final)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
