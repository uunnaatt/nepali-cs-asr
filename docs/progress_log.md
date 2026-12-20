# Progress Log

Write a few lines each time you work on the project. Copy the numbers into the monthly log sheet and the final report.

## Sprint 1 (Dec 2026) — Data understanding and preparation

Kaggle notebook: `nepali-cs-asr sprint 1 data and baseline` (GPU T4 x2)

| Date | What I did | Result / evidence |
|---|---|---|
| 6 Dec | Created GitHub repo, folder structure, requirements.txt | https://github.com/uunnaatt/nepali-cs-asr |
| 6 Dec | Wrote text normalisation, WER/CER, per-language WER and CMI utilities | `pytest`: 17 passed (laptop, GitHub Actions and Kaggle) |
| 6 Dec | Drafted transcription guidelines v0.1 and consent form | `docs/` |
| 6 Dec | Downloaded SLR54 part 0 (`asr_nepali_0.zip`) + `utt_spk_text.tsv` | 157,905 transcripts in total; 9,935 audio clips in part 0 |
| 6 Dec | Ran `prepare_slr54.py` (speaker-disjoint split, seed 42) | 9,935 utts, 9.75 h, 526 speakers, all 16 kHz. Train 9,027 utts / 8.83 h / 474 spk; val 470 / 0.49 h / 26 spk; test 438 / 0.43 h / 26 spk |
| 6 Dec | Ran `explore_slr54.py` | Mean clip 3.53 s (max 29.2 s); mean 2.96 words/utt; vocabulary 10,970 words; 78 distinct characters; median 19 utts per speaker; **0.01% of utterances contain any Latin-script (English) word** |
| 6 Dec | Ran zero-shot Whisper-small on 300 test utts (language `ne`, transcribe) | **WER 316.0%, CER 163.4%** (jiwer gives identical values). 34 of 300 outputs (11.3%) are repetition loops; without them WER 120.5%, CER 49.1% (n = 266). Runtime 73 s |

### Problems and decisions
- Zero-shot Whisper-small often falls into repetition loops on short clips (e.g. one word repeated dozens of times), which pushes WER above 100%. The baseline is reported as-is; decoding settings stay fixed so later comparisons are fair.
- SLR54 contains almost no English words (0.01% of utterances), which confirms that a separate code-switched test set is needed.
- Only part 0 of 16 SLR54 archives was used for this first pass; the full corpus is needed for fine-tuning.

### Next
- Download the full SLR54 corpus and re-run the split.
- Fine-tuning script (Seq2SeqTrainer) and first training run with checkpoints; track validation WER.
- Start collecting consented code-switched recordings.

## Sprint 2 (Dec 2026) — Fine-tuning and test-set preparation

Kaggle notebook: `nepali-cs-asr sprint 2 fine-tuning`, Version 1 (GPU T4, 9,003 s, ran successfully)

| Date | What I did | Result / evidence |
|---|---|---|
| 19 Dec | Wrote `finetune_whisper.py` (Seq2SeqTrainer, checkpoints, best model by validation WER) and `scripts/run_sprint2.sh` | End-to-end smoke test passed on Kaggle |
| 19 Dec | Added paired bootstrap confidence intervals (`bootstrap.py`, `compare_systems.py`) | 1,000 resamples, 95% intervals |
| 19 Dec | Code-switched test set preparation: recording protocol, read prompts, metadata template, `cs_metadata.py`, `segment_audio.py` | Supervisor approved using Nepali podcasts |
| 19 Dec | Unit tests | 31 passed (laptop, GitHub Actions, Kaggle) |
| 19 Dec | SLR54 parts 0-3, speaker-disjoint split (seed 42) | 39,522 utts, 38.72 h, 527 speakers. Train 35,496 / 34.72 h / 475 spk; val 2,103 / 2.14 h / 26 spk; test 1,923 / 1.85 h / 26 spk |
| 19 Dec | Fine-tuned Whisper-small, 3,000 steps (batch 16, lr 1e-5, warm-up 300, fp16) | Validation WER (400 utts) by step: 500 = 53.9%, 1000 = 38.9%, 1500 = 34.8%, 2000 = 31.1%, 2500 = 29.0%, 3000 = 28.0% (best) |
| 19 Dec | Zero-shot vs fine-tuned on the full test set (1,923 utts, same decoding settings) | **WER 245.4% [224.3, 265.2] -> 29.5% [28.0, 30.8]**; **CER 129.5% [116.6, 141.3] -> 8.0% [7.6, 8.5]**. Paired bootstrap difference: WER 215.9 points [194.9, 235.9], CER 121.5 points [108.6, 133.4], p < 0.001 |

### Problems and decisions
- Validation WER was still falling at step 3,000 (29.0% -> 28.0% over the last 500 steps), so a longer run or more SLR54 parts may help further.
- SLR54 parts 0-3 contain no English words in practice (0.0% of utterances), so the fine-tuned model has seen essentially no English; its effect on English words in code-switched speech is the next question.
- Test speakers never appear in training, so the 29.5% WER is on unseen voices.

### Next
- Choose Nepali podcast episodes, cut into clips with `segment_audio.py`, transcribe the first 30-60 minutes.
- Evaluate zero-shot (one vs two language tokens) and fine-tuned Whisper on the code-switched clips, with per-language WER.
- Set up Google Speech-to-Text for the three-system comparison.
