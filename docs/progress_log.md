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
