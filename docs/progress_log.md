# Progress Log

Write a few lines each time you work on the project. Copy the numbers into the monthly log sheet and the final report.

## Sprint 1 (Dec 2026) — Data understanding and preparation

| Date | What I did | Result / evidence |
|---|---|---|
| | Created GitHub repo, folder structure, requirements.txt | repo link: |
| | Wrote text normalisation, WER/CER, per-language WER and CMI utilities | `pytest`: 17 passed |
| | Drafted transcription guidelines v0.1 and consent form | `docs/` |
| | Downloaded SLR54 part (asr_nepali_0 …) | ___ utterances, ___ hours |
| | Ran `prepare_slr54.py` | train/val/test = ___ / ___ / ___ utts |
| | Ran `explore_slr54.py` | ___ % utterances contain English words |
| | Ran base Whisper-small baseline on ___ test utts | WER = ___ %, CER = ___ % |

### Problems and decisions
-

### Next
- Fine-tuning script (Seq2SeqTrainer) and first training run with checkpoints
