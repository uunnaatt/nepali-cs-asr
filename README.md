# Fine-Tuning Whisper for Code-Switched Nepali-English ASR

Final year project (6CS007) — Unnat Jung Thapa (2548867), supervisor Utsav Dahal.

Fine-tune Whisper-small on OpenSLR SLR54 (Nepali), then benchmark base Whisper, fine-tuned Whisper and Google Speech-to-Text on clean Nepali and on a new code-switched Nepali-English test set. Method: CRISP-DM in two-week sprints.

## Repository layout
```
src/
  text_norm.py          shared normalisation (NFC, danda/punctuation removal, lowercase English)
  metrics.py            WER, CER, per-language WER, script-confusion count
  cmi.py                Code-Mixing Index (Gambäck & Das, 2014)
  prepare_slr54.py      SLR54 -> speaker-disjoint train/val/test manifests
  explore_slr54.py      data-understanding stats + plots
  baseline_whisper.py   zero-shot base Whisper-small WER/CER
tests/test_core.py      unit tests for normalisation, metrics, CMI
docs/
  transcription_guidelines.md
  consent_form.md
  progress_log.md
data/        (git-ignored audio; manifests are small and can be committed)
results/     JSON results and plots used in the report
```

## Quick start (laptop)
```bash
pip install -r requirements.txt
pytest -q                     # all tests should pass
```

## Running on Kaggle (free GPU)
1. New Notebook → Settings → Accelerator **GPU T4 x2**, Internet **On**.
2. Get the code and data (start with 1–2 zips; the full set is 16 zips of ~580 MB):
```bash
!git clone https://github.com/uunnaatt/nepali-cs-asr.git
%cd nepali-cs-asr
!pip install -q jiwer
!mkdir -p data/raw && cd data/raw && \
  wget -q https://www.openslr.org/resources/54/utt_spk_text.tsv && \
  wget -q https://www.openslr.org/resources/54/asr_nepali_0.zip && unzip -q asr_nepali_0.zip
```
3. Find where the audio landed (`!ls data/raw`), then:
```bash
!python src/prepare_slr54.py --root data/raw --out data/manifests
!python src/explore_slr54.py --manifests data/manifests
!python src/baseline_whisper.py --manifest data/manifests/test.csv --n 300
```
`prepare_slr54.py` looks for `utt_spk_text.tsv` directly inside `--root`; move it there if it unzips somewhere else.
4. Download `results/` and commit it to GitHub.

## Data
- **SLR54** — ~157K crowd-sourced Nepali utterances, CC BY-SA 4.0 (Kjartansson et al., 2018). https://www.openslr.org/54/
- **Code-switched test set** — 2–3 h, consented / openly licensed audio only, evaluation only. See `docs/`.
