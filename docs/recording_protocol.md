# Recording Protocol — Code-Switched Nepali-English Test Set

**Version 0.1 (December 2026).** Use together with `transcription_guidelines.md` and `consent_form.md`.

Target: **2–3 hours** of natural Nepali-English speech, **evaluation only** (never used for training).

## 1. Speakers
- Aim for 12–20 adult speakers, balanced by gender where possible, from different home regions.
- Every speaker signs the consent form **before** recording. Record the participant code (S01, S02, …), never the name, in the metadata.
- A speaker's clips all stay in the test set; nobody is recorded twice under different codes.

## 2. Equipment and settings
- Quiet room; phone or laptop microphone 20–30 cm from the mouth.
- Record as WAV, **16 kHz, mono, 16-bit** if the app allows. If not, record at a higher rate and convert:
  `ffmpeg -i input.m4a -ac 1 -ar 16000 cs_S01_0001.wav`
- Do a 10-second test and listen back before the main session.

## 3. Session (about 10 minutes per speaker)
1. Two minutes of free talk to settle in (not used).
2. **Topic talk (6–8 minutes):** the speaker talks naturally about two or three topics below, mixing English as they normally would. Do not ask them to add English on purpose.
3. **Read prompts (2 minutes, optional):** read 10 sentences from `docs/read_prompts.txt` if more English-heavy speech is needed. Mark these clips `domain = read` in the metadata so they can be analysed separately.

### Topic list
- Your studies or job, and what a normal day looks like
- A piece of technology you use every day (phone, laptop, apps)
- A recent film, series or game, and what you thought of it
- Planning a trip or an event with friends
- Cooking, food, or a favourite restaurant
- Football, cricket or another sport you follow
- Social media and online shopping
- Something you learned recently

## 4. After recording
1. Cut the recording into clips of **2–30 seconds** at natural pauses (e.g. Audacity "Label Sounds", or by hand). Name clips `cs_<speaker>_<nnnn>.wav`.
2. Transcribe each clip following `transcription_guidelines.md`.
3. Add one row per clip to `data/codeswitched/metadata.csv` (copy the template).
4. Run `python src/cs_metadata.py data/codeswitched/metadata.csv --out data/codeswitched/metadata_scored.csv` to add the English ratio, code-mixing index and mixed tokens.
5. A second person re-transcribes a random 10% of clips for the agreement check.

## 5. Storage and privacy
- Audio lives only in `data/codeswitched/audio/`, which is git-ignored. Never upload it to GitHub or share it.
- Keep the signed consent forms separately from the audio.
- Delete the audio after the project is assessed, as promised in the consent form.
