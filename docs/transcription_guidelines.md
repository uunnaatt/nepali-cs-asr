# Transcription Guidelines — Code-Switched Nepali-English Test Set

**Version 0.1 (draft, December 2026)** — change only with a version bump; the test set is frozen once transcription starts.

These rules make every transcript consistent, so WER/CER and per-language WER measure the recogniser and not differences between transcribers.

## 1. Script rule (the most important rule)
| Spoken word | Write it in | Example |
|---|---|---|
| Nepali word | Devanagari | घर, जान्छु, राम्रो |
| English word, said as English | Latin script, lowercase | project, meeting, deadline |
| English word with a Nepali suffix | Latin stem + Devanagari suffix, **no space** | project-मा → **projectमा**, laptop-को → **laptopको** |
| Fully nativised loanword (no longer felt as English) | Devanagari | कलेज, बस (see §2) |

Per-language WER depends on this rule: the scorer tags a token as Nepali if it contains Devanagari and as English if it contains only Latin letters. Mixed tokens like *projectमा* are tagged Nepali (they contain Devanagari), so record them in the metadata column `mixed_tokens` for separate analysis.

## 2. Loanwords that are hard to decide
Keep a shared list in `docs/loanword_list.csv` (word, decision, date). Default rule: if the word has a common Nepali spelling used in newspapers (e.g. कलेज, बस, फोन), write it in Devanagari; otherwise use Latin script. Add every decision to the list so all clips follow it.

## 3. Numbers, dates, abbreviations
- Numbers: write as spoken words in the language spoken. "पाँच वटा", "five minutes".
- Abbreviations spoken letter by letter: capital-free with no dots — "ai", "gpu", "bsc".
- Years: as spoken ("two thousand twenty six" / "दुई हजार छब्बीस").

## 4. Punctuation and casing
No punctuation is needed (it is removed before scoring). Use lowercase for English.

## 5. Disfluencies and noise
| Event | Write |
|---|---|
| Filled pause (um, uh, अँ) | omit |
| Repeated word ("म म जान्छु") | write each repetition |
| Cut-off word | omit |
| Unclear word | `[unk]` — clips with more than 2 `[unk]` are excluded |
| Laughter, music, noise | omit; note in metadata `noise` column |
| Overlapping speakers | exclude the segment |

## 6. Segmentation
- Clips between 2 and 30 seconds (Whisper's input limit is 30 s).
- Cut at pauses, never mid-word.
- File name: `cs_<speaker>_<nnnn>.wav`, 16 kHz mono.

## 7. Metadata (one row per clip in `metadata.csv`)
`clip_id, speaker_id, gender, age_band, source (self/permission/open-licence), licence, duration_sec, domain (lecture/tech/casual/podcast), noise (clean/some/noisy), cmi, english_ratio, mixed_tokens, transcriber, reviewed_by`

`cmi` and `english_ratio` are calculated automatically with `src/cmi.py`.

## 8. Agreement check
A second person independently transcribes a random 10% of clips. Report WER between the two transcripts (inter-annotator disagreement). If it is above ~10%, review the guidelines before continuing.
