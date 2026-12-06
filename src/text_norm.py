"""Text normalisation shared by every system we score.

All references and hypotheses (base Whisper, fine-tuned Whisper, Google STT)
must pass through `normalise()` before WER/CER, so differences in punctuation
or casing never count as recognition errors.
"""
import re
import unicodedata

# Devanagari danda / double danda plus common ASCII and Unicode punctuation.
_PUNCT = re.compile(r"[।॥\.,!?;:\"“”‘’'`\(\)\[\]\{\}<>…\-–—_/\\|@#\$%\^&\*\+=~]")
_SPACE = re.compile(r"\s+")
# Zero-width joiner / non-joiner sometimes appear in Nepali text.
_ZW = re.compile("[" + "".join(map(chr, (0x200B, 0x200C, 0x200D, 0xFEFF))) + "]")


def normalise(text: str) -> str:
    """Return a normalised version of `text` for scoring.

    - Unicode NFC (so the same Devanagari character has one code-point form)
    - remove zero-width characters
    - lowercase Latin (English) letters
    - remove punctuation, including Devanagari danda (।)
    - collapse whitespace
    """
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _ZW.sub("", text)
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    text = _SPACE.sub(" ", text).strip()
    return text
