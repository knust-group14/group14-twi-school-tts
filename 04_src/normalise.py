"""One text normaliser for every system. Variants are named, never applied by hand.

full       : Unicode NFC, lowercase, punctuation kept for synthesis, spaces collapsed.
stripped   : mirrors the BibleTTS split script, which keeps only plain letters, digits and a few marks.
             Twi letters such as ɛ and ɔ become spaces (INFERRED, confidence high, see 01_audit).
respelled  : loanwords and school terms replaced from the lexicon, then full normalisation.
"""
from __future__ import annotations

import re
import unicodedata

STRIP_RE = re.compile(r"[^a-zA-Z0-9?'’‘´`-]+")   # copied from open-bible-scripts split_verse_asante-twi.py
SPACE_RE = re.compile(r"\s+")
TWI_SPECIAL = ("ɛ", "ɔ", "Ɛ", "Ɔ")


def full(text: str) -> str:
    t = unicodedata.normalize("NFC", text).lower()
    return SPACE_RE.sub(" ", t).strip()


def stripped(text: str) -> str:
    t = unicodedata.normalize("NFC", text).lower()
    t = STRIP_RE.sub(" ", t)
    return SPACE_RE.sub(" ", t).strip()


def respelled(text: str, lexicon: dict[str, str]) -> str:
    t = full(text)
    if not lexicon:
        return t
    # longest entries first, whole words only
    for src in sorted(lexicon, key=len, reverse=True):
        t = re.sub(rf"(?<!\w){re.escape(src.lower())}(?!\w)", lexicon[src], t)
    return t


def apply(text: str, variant: str, lexicon: dict[str, str] | None = None) -> str:
    if variant == "full":
        return full(text)
    if variant == "stripped":
        return stripped(text)
    if variant == "respelled":
        return respelled(text, lexicon or {})
    raise ValueError(f"Unknown input variant: {variant}. Use full, stripped or respelled.")


def count_special(text: str) -> dict:
    """Counts used by test T1 on the corpus transcripts."""
    t = unicodedata.normalize("NFC", text)
    letters = sum(ch.isalpha() for ch in t)
    return {
        "letters": letters,
        "eps_open_o": sum(t.count(c) for c in TWI_SPECIAL),
        "digits": sum(ch.isdigit() for ch in t),
        "verse_tags": len(re.findall(r"\btcr?\d\b", t)),
    }
