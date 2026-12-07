"""The one scorer. Every metric for every system is computed here, from logged components.

No other script computes its own metric. A test fails if any script disagrees with this module.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from statistics import mean

PUNCT_RE = re.compile(r"[^\w\sɛɔ']", flags=re.UNICODE)
SPACE_RE = re.compile(r"\s+")
MERGE = str.maketrans({"ɛ": "e", "ɔ": "o"})


def norm_for_cer(text: str, merge_special: bool = False) -> str:
    """CER scoring rule: NFC, lowercase, punctuation removed, spaces collapsed.
    merge_special=True gives the supporting score where ɛ->e and ɔ->o (typing slips, not hearing)."""
    t = unicodedata.normalize("NFC", text).lower()
    t = PUNCT_RE.sub(" ", t)
    t = SPACE_RE.sub(" ", t).strip()
    if merge_special:
        t = t.translate(MERGE)
    return t


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings (characters)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str, merge_special: bool = False) -> float:
    """Character error rate in points (0 to 100+), reference = the sentence text."""
    r = norm_for_cer(reference, merge_special)
    h = norm_for_cer(hypothesis, merge_special)
    if not r:
        raise ValueError("Empty reference sentence")
    return 100.0 * edit_distance(r, h) / len(r)


def rtf(synth_seconds: float, audio_seconds: float) -> float:
    """Real-time factor: time to make the audio divided by its length. Below 1 means faster than speech."""
    if audio_seconds <= 0:
        raise ValueError("Audio length must be positive")
    return synth_seconds / audio_seconds


def words_per_minute(text: str, audio_seconds: float) -> float:
    return 60.0 * len(norm_for_cer(text).split()) / audio_seconds


def per_sentence_means(rows: list[dict], value_key: str) -> dict:
    """{(system, sentence_id): mean value} over listeners. Used by the primary paired test."""
    acc = defaultdict(list)
    for r in rows:
        acc[(r["system"], r["sentence_id"])].append(float(r[value_key]))
    return {k: mean(v) for k, v in acc.items()}


def system_means(rows: list[dict], value_key: str) -> dict:
    acc = defaultdict(list)
    for r in rows:
        acc[r["system"]].append(float(r[value_key]))
    return {k: mean(v) for k, v in acc.items()}


def share_low_mos(rows: list[dict], threshold: int = 2) -> dict:
    acc = defaultdict(list)
    for r in rows:
        acc[r["system"]].append(1.0 if int(float(r["score"])) <= threshold else 0.0)
    return {k: 100.0 * mean(v) for k, v in acc.items()}
