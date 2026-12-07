"""Offline mocks for demo mode. They cost nothing and answer from a hidden truth with realistic noise.

The hidden truth lives in 02_data/interim/demo_truth.json, written by make_demo_data.py.
Demo numbers are never results.
"""
from __future__ import annotations

import json
import math
import wave
from pathlib import Path

import numpy as np

from common import ROOT, derived_seed

TRUTH = ROOT / "02_data" / "interim" / "demo_truth.json"


def truth() -> dict:
    if not TRUTH.exists():
        raise SystemExit("Demo truth not found. Run: python 04_src/make_demo_data.py")
    return json.loads(TRUTH.read_text(encoding="utf-8"))


def mock_duration(text: str) -> float:
    """Seconds of speech for a sentence: about 0.07 s per character plus pauses."""
    return 0.3 + 0.07 * len(text)


def mock_waveform(text: str, system: str, seed: int, sr: int = 22050, seconds: float | None = None) -> np.ndarray:
    """A deterministic toy signal: one tone per character, with noise set by the system's hidden quality."""
    t = truth()
    noise = t["noise_level"].get(system, 0.1)
    rng = np.random.default_rng(seed)
    dur = seconds or mock_duration(text)
    n = int(sr * dur)
    out = np.zeros(n, dtype=np.float32)
    seg = max(1, n // max(1, len(text)))
    for i, ch in enumerate(text):
        f = 120 + (ord(ch) % 40) * 12
        idx = np.arange(i * seg, min(n, (i + 1) * seg))
        out[idx] = 0.3 * np.sin(2 * math.pi * f * idx / sr)
    out += noise * rng.standard_normal(n).astype(np.float32) * 0.3
    return out


def write_wav(p: Path, x: np.ndarray, sr: int = 22050) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    y = np.clip(x, -1, 1)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((y * 32767).astype("<i2").tobytes())


def read_wav(p: Path) -> tuple[np.ndarray, int]:
    if str(p).lower().endswith(".flac"):          # corpus references (real mode). Needs soundfile (extras)
        import soundfile as sf
        x, sr = sf.read(str(p), dtype="float32")
        return (x if x.ndim == 1 else x.mean(axis=1)), sr
    with wave.open(str(p), "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32767
    return x, sr


def corrupt(text: str, rate_points: float, seed: int) -> str:
    """Return text with about rate_points% of characters substituted, deleted or inserted."""
    rng = np.random.default_rng(seed)
    alphabet = list("abdefghiklmnoprstuwyɛɔ ")
    out = []
    p = max(0.0, rate_points) / 100.0
    for ch in text:
        u = rng.random()
        if u < p / 3:
            continue                                   # deletion
        if u < 2 * p / 3:
            out.append(alphabet[rng.integers(len(alphabet))])  # substitution
            continue
        out.append(ch)
        if u < p:
            out.append(alphabet[rng.integers(len(alphabet))])  # insertion
    return "".join(out)


def mock_asr(reference: str, system: str, side: str, variant: str, precision: str, seed: int, degrade: float = 0.0) -> str:
    """The mock recogniser 'hears' the clip: error = hidden system error for that side, plus noise."""
    t = truth()
    base = t["cer_points"][system][side]
    if system == "L4_bibletts" and variant == "full":
        base += t["spelling_penalty_points"]
    if precision == "int8":
        base += t["int8_penalty_points"].get(system, 1.0)
    rng = np.random.default_rng(seed)
    rate = max(0.0, base + rng.normal(0, 3.0)) + degrade
    return corrupt(reference, rate, seed)


def mock_latency(system: str, precision: str, threads: int, audio_sec: float, seed: int) -> float:
    t = truth()
    rtf = t["rtf"][system] * (0.6 if precision == "int8" else 1.0) * (0.75 if threads == 4 else 1.0)
    rng = np.random.default_rng(seed)
    return max(0.01, audio_sec * rtf * (1 + rng.normal(0, 0.05)))


def seed_for(cfg: dict, *parts) -> int:
    return derived_seed(cfg["seed"], *parts)
