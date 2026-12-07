"""Mel cepstral distortion with dynamic time warping (DTW). Used only for the rebuild check on Colossians.

Setting fixed before the run in config.yaml (mcd: coef_start, coef_end, frame shift, sample rate).
MCD (dB) = (10 / ln 10) * sqrt(2 * sum_d (c_d - c'_d)^2), averaged over DTW-aligned frames.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import dct
from scipy.signal import resample_poly


def mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    def hz2mel(f): return 2595 * np.log10(1 + f / 700)
    def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)
    mels = np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel2hz(mels) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[m - 1, k] = (k - l) / max(1, c - l)
        for k in range(c, r):
            fb[m - 1, k] = (r - k) / max(1, r - c)
    return fb


def mel_cepstrum(x: np.ndarray, sr: int, n_fft: int, shift_ms: float, n_mels: int, n_coef: int) -> np.ndarray:
    hop = int(sr * shift_ms / 1000)
    win = np.hanning(n_fft)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * win
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = np.log(np.maximum(spec @ mel_filterbank(sr, n_fft, n_mels).T, 1e-10))
    return dct(mel, type=2, axis=1, norm="ortho")[:, :n_coef]


def dtw_path(a: np.ndarray, b: np.ndarray) -> list[tuple[int, int]]:
    n, m = len(a), len(b)
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            acc[i, j] = d[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        k = np.argmin([acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]])
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    return path[::-1]


def mcd_dtw(x: np.ndarray, sr_x: int, y: np.ndarray, sr_y: int, sample_rate: int = 22050, n_fft: int = 1024,
            frame_shift_ms: float = 5.0, n_mels: int = 80, coef_start: int = 1, coef_end: int = 13, **_) -> float:
    """MCD in dB between synthesised x and reference y, both resampled to sample_rate."""
    if sr_x != sample_rate:
        x = resample_poly(x, sample_rate, sr_x)
    if sr_y != sample_rate:
        y = resample_poly(y, sample_rate, sr_y)
    cx = mel_cepstrum(x, sample_rate, n_fft, frame_shift_ms, n_mels, coef_end + 1)[:, coef_start:coef_end + 1]
    cy = mel_cepstrum(y, sample_rate, n_fft, frame_shift_ms, n_mels, coef_end + 1)[:, coef_start:coef_end + 1]
    path = dtw_path(cx, cy)
    diffs = np.array([cx[i] - cy[j] for i, j in path])
    return float(np.mean((10.0 / np.log(10)) * np.sqrt(2.0 * (diffs ** 2).sum(axis=1))))
