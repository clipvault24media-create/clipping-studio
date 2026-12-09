"""Procedurally synthesised sound effects (original, no licensing restrictions).

Writes 48 kHz WAVs into assets/sound_effects/ if they are missing. Drop your own licensed effects into the
same folder with the same names (or new names) to override or extend the library.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from common import ROOT

SR = 48000
OUT = ROOT / "assets" / "sound_effects"


def _env(n, a=0.005, r=0.2):
    t = np.arange(n) / SR
    att = np.clip(t / a, 0, 1)
    return att * np.exp(-t / r)


def _norm(x, peak=0.89):
    return (x / (np.abs(x).max() + 1e-9) * peak).astype(np.float32)


def _bp(x, lo, hi):
    return sosfilt(butter(2, [lo, hi], btype="band", fs=SR, output="sos"), x)


def whoosh(d=0.45):
    n = int(SR * d)
    t = np.linspace(0, 1, n)
    noise = np.random.default_rng(1).standard_normal(n)
    out = np.zeros(n)
    for k in range(0, n, 512):  # sweeping band-pass
        f = 300 + 3500 * np.sin(np.pi * t[k]) ** 2
        seg = noise[max(0, k - 2048):k + 512]
        out[k:k + 512] = _bp(seg, f * 0.6, min(f * 1.6, 20000))[-len(out[k:k + 512]):]
    return _norm(out * np.sin(np.pi * t) ** 1.5, 0.7)


def pop(d=0.12):
    n = int(SR * d)
    t = np.arange(n) / SR
    f = 900 * np.exp(-t * 30) + 250
    return _norm(np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(n, 0.001, 0.03))


def impact(d=0.9):
    n = int(SR * d)
    t = np.arange(n) / SR
    body = np.sin(2 * np.pi * np.cumsum(55 + 90 * np.exp(-t * 18)) / SR) * _env(n, 0.002, 0.28)
    crack = _bp(np.random.default_rng(2).standard_normal(n), 1500, 7000) * _env(n, 0.001, 0.025)
    return _norm(body + 0.5 * crack)


def bass_hit(d=1.2):
    n = int(SR * d)
    t = np.arange(n) / SR
    return _norm(np.tanh(2.2 * np.sin(2 * np.pi * np.cumsum(42 + 60 * np.exp(-t * 12)) / SR)) * _env(n, 0.003, 0.4))


def ding(d=1.3):
    n = int(SR * d)
    t = np.arange(n) / SR
    x = sum(a * np.sin(2 * np.pi * f * t) for f, a in [(1318.5, 1), (2637, 0.35), (3955, 0.12)])
    return _norm(x * _env(n, 0.002, 0.35), 0.6)


def riser(d=2.0):
    n = int(SR * d)
    t = np.linspace(0, 1, n)
    tone = np.sin(2 * np.pi * np.cumsum(180 + 900 * t ** 2) / SR)
    noise = _bp(np.random.default_rng(3).standard_normal(n), 2000, 9000)
    return _norm((0.6 * tone + 0.4 * noise / 3) * t ** 2 * (1 - np.clip((t - 0.97) / 0.03, 0, 1)), 0.6)


def record_scratch(d=0.5):
    n = int(SR * d)
    t = np.arange(n) / SR
    rate = np.concatenate([np.linspace(1.5, -1.2, n // 2), np.linspace(-1.2, 0.2, n - n // 2)])
    phase = np.cumsum(rate) / SR
    src = np.random.default_rng(4).standard_normal(SR * 2)
    idx = (np.abs(phase * SR * 4) % (len(src) - 1)).astype(int)
    return _norm(_bp(src[idx], 400, 5000) * np.sin(np.pi * t / d), 0.65)


def boing(d=0.6):
    n = int(SR * d)
    t = np.arange(n) / SR
    f = 220 + 160 * np.sin(2 * np.pi * 9 * t) * np.exp(-t * 4)
    return _norm(np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(n, 0.003, 0.22), 0.6)


LIBRARY = {"whoosh": whoosh, "pop": pop, "impact": impact, "bass_hit": bass_hit, "ding": ding,
           "riser": riser, "record_scratch": record_scratch, "boing": boing}


def ensure_library() -> dict[str, Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in LIBRARY.items():
        p = OUT / f"{name}.wav"
        if not p.exists():
            x = fn()
            wavfile.write(p, SR, np.stack([x, x], axis=1))
    return {p.stem: p for p in sorted(OUT.iterdir()) if p.suffix.lower() in (".wav", ".mp3", ".ogg", ".flac", ".m4a")}


if __name__ == "__main__":
    for k, v in ensure_library().items():
        print(k, v)
