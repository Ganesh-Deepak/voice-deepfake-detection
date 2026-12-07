"""Active provenance from first principles (Ch 27): a toy spread-spectrum watermark detected by
correlation, and byte-level hashing as used by signed manifests (C2PA-style).

The watermark here is a teaching device, NOT a secure scheme: it shows why a mark embedded in
the signal survives transcoding that destroys a byte-level signature, and why its detector is a
hypothesis test with a false-alarm rate. Production systems (AudioSeal, WavMark) learn the
embedding and detection jointly against attacks.
"""
from __future__ import annotations

import hashlib

import numpy as np


def ss_carrier(n: int, key: int, fs: float = 16000, band=(500.0, 3000.0)) -> np.ndarray:
    """Pseudo-random ±1 chips from a secret key, band-limited to `band` (inside the telephone
    band so the mark survives 300-3400 Hz channels), unit RMS.  -> (n,)"""
    from scipy.signal import butter, sosfiltfilt
    c = np.random.default_rng(key).choice([-1.0, 1.0], n)
    c = sosfiltfilt(butter(4, band, btype="bandpass", fs=fs, output="sos"), c)
    return c / np.sqrt(np.mean(c ** 2))


def ss_embed(x: np.ndarray, key: int, wmr_db: float = -30.0, fs: float = 16000) -> np.ndarray:
    """Add the carrier at a watermark-to-signal power ratio wmr_db (e.g. -30 dB)."""
    c = ss_carrier(len(x), key, fs)
    return x + c * np.sqrt(np.mean(x ** 2)) * 10 ** (wmr_db / 20)


def ss_detect(y: np.ndarray, key: int, fs: float = 16000) -> float:
    """Normalised correlation statistic z = <y, c> / (||y|| ||c|| / sqrt(n)).
    Without the mark (and y independent of c) z is approximately N(0, 1) for white y; band-limited
    speech raises its variance, so thresholds must be set on unmarked audio, not assumed."""
    c = ss_carrier(len(y), key, fs)
    return float(np.dot(y, c) / (np.linalg.norm(y) * np.linalg.norm(c) / np.sqrt(len(y))))


def sha256_bytes(b: bytes) -> str:
    """The hard binding of a signed manifest: any change to the bytes changes the digest."""
    return hashlib.sha256(b).hexdigest()


def pcm16_bytes(x: np.ndarray) -> bytes:
    return (np.clip(np.round(x * 32768), -32768, 32767).astype("<i2")).tobytes()
