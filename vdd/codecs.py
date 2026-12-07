"""Real telephony and streaming codecs for augmentation and evaluation (Ch 24).

NumPy cannot honestly simulate a CELP codec: the artifacts come from the codec's own analysis-by-
synthesis search, quantisers and post-filters. So this module runs the REAL codecs through ffmpeg
when the local build has them, and says plainly which ones it cannot run. Nothing here is imported
by the rest of vdd; the course's numeric tests skip it when ffmpeg is missing.

    spec = CODECS["gsm_fr"];  y = codec_roundtrip(x, 16000, spec)    # (N,) -> (N,), same length
    available()  -> {name: True/False} for this machine's ffmpeg

Pipeline of codec_roundtrip, every step explicit:
    x (N,) float at fs_in -> resample to the codec rate -> float32 PCM -> ffmpeg encode (bit rate)
      -> ffmpeg decode -> float32 at the codec rate -> resample to fs_in -> align and trim to N
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from math import gcd

import numpy as np
from scipy.signal import resample_poly, correlate


@dataclass(frozen=True)
class CodecSpec:
    name: str
    fs: int                    # codec sampling rate
    band: tuple                # nominal audio band kept (Hz)
    kbps: float | None         # bit rate (None = fixed by the codec)
    encoder: str | None        # ffmpeg encoder name, None if ffmpeg has none
    container: str             # ffmpeg muxer for the encoded stream
    how: str                   # what the codec transmits
    reference: str             # where to get a bit-exact implementation


CODECS = {
    "g711_mu":  CodecSpec("G.711 μ-law", 8000, (300, 3400), 64, "pcm_mulaw", "wav",
                          "8-bit companded samples (segmented approximation of the μ-law curve)", "ITU-T G.711"),
    "g711_a":   CodecSpec("G.711 A-law", 8000, (300, 3400), 64, "pcm_alaw", "wav",
                          "8-bit companded samples, A = 87.6", "ITU-T G.711"),
    "g726_32":  CodecSpec("G.726 ADPCM", 8000, (300, 3400), 32, "g726", "wav",
                          "4 bits per sample of adaptively quantised prediction error", "ITU-T G.726"),
    "gsm_fr":   CodecSpec("GSM-FR", 8000, (300, 3400), 13, "libgsm", "gsm",
                          "RPE-LTP: 8 LPC reflection coeffs + long-term predictor + pulse excitation, 20 ms", "ETSI GSM 06.10"),
    "g722":     CodecSpec("G.722", 16000, (50, 7000), 64, "g722", "wav",
                          "two-band sub-band ADPCM (wideband, 'HD voice' on many IP phones)", "ITU-T G.722"),
    "opus_nb":  CodecSpec("Opus 12k", 16000, (50, 6000), 12, "libopus", "ogg",
                          "SILK (LPC) at low rates, CELT (MDCT) at high rates; WebRTC default", "RFC 6716 (libopus)"),
    "mp3_64":   CodecSpec("MP3 64k", 16000, (20, 8000), 64, "libmp3lame", "mp3",
                          "MDCT with a psychoacoustic model; drops 'inaudible' detail", "LAME"),
    "amr_nb":   CodecSpec("AMR-NB 12.2", 8000, (300, 3400), 12.2, None, "amr",
                          "ACELP, 244 bits per 20 ms frame", "3GPP TS 26.073 C code, or ffmpeg built with libopencore-amrnb"),
    "g729":     CodecSpec("G.729", 8000, (300, 3400), 8, None, "g729",
                          "CS-ACELP, 10 ms frames (ffmpeg can decode but not encode)", "ITU-T G.729 reference code (bcg729)"),
    "amr_wb":   CodecSpec("AMR-WB 23.85", 16000, (50, 7000), 23.85, None, "amr",
                          "ACELP with high-band extension", "3GPP TS 26.173, or ffmpeg with libvo-amrwbenc"),
    "evs_wb":   CodecSpec("EVS-WB 13.2", 16000, (50, 7000), 13.2, None, None,
                          "switched ACELP / MDCT (VoLTE, 5G voice)", "3GPP TS 26.443 floating-point reference code"),
}


def ffmpeg_ok() -> bool:
    return shutil.which("ffmpeg") is not None


def _encoders() -> set:
    if not ffmpeg_ok():
        return set()
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return {ln.split()[1] for ln in out.splitlines() if ln[:1] == " " and len(ln.split()) > 1}


def available() -> dict:
    enc = _encoders()
    return {k: (s.encoder is not None and s.encoder in enc) for k, s in CODECS.items()}


def _resample(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if fs_in == fs_out:
        return x
    g = gcd(fs_in, fs_out)
    return resample_poly(x, fs_out // g, fs_in // g)


def _ffmpeg(args: list, data: bytes) -> bytes:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", *args], input=data, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode(errors="replace").strip())
    return p.stdout


def align(y: np.ndarray, x: np.ndarray, max_lag: int = 2000) -> tuple[np.ndarray, int]:
    """Undo the codec's delay: find the lag maximising the cross-correlation, shift y, trim to len(x)."""
    c = correlate(y[:len(x) + max_lag], x, mode="full", method="fft")
    mid = len(x) - 1
    lag = int(np.argmax(c[mid: mid + max_lag + 1]))
    out = y[lag: lag + len(x)]
    return np.pad(out, (0, len(x) - len(out))), lag


def codec_roundtrip(x: np.ndarray, fs: int, spec: CodecSpec) -> np.ndarray:
    """Encode and decode x (N,) at fs through a real codec. Returns (N,) at fs, delay-aligned."""
    if spec.encoder is None:
        raise NotImplementedError(f"{spec.name}: no encoder in ffmpeg; use {spec.reference}")
    if spec.encoder not in _encoders():
        raise NotImplementedError(f"{spec.name}: this ffmpeg build lacks '{spec.encoder}'")
    xc = _resample(np.asarray(x, np.float64), fs, spec.fs).astype("<f4")
    enc = ["-c:a", spec.encoder]
    if spec.kbps and spec.encoder not in ("pcm_mulaw", "pcm_alaw", "libgsm", "g722"):
        enc += ["-b:a", f"{int(spec.kbps * 1000)}"]
    if spec.encoder == "g726":
        enc += ["-b:a", "32000"]
    raw_in = ["-f", "f32le", "-ar", str(spec.fs), "-ac", "1", "-i", "pipe:0"]
    coded = _ffmpeg(raw_in + enc + ["-f", spec.container, "pipe:1"], xc.tobytes())
    dec = _ffmpeg(["-i", "pipe:0", "-f", "f32le", "-ar", str(spec.fs), "-ac", "1", "pipe:1"], coded)
    y = _resample(np.frombuffer(dec, "<f4").astype(np.float64), spec.fs, fs)
    return align(y, np.asarray(x, np.float64))[0]


def packet_loss(x: np.ndarray, fs: int, p: float, r, frame_ms: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Drop each 20 ms packet independently with probability p and conceal it by repeating the
    previous packet with a 0.5 gain (a crude stand-in for a codec's PLC). Returns (audio, lost mask)."""
    n = int(fs * frame_ms / 1000)
    y = np.array(x, float)
    lost = r.random(len(x) // n) < p
    for k in np.where(lost)[0]:
        y[k * n:(k + 1) * n] = 0.5 * y[(k - 1) * n:k * n] if k > 0 else 0.0
    return y, lost


def snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    """Waveform SNR. Meaningful for waveform codecs (G.711, ADPCM). Parametric (GSM, CELP) and
    perceptual (Opus, MP3) codecs do not try to match samples, so their SNR is low (on a synthetic
    vowel: GSM-FR 16 dB, Opus 12k 10 dB, versus G.711 37-40 dB) even when the speech sounds fine."""
    return float(10 * np.log10(np.sum(ref ** 2) / (np.sum((ref - test) ** 2) + 1e-20)))
