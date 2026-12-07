"""Streaming detection over a call (Ch 24): windowing, score aggregation, sequential tests,
three-zone decisions and latency budgets. All scores are LLRs: positive = evidence of bona fide.

Every function keeps its state explicit: the aggregators take the previous state and return
the new one, so a caller can checkpoint, inspect or replay them.
"""
from __future__ import annotations

import numpy as np


def window_starts(n_samples: int, win: int = 64000, hop: int = 32000) -> np.ndarray:
    """Start indices of fixed windows (4 s every 2 s at 16 kHz by default). The last window is
    aligned to the end so the tail is covered; clips shorter than one window give [0] (pad)."""
    if n_samples <= win:
        return np.array([0])
    s = list(range(0, n_samples - win + 1, hop))
    if s[-1] != n_samples - win:
        s.append(n_samples - win)
    return np.array(s)


def ewma_step(state: float | None, llr: float, alpha: float = 0.3) -> float:
    """Exponentially weighted moving average of window LLRs. state None = first window."""
    return llr if state is None else (1 - alpha) * state + alpha * llr


def sprt_step(state: float, llr: float, a: float = -4.6, b: float = 4.6):
    """Wald's sequential probability ratio test on independent window LLRs.
    state = cumulative LLR. Decide 'fake' when it falls below a, 'bona' above b, else 'continue'.
    Wald's approximations: a ≈ ln(β/(1-α)), b ≈ ln((1-β)/α); ±4.6 ≈ α = β = 1%."""
    s = state + llr
    return s, ("fake" if s <= a else "bona" if s >= b else "continue")


def sprt_thresholds(alpha: float, beta: float):
    """alpha = P(decide fake | bona), beta = P(decide bona | fake)."""
    return float(np.log(alpha / (1 - beta))), float(np.log((1 - alpha) / beta))


def three_zone(llr: float, t_low: float, t_high: float) -> str:
    """Decoupled risk policy: block below t_low, pass above t_high, otherwise abstain
    (step-up authentication, agent challenge, human review)."""
    return "block" if llr < t_low else "pass" if llr > t_high else "abstain"


def rtf(processing_s: float, audio_s: float) -> float:
    """Real-time factor: processing time / audio duration. < 1 keeps up with the stream."""
    return processing_s / audio_s


def decision_latency(win_s: float, hop_s: float, n_windows: int, compute_s: float) -> float:
    """Time from call start to a decision taken after n_windows windows:
    the audio of the first window, plus (n-1) hops of new audio, plus the last window's compute."""
    return win_s + (n_windows - 1) * hop_s + compute_s
