"""RawBoost (Tak et al. 2022), following the released RawBoost.py in SSL_Anti-spoofing,
plus calibration and fusion helpers (Ch 22). Shapes: waveforms are (N,).

    1. LnL_convolutive_noise   linear and non-linear convolutive noise (channel, compression-like)
    2. ISD_additive_noise      impulsive, signal-dependent additive noise (clipping-like spikes)
    3. SSI_additive_noise      stationary, signal-independent, coloured additive noise
"""
from __future__ import annotations

import numpy as np
from scipy import signal


def rand_range(r, lo, hi):
    """(hi - lo)·U(0,1) + lo, as in RawBoost.py; works when hi < lo."""
    return (hi - lo) * r.random() + lo


def norm_wav(x, always: bool):
    m = np.max(np.abs(x))
    return x / m if (always or m > 1) and m > 0 else x


def notch_coeffs(r, n_bands=5, min_f=20, max_f=8000, min_bw=100, max_bw=1000,
                 min_coeff=10, max_coeff=100, min_g=0, max_g=0, fs=16000) -> np.ndarray:
    """A cascade of n_bands random FIR band-pass filters, gain-normalised.  -> (taps,)"""
    b = np.array([1.0])
    for _ in range(n_bands):
        fc = rand_range(r, min_f, max_f)
        bw = rand_range(r, min_bw, max_bw)
        c = int(rand_range(r, min_coeff, max_coeff))
        c = c + 1 if c % 2 == 0 else c                       # odd number of taps
        lo, hi = max(fc - bw / 2, 1e-3), min(fc + bw / 2, fs / 2 - 1e-3)
        b = np.convolve(signal.firwin(c, [lo, hi], window="hamming", fs=fs, pass_zero=False), b)
    G = rand_range(r, min_g, max_g)
    _, h = signal.freqz(b, 1, fs=fs)
    return 10 ** (G / 20) * b / np.max(np.abs(h))


def fir_filter(x, b):
    """Filter and remove the group delay of a linear-phase FIR."""
    N = len(b)
    y = signal.lfilter(b, 1, np.concatenate([x, np.zeros(N)]))
    return y[N // 2: N // 2 + len(x)]


def lnl_convolutive(x, r, n_f=5, min_bias=5, max_bias=20, **kw):
    """y = sum_{j=1..N_f} FIR_j(x^j): every order filtered by its own random band-pass bank."""
    y = np.zeros_like(x)
    kw = dict(kw)
    for i in range(n_f):
        if i == 1:                                           # attenuate non-linear terms (as in the code)
            kw["min_g"] = kw.get("min_g", 0) - min_bias
            kw["max_g"] = kw.get("max_g", 0) - max_bias
        y = y + fir_filter(x ** (i + 1), notch_coeffs(r, **kw))
    return norm_wav(y - y.mean(), always=False)


def isd_additive(x, r, P=10, g_sd=2):
    """Add impulses at a random P% of samples: y[p] = x[p] + g_sd * x[p] * (u1*u2), u ~ U(-1,1)."""
    beta = rand_range(r, 0, P)
    n = int(len(x) * beta / 100)
    p = r.choice(len(x), n, replace=False)
    f_r = r.uniform(-1, 1, n) * r.uniform(-1, 1, n)
    y = x.copy()
    y[p] = x[p] + g_sd * x[p] * f_r
    return norm_wav(y, always=False), n


def ssi_additive(x, r, snr_min=10, snr_max=40, **kw):
    """Coloured noise at an SNR drawn from U(snr_min, snr_max) dB."""
    noise = norm_wav(fir_filter(r.standard_normal(len(x)), notch_coeffs(r, **kw)), always=True)
    snr = rand_range(r, snr_min, snr_max)
    noise = noise / np.linalg.norm(noise) * np.linalg.norm(x) / 10 ** (snr / 20)
    return x + noise, snr


# ---------------------------------------------------------------- calibration / fusion

def logistic_calibrate(scores: np.ndarray, labels: np.ndarray, prior: float = 0.5, iters: int = 200):
    """Fit s' = a·s + b by Newton's method on prior-weighted logistic loss, so that s' is an LLR.
    scores (n,) or (n, k) for fusion; labels 1 = bona fide.  Returns (weights, bias)."""
    X = scores.reshape(len(scores), -1)
    X1 = np.hstack([X, np.ones((len(X), 1))])               # (n, k+1)
    w = np.zeros(X1.shape[1])
    n1, n0 = labels.sum(), len(labels) - labels.sum()
    sw = np.where(labels == 1, prior / n1, (1 - prior) / n0)  # class-balanced weights
    logit_prior = np.log(prior / (1 - prior))
    for _ in range(iters):
        z = X1 @ w + logit_prior
        p = 1 / (1 + np.exp(-z))
        g = X1.T @ (sw * (p - labels))
        H = (X1 * (sw * p * (1 - p))[:, None]).T @ X1 + 1e-9 * np.eye(len(w))
        w -= np.linalg.solve(H, g)
    return w[:-1], w[-1]
