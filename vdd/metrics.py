"""Detection metrics (Ch 9). Convention throughout: HIGHER score = more bona fide.

    bona  (n_b,) scores of bona fide trials      spoof (n_s,) scores of spoofed trials
A trial is ACCEPTED as bona fide when score >= threshold τ.
    P_miss(τ) = fraction of bona fide rejected  = mean(bona < τ)
    P_fa(τ)   = fraction of spoofs accepted     = mean(spoof >= τ)
"""
from __future__ import annotations

import numpy as np


def error_curves(bona: np.ndarray, spoof: np.ndarray):
    """Evaluate P_miss and P_fa at every distinct threshold (plus ±inf).
    Returns thresholds (S,), p_miss (S,), p_fa (S,) with S = n_b + n_s + 1."""
    scores = np.concatenate([bona, spoof])
    labels = np.concatenate([np.ones(len(bona)), np.zeros(len(spoof))])
    order = np.argsort(scores, kind="mergesort")
    scores, labels = scores[order], labels[order]
    # threshold placed just above each sorted score: everything at or below is rejected
    n_b, n_s = len(bona), len(spoof)
    p_miss = np.concatenate([[0.0], np.cumsum(labels) / n_b])          # bona rejected
    p_fa = np.concatenate([[1.0], 1.0 - np.cumsum(1 - labels) / n_s])   # spoof still accepted
    thr = np.concatenate([[scores[0] - 1e-9], scores + 1e-9])
    return thr, p_miss, p_fa


def eer(bona: np.ndarray, spoof: np.ndarray) -> tuple[float, float]:
    """Equal error rate: the operating point where P_miss = P_fa.
    On a finite set the curves cross between two thresholds; we return the mean of
    the two rates at the threshold where |P_miss - P_fa| is smallest (the ASVspoof
    reference implementation does the same)."""
    thr, pm, pf = error_curves(bona, spoof)
    i = int(np.argmin(np.abs(pm - pf)))
    return float((pm[i] + pf[i]) / 2), float(thr[i])


def dcf_beta(c_miss=1.0, c_fa=10.0, pi_spoof=0.05) -> float:
    """ASVspoof 5 Track 1: β = (C_miss / C_fa) · (1 - π_spf) / π_spf.  Defaults give 1.9."""
    return c_miss / c_fa * (1 - pi_spoof) / pi_spoof


def min_dcf(bona, spoof, c_miss=1.0, c_fa=10.0, pi_spoof=0.05) -> float:
    """Normalised DCF(τ) = β P_miss(τ) + P_fa(τ), minimised over τ (ASVspoof 5 minDCF)."""
    _, pm, pf = error_curves(bona, spoof)
    beta = dcf_beta(c_miss, c_fa, pi_spoof)
    return float(np.min(beta * pm + pf) / min(beta, 1.0))


def act_dcf(bona, spoof, c_miss=1.0, c_fa=10.0, pi_spoof=0.05) -> float:
    """DCF at the Bayes threshold τ = -log β, meaningful only for calibrated LLR scores."""
    beta = dcf_beta(c_miss, c_fa, pi_spoof)
    tau = -np.log(beta)
    pm, pf = np.mean(bona < tau), np.mean(spoof >= tau)
    return float((beta * pm + pf) / min(beta, 1.0))


def cllr(bona, spoof) -> float:
    """Cost of log-likelihood ratios (bits). Scores must be natural-log LLRs.
    Cllr = 1/(2 ln2) [ mean log(1+e^{-s_bona}) + mean log(1+e^{s_spoof}) ]."""
    return float((np.mean(np.logaddexp(0, -bona)) + np.mean(np.logaddexp(0, spoof))) / (2 * np.log(2)))


def tdcf_constants(p_miss_asv: float, p_fa_asv: float, p_fa_spoof_asv: float,
                   pi_tar=0.9405, pi_non=0.0095, pi_spoof=0.05,
                   c_miss=1.0, c_fa=10.0, c_fa_spoof=10.0) -> tuple[float, float]:
    """ASVspoof 2019/2021 normalised min t-DCF (Kinnunen et al. 2020), with a FIXED ASV system:
        t-DCF(s) = C1 P_miss_cm(s) + C2 P_fa_cm(s),  normalised by t-DCF_default = min(C1, C2)
        C1 = π_tar (C_miss - C_miss P_miss_asv) - π_non C_fa P_fa_asv
        C2 = C_fa_spoof π_spoof (1 - P_miss_spoof_asv)
    where P_miss_spoof_asv = 1 - p_fa_spoof_asv is the ASV miss rate on spoofs."""
    C1 = pi_tar * (c_miss - c_miss * p_miss_asv) - pi_non * c_fa * p_fa_asv
    C2 = c_fa_spoof * pi_spoof * p_fa_spoof_asv
    return C1, C2


def min_tdcf(bona, spoof, C1: float, C2: float) -> float:
    _, pm, pf = error_curves(bona, spoof)
    return float(np.min(C1 * pm + C2 * pf) / min(C1, C2))


def gaussian_scores(n_b: int, n_s: int, d_prime: float, seed: int = 0):
    """Bona ~ N(d', 1), spoof ~ N(0, 1). Theoretical EER = Φ(-d'/2)."""
    r = np.random.default_rng(seed)
    return r.normal(d_prime, 1.0, n_b), r.normal(0.0, 1.0, n_s)
