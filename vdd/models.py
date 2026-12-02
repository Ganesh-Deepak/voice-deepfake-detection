"""Neural building blocks and whole-model shape arithmetic (Parts II-V).

Numpy forward passes with every shape asserted, plus closed-form parameter
counts that tests/test_vdd.py checks against the published configs.
Axis letters: B batch, T frames (or N samples), D/C channels, H heads, K frequency, L layers.
"""
from __future__ import annotations

import math
import numpy as np

# ------------------------------------------------------------ conv arithmetic

def conv_out_len(n: int, kernel: int, stride: int = 1, padding: int = 0, dilation: int = 1) -> int:
    """floor((n + 2p - d(k-1) - 1) / s) + 1  (PyTorch Conv1d/MaxPool1d)."""
    return (n + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def receptive_field(kernels, strides) -> tuple[int, int]:
    """Receptive field r and total stride j of a conv stack (no dilation):
        r_l = r_{l-1} + (k_l - 1) j_{l-1},  j_l = j_{l-1} s_l,  r_0 = j_0 = 1."""
    r, j = 1, 1
    for k, s in zip(kernels, strides):
        r += (k - 1) * j
        j *= s
    return r, j


W2V_KERNELS = (10, 3, 3, 3, 3, 2, 2)
W2V_STRIDES = (5, 2, 2, 2, 2, 2, 2)


def w2v_frames(n_samples: int) -> int:
    """Frames out of the wav2vec 2.0 / HuBERT / WavLM / XLS-R / MMS conv feature encoder."""
    n = n_samples
    for k, s in zip(W2V_KERNELS, W2V_STRIDES):
        n = conv_out_len(n, k, s)
    return n


def w2v_frame_lengths(n_samples: int) -> list[int]:
    out, n = [n_samples], n_samples
    for k, s in zip(W2V_KERNELS, W2V_STRIDES):
        n = conv_out_len(n, k, s)
        out.append(n)
    return out


# ------------------------------------------------------------ parameter counts

def linear_params(d_in: int, d_out: int, bias: bool = True) -> int:
    return d_in * d_out + (d_out if bias else 0)


def w2v_feature_encoder_params(conv_bias: bool, norm: str) -> int:
    """7 conv layers of 512 channels. norm='group': GroupNorm(512,512) on layer 0 only
    (wav2vec2-base). norm='layer': LayerNorm(512) after every layer (large / XLS-R)."""
    p, c_in = 0, 1
    for k in W2V_KERNELS:
        p += c_in * 512 * k + (512 if conv_bias else 0)
        c_in = 512
    p += 2 * 512 if norm == "group" else 7 * 2 * 512
    return p


def transformer_layer_params(d: int, d_ff: int) -> int:
    """Post- or pre-LN layer: 4 projections with bias + FFN with bias + 2 LayerNorms."""
    attn = 4 * linear_params(d, d)
    ffn = linear_params(d, d_ff) + linear_params(d_ff, d)
    return attn + ffn + 2 * 2 * d


def w2v_model_params(d: int, n_layers: int, d_ff: int, conv_bias: bool, norm: str,
                     pos_kernel: int = 128, pos_groups: int = 16) -> dict:
    """wav2vec 2.0-style encoder WITHOUT the pre-training heads (quantizer, final_proj).

    feature projection: LayerNorm(512) + Linear(512 -> d)
    conv positional embedding: Conv1d(d, d, k=128, groups=16) with weight norm
        (weight_g has shape (1,1,k) under dim=2) + bias
    encoder LayerNorm(d), n_layers transformer layers, masked-frame embedding (d,)."""
    fe = w2v_feature_encoder_params(conv_bias, norm)
    fp = 2 * 512 + linear_params(512, d)
    pos = d * (d // pos_groups) * pos_kernel + pos_kernel + d
    layers = n_layers * transformer_layer_params(d, d_ff)
    enc_ln = 2 * d
    mask_emb = d
    total = fe + fp + pos + layers + enc_ln + mask_emb
    return {"feature_encoder": fe, "feature_projection": fp, "pos_conv": pos,
            "layers": layers, "per_layer": transformer_layer_params(d, d_ff), "total": total}


def conformer_block_params(d: int, ff_mult: int = 4, conv_exp: int = 2, kernel: int = 31,
                           heads: int = 4, tcm: bool = False, qkv_bias: bool = False) -> dict:
    """Parameters of one block of the XLSR-Conformer / TCM code (lucidrains-style Conformer):
    FF1, FF2 : LN + Linear(d, 4d) + Linear(4d, d)
    MHSA     : LN + qkv Linear(d, 3d, bias=qkv_bias) + out Linear(d, d)
    conv     : LN + pw Conv1d(d, 2·e·d) + depthwise Conv1d(e·d, k, groups=e·d) + BN(e·d) + pw Conv1d(e·d, d)
    post LN
    TCM adds: ht_proj Linear(d/H -> d), LayerNorm(d/H), head-token embedding (H, d)."""
    ff = 2 * d + linear_params(d, ff_mult * d) + linear_params(ff_mult * d, d)
    attn = 2 * d + linear_params(d, 3 * d, qkv_bias) + linear_params(d, d)
    e = conv_exp * d
    conv = 2 * d + (d * 2 * e + 2 * e) + (e * kernel + e) + 2 * e + (e * d + d)
    post = 2 * d
    tcm_extra = 0
    if tcm:
        dh = d // heads
        tcm_extra = linear_params(dh, d) + 2 * dh + heads * d
    total = 2 * ff + attn + conv + post + tcm_extra
    return {"ff": ff, "attn": attn, "conv": conv, "tcm_extra": tcm_extra, "total": total}


def xlsr_conformer_backend_params(d=144, n_blocks=4, heads=4, tcm=False) -> int:
    """LL Linear(1024, d) + BN2d(1) + class token + n blocks + fc Linear(d, 2)."""
    blk = conformer_block_params(d, heads=heads, tcm=tcm)["total"]
    return linear_params(1024, d) + 2 + d + n_blocks * blk + linear_params(d, 2)


# ------------------------------------------------------------- AASIST shapes

def aasist_trace(n_samples: int = 64600, sinc_kernel: int = 129) -> list[tuple[str, tuple]]:
    """Shape trace of clovaai/aasist models/AASIST.py for batch 'B' (symbolic)."""
    out = []
    t = conv_out_len(n_samples, sinc_kernel)                       # sinc conv, no padding
    out.append(("sinc conv (70 filters)", ("B", 70, t)))
    f, t = 70 // 3, t // 3                                        # |x| then max_pool2d (3,3)
    out.append(("abs + maxpool2d(3,3)", ("B", 1, f, t)))
    chans = [32, 32, 64, 64, 64, 64]
    for i, c in enumerate(chans):
        t = t // 3                                                # MaxPool2d((1,3)) in each block
        out.append((f"residual block {i + 1}", ("B", c, f, t)))
    out.append(("spectral nodes: max over time", ("B", f, 64)))
    out.append(("temporal nodes: max over freq", ("B", t, 64)))
    nS, nT = int(f * 0.5), int(t * 0.7)
    out.append(("GAT-S + pool 0.5", ("B", nS, 64)))
    out.append(("GAT-T + pool 0.7", ("B", nT, 64)))
    out.append(("HS-GAL 1 (T+S+master)", ("B", nT + nS + 1, 32)))
    nS2, nT2 = int(nS * 0.5), int(nT * 0.5)
    out.append(("pool 0.5 each type", ("B", nT2 + nS2, 32)))
    out.append(("readout [Tmax,Tavg,Smax,Savg,master]", ("B", 160)))
    out.append(("Linear(160, 2)", ("B", 2)))
    return out


# --------------------------------------------------------------- numpy layers

def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Normalise over the LAST axis (channels of one frame)."""
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps)


def batch_norm_train(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """BatchNorm1d on (B, C, T): statistics over B and T, per channel."""
    mu = x.mean(axis=(0, 2), keepdims=True)
    var = x.var(axis=(0, 2), keepdims=True)
    return (x - mu) / np.sqrt(var + eps)


def mha(x: np.ndarray, Wq, Wk, Wv, Wo, H: int) -> tuple[np.ndarray, np.ndarray]:
    """Multi-head self-attention, no mask.  x (B, T, D) -> (B, T, D), weights (B, H, T, T)."""
    B, T, D = x.shape
    dh = D // H
    def split(z):                                                  # (B, T, D) -> (B, H, T, dh)
        return z.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
    q, k, v = split(x @ Wq), split(x @ Wk), split(x @ Wv)
    A = softmax(q @ k.transpose(0, 1, 3, 2) / math.sqrt(dh), axis=-1)   # (B, H, T, T)
    o = (A @ v).transpose(0, 2, 1, 3).reshape(B, T, D)             # (B, T, D)
    return o @ Wo, A


def tcm_attention(x: np.ndarray, Wqkv, Wo, W_ht, b_ht, ht_emb, H: int) -> np.ndarray:
    """Temporal-Channel Modeling attention (Truong et al. 2024, released code).
    x (B, N, D) with x[:, 0] the class token, N = T + 1.  Returns (B, N, D).
      head tokens: split channels into H groups, average over the N tokens,
      Linear(dh -> D), LayerNorm over dh-chunks, GELU, + learned (H, D) embedding."""
    B, N, D = x.shape
    dh = D // H
    xg = x.reshape(B, N, H, dh).transpose(0, 2, 1, 3)              # (B, H, N, dh)
    g = xg.mean(axis=2)                                            # (B, H, dh)  temporal average
    ht = g @ W_ht + b_ht                                           # (B, H, D)
    ht = layer_norm(ht.reshape(B, H, H, dh)).reshape(B, H, D)      # LN on each dh-chunk
    ht = 0.5 * ht * (1 + np.tanh(0.7978845608 * (ht + 0.044715 * ht ** 3)))   # GELU (tanh form)
    ht = ht + ht_emb[None]                                         # (B, H, D)
    z = np.concatenate([x, ht], axis=1)                            # (B, N + H, D)
    qkv = (z @ Wqkv).reshape(B, N + H, 3, H, dh).transpose(2, 0, 3, 1, 4)   # (3, B, H, N+H, dh)
    q, k, v = qkv
    A = softmax(q @ k.transpose(0, 1, 3, 2) / math.sqrt(dh))       # (B, H, N+H, N+H)
    o = (A @ v).transpose(0, 2, 1, 3).reshape(B, N + H, D) @ Wo    # (B, N+H, D)
    cls, frames, heads = o[:, :1], o[:, 1:N], o[:, N:]
    cls = cls + heads.mean(1, keepdims=True) + frames.mean(1, keepdims=True)   # CLS enrichment
    return np.concatenate([cls, frames], axis=1)                   # (B, N, D)


def mhfa(hidden: np.ndarray, wk: np.ndarray, wv: np.ndarray, Sk: np.ndarray, Sv: np.ndarray,
         Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Multi-head factorized attentive pooling (Peng et al. 2022).
      hidden (L, B, T, F) SSL layer outputs; wk, wv (L,) layer weights (softmax-normalised here);
      Sk, Sv (F, D) compressions; Q (D, H) learned queries.
      K = (Σ_l wk_l Z_l) Sk  (B, T, D);  V = (Σ_l wv_l Z_l) Sv  (B, T, D)
      A = softmax_T(K Q)     (B, T, H);  c_h = Σ_t A[t, h] V_t  -> c (B, H·D)"""
    L, B, T, F = hidden.shape
    ak, av = softmax(wk), softmax(wv)                              # (L,)
    K = np.einsum("l,lbtf->btf", ak, hidden) @ Sk                  # (B, T, D)
    V = np.einsum("l,lbtf->btf", av, hidden) @ Sv                  # (B, T, D)
    A = softmax(K @ Q, axis=1)                                     # (B, T, H), sums to 1 over T
    C = np.einsum("bth,btd->bhd", A, V)                            # (B, H, D)
    return C.reshape(B, -1), A                                     # (B, H·D)


def attentive_stats_pool(x: np.ndarray, W: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Attentive statistics pooling: e_t = vᵀ tanh(W x_t); α = softmax_T(e);
    μ = Σ α_t x_t; σ = sqrt(Σ α_t x_t² - μ²).   x (B, T, D) -> (B, 2D)"""
    e = np.tanh(x @ W) @ v                                         # (B, T)
    a = softmax(e, axis=1)[..., None]                              # (B, T, 1)
    mu = (a * x).sum(1)                                            # (B, D)
    sd = np.sqrt(np.maximum((a * x * x).sum(1) - mu ** 2, 1e-9))   # (B, D)
    return np.concatenate([mu, sd], axis=1)


def max_feature_map(x: np.ndarray, axis: int = 1) -> np.ndarray:
    """LCNN's MFM: split channels in half, keep the elementwise max.  (B, 2C, ...) -> (B, C, ...)"""
    a, b = np.split(x, 2, axis=axis)
    return np.maximum(a, b)


def sinc_bandpass(f1: float, f2: float, kernel: int, fs: float) -> np.ndarray:
    """SincNet / AASIST band-pass: g[n] = 2 f2 sinc(2 f2 n) - 2 f1 sinc(2 f1 n), Hamming windowed.
    Frequencies in Hz, n centred.  -> (kernel,)"""
    n = (np.arange(kernel) - (kernel - 1) / 2) / fs                 # seconds
    g = 2 * f2 * np.sinc(2 * f2 * n) - 2 * f1 * np.sinc(2 * f1 * n)
    return g * np.hamming(kernel) / fs


def focal_loss(p_true: np.ndarray, gamma: float = 2.0, alpha: float = 1.0) -> np.ndarray:
    """FL = -α (1 - p)^γ log p, p the predicted probability of the true class."""
    return -alpha * (1 - p_true) ** gamma * np.log(p_true)


def weighted_ce(logits: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """PyTorch CrossEntropyLoss(weight=w), reduction='mean' = Σ w_y·nll / Σ w_y.
    logits (B, 2), y (B,) ints."""
    logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    nll = -logp[np.arange(len(y)), y]
    return float((w[y] * nll).sum() / w[y].sum())


def mamba_block_params(d: int, expand: int = 2, d_state: int = 16, d_conv: int = 4) -> dict:
    """Mamba (S6) block as in the reference implementation (in/out projections without bias,
    causal depthwise conv with bias, dt_rank = ceil(d/16)):
      in_proj  d -> 2·E·d        (x branch and gate z)
      conv1d   depthwise, kernel d_conv, on E·d channels
      x_proj   E·d -> dt_rank + 2·d_state   (Δ low-rank, B_t, C_t)
      dt_proj  dt_rank -> E·d (+ bias)
      A_log    (E·d, d_state), D (E·d,)
      out_proj E·d -> d"""
    ed = expand * d
    r = math.ceil(d / 16)
    parts = {"in_proj": d * 2 * ed, "conv": ed * d_conv + ed, "x_proj": ed * (r + 2 * d_state),
             "dt_proj": r * ed + ed, "A_log": ed * d_state, "D": ed, "out_proj": ed * d}
    parts["total"] = sum(parts.values())
    parts["dt_rank"] = r
    return parts
