"""Three 2024-2026 back ends as NumPy forward passes, transcribed from the authors' released code
(Ch 25). Inference mode only: BatchNorm uses running statistics, passed in explicitly.

    SLS        Zhang et al., ACM MM 2024     github.com/QiShanZhang/SLSforADD  (model.py)
    Nes2Net-X  Liu et al., arXiv:2504.05657  github.com/Liu-Tianchi/Nes2Net    (models/WavLM_Nes2Net_X.py)
    Pellav3    HF SpeechAntiSpoofingBenchmarks/Pellav3                       (_net.py, MIT)

Shape letters: B batch, L layers, T frames, D feature width, C channels.
Conv1d tensors are channels-first (B, C, T), as in PyTorch.
"""
from __future__ import annotations

import numpy as np

from .models import linear_params


# ---------------------------------------------------------------- shared primitives

def bn_eval(x: np.ndarray, gamma, beta, mean, var, axis: int = 1, eps: float = 1e-5) -> np.ndarray:
    """BatchNorm in inference mode: an affine map per channel with FROZEN statistics.
    (Training-mode BN depends on the batch - Ch 10 - and is not what a deployed model runs.)"""
    shp = [1] * x.ndim
    shp[axis] = -1
    r = lambda a: np.asarray(a, float).reshape(shp)
    return r(gamma) * (x - r(mean)) / np.sqrt(r(var) + eps) + r(beta)


def bn_identity(C: int):
    """Freshly initialised BN statistics: gamma 1, beta 0, mean 0, var 1."""
    return np.ones(C), np.zeros(C), np.zeros(C), np.ones(C)


def conv1d(x: np.ndarray, W: np.ndarray, b=None, dilation: int = 1, padding: int = 0) -> np.ndarray:
    """PyTorch Conv1d (no groups). x (B, Cin, T), W (Cout, Cin, k) -> (B, Cout, T_out)."""
    B, Cin, T = x.shape
    Cout, _, k = W.shape
    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding)))
    T_out = T + 2 * padding - dilation * (k - 1)
    y = np.zeros((B, Cout, T_out))
    for j in range(k):                                   # sum over taps: one matmul per tap
        y += np.einsum("oc,bct->bot", W[:, :, j], xp[:, :, j * dilation: j * dilation + T_out])
    return y + (0 if b is None else b[None, :, None])


def relu(x):
    return np.maximum(x, 0.0)


def selu(x):
    a, s = 1.6732632423543772, 1.0507009873554805
    return s * np.where(x > 0, x, a * (np.exp(np.minimum(x, 0)) - 1))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def log_softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis, keepdims=True))


def layer_norm_last(x, g=None, b=None, eps=1e-5):
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps)
    return y * (1 if g is None else g) + (0 if b is None else b)


# ---------------------------------------------------------------- SLS (sensitive layer selection)

def sls_init(r, L: int = 24, D: int = 1024, T: int = 201) -> dict:
    """Random weights with the released shapes. fc1's input size is (T//3)·(D//3) = 67·341 = 22,847
    for T = 201, so the model only accepts 4-second (64,600-sample) crops."""
    n = (T // 3) * (D // 3)
    s = lambda *shape: r.normal(0, 0.02, shape)
    return {"fc0_W": s(D, 1), "fc0_b": np.zeros(1), "bn": (1.0, 0.0, 0.0, 1.0),
            "fc1_W": s(n, 1024), "fc1_b": np.zeros(1024), "fc3_W": s(1024, 2), "fc3_b": np.zeros(2)}


def sls_forward(hidden: np.ndarray, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """hidden (L, B, T, D): the 24 transformer-layer outputs of XLS-R (not the CNN features).
        1. pooled per layer:  mean over T                   (B, L, D)
        2. layer gate:        sigmoid(Linear(D, 1))         (B, L, 1)   one gate per layer AND clip
        3. gated sum:         Σ_l gate_l · hidden_l          (B, T, D)   gates are NOT normalised
        4. BN2d(1), SELU, max-pool 3×3 on the (T, D) "image" (B, 67, 341)
        5. flatten -> Linear(22847, 1024) -> SELU -> Linear(1024, 2) -> SELU -> log-softmax  (B, 2)
    Returns (log-probabilities (B, 2), gates (B, L))."""
    L, B, T, D = hidden.shape
    h = hidden.transpose(1, 0, 2, 3)                                  # (B, L, T, D)
    pooled = h.mean(2)                                                # (B, L, D)
    gate = sigmoid(pooled @ p["fc0_W"] + p["fc0_b"])[..., 0]          # (B, L)
    x = (h * gate[:, :, None, None]).sum(1)                           # (B, T, D)
    g, be, m, v = p["bn"]
    x = selu(g * (x - m) / np.sqrt(v + 1e-5) + be)
    T3, D3 = T // 3, D // 3
    x = x[:, :T3 * 3, :D3 * 3].reshape(B, T3, 3, D3, 3).max((2, 4))   # (B, 67, 341)
    x = selu(x.reshape(B, -1) @ p["fc1_W"] + p["fc1_b"])              # (B, 1024)
    x = selu(x @ p["fc3_W"] + p["fc3_b"])                             # (B, 2)  SELU on logits, as released
    return log_softmax(x, -1), gate


def sls_params(D: int = 1024, T: int = 201) -> dict:
    n = (T // 3) * (D // 3)
    parts = {"fc0": linear_params(D, 1), "bn2d": 2, "fc1": linear_params(n, 1024), "fc3": linear_params(1024, 2)}
    parts["total"] = sum(parts.values())
    return parts


# ---------------------------------------------------------------- Nes2Net-X

def se_module(x: np.ndarray, W1, b1, W2, b2) -> np.ndarray:
    """Squeeze-excitation: x (B, C, T) * sigmoid(W2 relu(W1 mean_T(x))).  W1 (C/r, C), W2 (C, C/r)."""
    s = x.mean(2)                                                     # (B, C)
    s = sigmoid(relu(s @ W1.T + b1) @ W2.T + b2)                      # (B, C)
    return x * s[:, :, None]


def bottle2neck_x_init(r, C: int = 128, scale: int = 8, k: int = 3, se_ratio: int = 1) -> dict:
    w = C // scale
    s = lambda *shape: r.normal(0, 0.05, shape)
    return {"conv1": (s(w * scale, C, 1), np.zeros(w * scale)), "bn1": bn_identity(w * scale),
            "convs": [(s(w, w, k), np.zeros(w)) for _ in range(scale - 1)],
            "bns": [bn_identity(w) for _ in range(scale - 1)],
            "ws": [np.full(i + 2, 1 / (i + 2)) for i in range(scale - 1)],   # init 1/(i+2), learned
            "conv3": (s(C, w * scale, 1), np.zeros(C)), "bn3": bn_identity(C),
            "se": (s(C // se_ratio, C), np.zeros(C // se_ratio), s(C, C // se_ratio), np.zeros(C)),
            "scale": scale, "width": w}


def bottle2neck_x(x: np.ndarray, p: dict, dilation: int = 1) -> np.ndarray:
    """The Nes2Net-X inner block, x (B, C, T) -> (B, C, T). Inside a block of `scale` splits of
    `width` channels: split s = 0..scale-2 sees a STACK of (s + 2) time-aligned tensors (the last
    split plus splits 0..s), each passed through the same 3×1 conv; the stack is then reduced by a
    learned weighted sum (weights initialised to 1/(s+2)). Released order: conv -> ReLU -> BN."""
    residual = x
    W, b = p["conv1"]
    out = bn_eval(relu(conv1d(x, W, b)), *p["bn1"])                   # (B, C, T)
    w, n = p["width"], p["scale"] - 1
    spx = [out[:, i * w:(i + 1) * w] for i in range(p["scale"])]      # scale × (B, w, T)
    stack = [spx[n]]                                                  # list = the trailing axis
    outs = []
    pad = dilation                                                    # floor(3/2)·d keeps T
    for i in range(n):
        stack = stack + [spx[i]]                                      # i + 2 tensors
        Wc, bc = p["convs"][i]
        stack = [bn_eval(relu(conv1d(s_, Wc, bc, dilation, pad)), *p["bns"][i]) for s_ in stack]
        outs.append(sum(wt * s_ for wt, s_ in zip(p["ws"][i], stack)))   # (B, w, T)
    out = np.concatenate(outs + [spx[n]], 1)                          # (B, C, T)
    W3, b3 = p["conv3"]
    out = bn_eval(relu(conv1d(out, W3, b3)), *p["bn3"])
    return se_module(out, *p["se"]) + residual


def nes2net_init(r, D: int = 1024, nest: int = 8, scale: int = 8, se_ratio: int = 1) -> dict:
    C = D // nest
    return {"blocks": [bottle2neck_x_init(r, C, scale, 3, se_ratio) for _ in range(nest - 1)],
            "bns": [bn_identity(C) for _ in range(nest - 1)], "bn": bn_identity(D),
            "fc": (r.normal(0, 0.02, (D, 1)), np.zeros(1)), "C": C, "nest": nest}


def nes2net_forward(x: np.ndarray, p: dict, dilation: int = 1) -> np.ndarray:
    """Nested Res2Net back end, x (B, T, D) -> score (B,). There is no Linear(1024 -> 128) first:
    the D = 1024 channels are split into `nest` = 8 groups of C = 128 and processed as a Res2Net
    whose every branch is itself a Res2Net-style block (the 'nesting').
        split j=0..6: sp = (sp + spx[j]) -> block_j -> ReLU -> BN, collected
        concat(7 outputs, last split untouched) (B, 1024, T) -> BN -> ReLU -> mean over T -> Linear(1024, 1)"""
    x = x.transpose(0, 2, 1)                                          # (B, D, T)
    C = p["C"]
    spx = [x[:, j * C:(j + 1) * C] for j in range(p["nest"])]
    outs, sp = [], None
    for j in range(p["nest"] - 1):
        sp = spx[j] if j == 0 else sp + spx[j]
        sp = bn_eval(relu(bottle2neck_x(sp, p["blocks"][j], dilation)), *p["bns"][j])
        outs.append(sp)
    out = relu(bn_eval(np.concatenate(outs + [spx[-1]], 1), *p["bn"]))   # (B, D, T)
    W, b = p["fc"]
    return (out.mean(2) @ W + b)[:, 0]


def nes2net_params(D: int = 1024, nest: int = 8, scale: int = 8, se_ratio: int = 1, k: int = 3) -> dict:
    C = D // nest
    w = C // scale
    block = ((C * w * scale + w * scale) + 2 * w * scale                     # conv1 + bn1
             + (scale - 1) * ((w * w * k + w) + 2 * w)                       # 3×1 convs + bn2d
             + sum(i + 2 for i in range(scale - 1))                          # weighted-sum vectors
             + (w * scale * C + C) + 2 * C                                   # conv3 + bn3
             + (C * (C // se_ratio) + C // se_ratio) + ((C // se_ratio) * C + C))   # SE
    parts = {"per_block": block, "blocks": (nest - 1) * block, "inner_bns": (nest - 1) * 2 * C,
             "final_bn": 2 * D, "fc": linear_params(D, 1)}
    parts["total"] = parts["blocks"] + parts["inner_bns"] + parts["final_bn"] + parts["fc"]
    return parts


# ---------------------------------------------------------------- Pellav3 dual view

def res2block_ln_init(r, c: int = 256, scale: int = 4, k: int = 3) -> dict:
    w = c // scale
    return {"convs": [(r.normal(0, 0.05, (w, w, k)), np.zeros(w)) for _ in range(scale - 1)],
            "ln": (np.ones(c), np.zeros(c)), "scale": scale}


def res2block_ln(x: np.ndarray, m: np.ndarray, p: dict, d: int) -> np.ndarray:
    """Pellav3's Res2Block: x (B, c, T), m (B, 1, T) frame mask (1 = real frame, 0 = padding).
    Split into `scale` groups; group 0 passes through; group i gets ReLU(conv_i(x_i + y_{i-1}))·m.
    Concat -> LayerNorm over channels -> + x -> ·m. LayerNorm, not BatchNorm, and no SE."""
    s = p["scale"]
    w = x.shape[1] // s
    xs = [x[:, i * w:(i + 1) * w] for i in range(s)]
    out, y = [xs[0]], None
    for i in range(1, s):
        W, b = p["convs"][i - 1]
        inp = xs[i] if y is None else xs[i] + y
        y = relu(conv1d(inp, W, b, d, d * (W.shape[2] - 1) // 2)) * m
        out.append(y)
    z = np.concatenate(out, 1).transpose(0, 2, 1)                     # (B, T, c)
    g, b = p["ln"]
    return (layer_norm_last(z, g, b).transpose(0, 2, 1) + x) * m


def layer_mix(hs: np.ndarray, logits: np.ndarray) -> np.ndarray:
    """softmax-weighted sum of hidden states. hs (L, B, T, D), logits (L,) -> (B, T, D)."""
    w = np.exp(logits - logits.max()); w = w / w.sum()
    return np.tensordot(w, hs, axes=(0, 0))


def pellav3_head_init(r, Dx: int = 1280, Dw: int = 1024, Lx: int = 49, Lw: int = 25, c: int = 256) -> dict:
    s = lambda *shape: r.normal(0, 0.02, shape)
    return {"wx": np.zeros(Lx), "ww": np.zeros(Lw),                   # zero init = uniform average
            "x_proj": (s(Dx, c), np.zeros(c)), "w_proj": (s(Dw, c), np.zeros(c)),
            "x_blocks": [res2block_ln_init(r, c), res2block_ln_init(r, c)],
            "w_blocks": [res2block_ln_init(r, c), res2block_ln_init(r, c)],
            "f_blocks": [res2block_ln_init(r, 2 * c), res2block_ln_init(r, 2 * c)],
            "att": (s(2 * c, 128), np.zeros(128), s(128, 1), np.zeros(1)),
            "head": (s(4 * c, 1), np.zeros(1))}


def pellav3_head(hx: np.ndarray, hw: np.ndarray, mw: np.ndarray, p: dict) -> np.ndarray:
    """Dual-view back end. hx (49, B, Fx, 1280) XLS-R 1B states, hw (25, B, Fw, 1024) w2v-BERT 2.0
    states, mw (B, Fw) w2v-BERT frame mask. Returns logit(fake) (B,) (the Arena reports -logit).
        each view: softmax layer mix -> Linear(., 256) -> 2 Res2Blocks (dilation 2, 3)
        align:     truncate both to F = min(Fx, Fw) frames (no interpolation)
        fuse:      concat -> (B, 512, F) -> 2 shared Res2Blocks (dilation 2, 3)
        pool:      a = softmax_T(Linear(128,1)(tanh(Linear(512,128)(z)))), masked
                   [Σ a z, sqrt(Σ a z² - (Σ a z)²)] (B, 1024) -> Linear(1024, 1)"""
    zx = layer_mix(hx, p["wx"]) @ p["x_proj"][0] + p["x_proj"][1]     # (B, Fx, 256)
    zw = layer_mix(hw, p["ww"]) @ p["w_proj"][0] + p["w_proj"][1]     # (B, Fw, 256)
    zx, zw = zx.transpose(0, 2, 1), zw.transpose(0, 2, 1)             # (B, 256, F*)
    ones = np.ones((zx.shape[0], 1, zx.shape[2]))
    for blk, d in zip(p["x_blocks"], (2, 3)):
        zx = res2block_ln(zx, ones, blk, d)                           # XLS-R branch: all-ones mask
    mwc = mw[:, None, :].astype(float)
    for blk, d in zip(p["w_blocks"], (2, 3)):
        zw = res2block_ln(zw, mwc, blk, d)
    F = min(zx.shape[2], zw.shape[2])
    z, m = np.concatenate([zx[:, :, :F], zw[:, :, :F]], 1), mwc[:, :, :F]   # (B, 512, F)
    for blk, d in zip(p["f_blocks"], (2, 3)):
        z = res2block_ln(z, m, blk, d)
    z = z.transpose(0, 2, 1)                                          # (B, F, 512)
    W1, b1, W2, b2 = p["att"]
    e = (np.tanh(z @ W1 + b1) @ W2 + b2)[..., 0]                      # (B, F)
    e = np.where(m[:, 0] == 0, -np.inf, e)
    a = np.exp(e - e.max(1, keepdims=True)); a = a / a.sum(1, keepdims=True)
    mu = (a[..., None] * z).sum(1)
    var = (a[..., None] * z ** 2).sum(1) - mu ** 2
    Wh, bh = p["head"]
    return (np.concatenate([mu, np.sqrt(np.maximum(var, 1e-6))], 1) @ Wh + bh)[:, 0]


def pellav3_backend_params(Dx: int = 1280, Dw: int = 1024, Lx: int = 49, Lw: int = 25, c: int = 256) -> dict:
    def r2(ch, scale=4, k=3):
        w = ch // scale
        return (scale - 1) * (w * w * k + w) + 2 * ch
    parts = {"layer_weights": Lx + Lw, "x_proj": linear_params(Dx, c), "w_proj": linear_params(Dw, c),
             "branch_blocks": 4 * r2(c), "shared_blocks": 2 * r2(2 * c),
             "attention": linear_params(2 * c, 128) + linear_params(128, 1), "head": linear_params(4 * c, 1)}
    parts["total"] = sum(parts.values())
    return parts
