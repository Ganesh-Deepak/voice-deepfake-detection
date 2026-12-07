"""State space models with every state tensor explicit (Ch 20-21).

Nothing here hides state: each recurrent function returns the full stack of
hidden states so a test can compare the recurrent form with the parallel
(matrix) form element by element.

Shapes, single sequence (add a leading B for batches):
    x      (T, D)        input sequence, D channels
    h_t    (D, N)        Mamba state: N = d_state numbers per channel
    S_t    (dk, dv)      Mamba-2 / DeltaNet state matrix per head
"""
from __future__ import annotations

import numpy as np


# ------------------------------------------------------------ discretization

def zoh(A: np.ndarray, B: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Zero-order hold for h' = A h + B u:  Ā = exp(ΔA),  B̄ = A⁻¹(exp(ΔA) - I) B.
    A (N, N) diagonal here (passed as a vector of its diagonal, shape (N,)), B (N,)."""
    Ab = np.exp(dt * A)
    Bb = (Ab - 1.0) / A * B
    return Ab, Bb


def lti_recurrent(Ab, Bb, C, u):
    """h_t = Ā h_{t-1} + B̄ u_t,  y_t = C h_t   (diagonal Ā).  u (T,) -> y (T,), states (T, N)."""
    N, T = len(Ab), len(u)
    h = np.zeros(N)
    hs, ys = np.zeros((T, N)), np.zeros(T)
    for t in range(T):
        h = Ab * h + Bb * u[t]
        hs[t] = h
        ys[t] = C @ h
    return ys, hs


def lti_kernel(Ab, Bb, C, T):
    """The same LTI system as a convolution: K[l] = C Ā^l B̄,  y = K * u (causal).  -> (T,)"""
    return np.array([C @ (Ab ** l * Bb) for l in range(T)])


# ------------------------------------------------------------- Mamba (S6)

def selective_scan(x, delta, A, Bs, Cs, Dskip):
    """Mamba's selective SSM, one sequence, explicit state.
        x      (T, D)   input after the in-projection, conv and SiLU
        delta  (T, D)   per-token, per-channel step size (softplus output, > 0)
        A      (D, N)   negative real (A = -exp(A_log))
        Bs, Cs (T, N)   per-token input / output projections (shared across channels)
        Dskip  (D,)     skip connection
    h_t[d, n] = exp(Δ_t[d] A[d, n]) h_{t-1}[d, n] + Δ_t[d] B_t[n] x_t[d]
    y_t[d]    = Σ_n C_t[n] h_t[d, n] + D[d] x_t[d]
    Returns y (T, D) and states (T, D, N)."""
    T, D = x.shape
    N = A.shape[1]
    h = np.zeros((D, N))
    hs = np.zeros((T, D, N))
    y = np.zeros((T, D))
    for t in range(T):
        Abar = np.exp(delta[t][:, None] * A)                       # (D, N)
        Bbar_x = delta[t][:, None] * Bs[t][None, :] * x[t][:, None]  # (D, N)  (simplified ZOH: B̄ ≈ ΔB)
        h = Abar * h + Bbar_x
        hs[t] = h
        y[t] = h @ Cs[t] + Dskip * x[t]
    return y, hs


# ---------------------------------------------------- Mamba-2 (SSD), one head

def ssd_recurrent(q, k, v, alpha):
    """S_t = α_t S_{t-1} + k_t v_tᵀ,   y_t = S_tᵀ q_t.
    q, k (T, dk)  v (T, dv)  alpha (T,) in (0, 1).  -> y (T, dv), states (T, dk, dv)."""
    T, dk = k.shape
    dv = v.shape[1]
    S = np.zeros((dk, dv))
    Ss, y = np.zeros((T, dk, dv)), np.zeros((T, dv))
    for t in range(T):
        S = alpha[t] * S + np.outer(k[t], v[t])
        Ss[t] = S
        y[t] = q[t] @ S
    return y, Ss


def ssd_matrix(q, k, v, alpha):
    """The same map as one masked matrix product: y = (L ∘ (Q Kᵀ)) V with
    L[t, s] = Π_{r=s+1..t} α_r for s <= t, else 0 (1-semiseparable mask)."""
    T = len(alpha)
    logc = np.concatenate([[0.0], np.cumsum(np.log(alpha))])      # (T+1,)
    L = np.exp(logc[1:, None] - logc[None, 1:])                   # (T, T): Π_{r=s+1}^{t} α_r
    L = np.tril(L)
    return (L * (q @ k.T)) @ v


# ------------------------------------------------------------------ Hydra

def semiseparable_matrix(q, k, alpha):
    """M[t, s] = (Π_{r=s+1..t} α_r) q_t·k_s for s <= t (causal SSD mixer).  (T, T)"""
    T = len(alpha)
    logc = np.concatenate([[0.0], np.cumsum(np.log(alpha))])
    L = np.tril(np.exp(logc[1:, None] - logc[None, 1:]))
    return L * (q @ k.T)


def hydra_matrix(q, k, alpha_f, alpha_b, delta):
    """Quasiseparable mixer of Hydra (Hwang et al. 2024):
        QS(X) = shift(SS(X)) + flip(shift(SS(flip(X)))) + D X
    As a (T, T) matrix: strictly-lower part from the forward SS, strictly-upper part
    from the backward SS, and a FREE diagonal D (one δ per position).  Returns M (T, T)."""
    T = len(alpha_f)
    Mf = semiseparable_matrix(q, k, alpha_f)                       # lower triangular incl. diagonal
    Mb = semiseparable_matrix(q[::-1], k[::-1], alpha_b)[::-1, ::-1]   # upper triangular incl. diag
    lower = np.tril(Mf, -1)                                        # shift(): drop the diagonal
    upper = np.triu(Mb, 1)
    return lower + upper + np.diag(delta)


def hydra_apply(q, k, v, alpha_f, alpha_b, delta):
    """Compute QS(X) with two shifted scans and a diagonal, never forming the matrix.  -> (T, dv)"""
    yf, _ = ssd_recurrent(q, k, v, alpha_f)                        # forward: includes s = t
    # shift(): output at t uses states up to t-1  => drop the k_t v_t term
    shift_f = np.vstack([np.zeros((1, v.shape[1])),
                         np.array([q[t] @ _state_upto(k, v, alpha_f, t - 1, alpha_f[t])
                                   for t in range(1, len(alpha_f))])])
    qr, kr, vr = q[::-1], k[::-1], v[::-1]
    shift_b_r = np.vstack([np.zeros((1, v.shape[1])),
                           np.array([qr[t] @ _state_upto(kr, vr, alpha_b, t - 1, alpha_b[t])
                                     for t in range(1, len(alpha_b))])])
    return shift_f + shift_b_r[::-1] + delta[:, None] * v


def _state_upto(k, v, alpha, s_end, alpha_next):
    """α_{s_end+1} · S_{s_end}: the state carried into step s_end+1 before its own write."""
    S = np.zeros((k.shape[1], v.shape[1]))
    for s in range(s_end + 1):
        S = alpha[s] * S + np.outer(k[s], v[s])
    return alpha_next * S


def add_bidirectional_matrix(q, k, alpha_f, alpha_b):
    """The 'add two SSMs' heuristic: SS(X) + flip(SS(flip(X))). The diagonal q_t·k_t is
    counted TWICE and is tied to q, k, not free.  (T, T)"""
    Mf = semiseparable_matrix(q, k, alpha_f)
    Mb = semiseparable_matrix(q[::-1], k[::-1], alpha_b)[::-1, ::-1]
    return Mf + Mb


# ------------------------------------------------------------ Gated DeltaNet

def gated_delta_recurrent(q, k, v, alpha, beta):
    """S_t = α_t (I - β_t k_t k_tᵀ) S_{t-1} + β_t k_t v_tᵀ,  y_t = S_tᵀ q_t.
    State convention (dk, dv); k_t is L2-normalised.  -> y (T, dv), states (T, dk, dv)."""
    T, dk = k.shape
    dv = v.shape[1]
    S = np.zeros((dk, dv))
    Ss, y = np.zeros((T, dk, dv)), np.zeros((T, dv))
    I = np.eye(dk)
    for t in range(T):
        kt = k[t] / np.linalg.norm(k[t])
        S = alpha[t] * (I - beta[t] * np.outer(kt, kt)) @ S + beta[t] * np.outer(kt, v[t])
        Ss[t] = S
        y[t] = q[t] @ S
    return y, Ss


def ssm_state_bytes(d_inner: int, d_state: int, bytes_per: int = 4) -> int:
    """Recurrent inference memory of one Mamba layer: h (d_inner, d_state), independent of T."""
    return d_inner * d_state * bytes_per


# ------------------------------------------------ Ch 24: streaming, one frame at a time

def mamba_stream_step(h: np.ndarray, x_t: np.ndarray, delta_t: np.ndarray, A: np.ndarray,
                      B_t: np.ndarray, C_t: np.ndarray, Dskip: np.ndarray):
    """One causal Mamba step with the state passed in and out explicitly.
    h (D, N) previous state, x_t (D,), delta_t (D,), A (D, N), B_t, C_t (N,).
    Returns (y_t (D,), h_new (D, N)). Memory is O(D·N) whatever the call length."""
    h_new = np.exp(delta_t[:, None] * A) * h + delta_t[:, None] * B_t[None, :] * x_t[:, None]
    return h_new @ C_t + Dskip * x_t, h_new
