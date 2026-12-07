"""Signal processing from first principles (Part 0 of the course).

Pure numpy. Every function states its input and output shapes. Axis names:
    N  samples           T  frames            K  frequency bins (n_fft//2 + 1)
    M  mel / linear filters                   Q  cepstral coefficients
These are the reference implementations the chapters' numbers come from;
tests/test_vdd.py asserts every quoted value.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------- Ch 0: sampling

def sample_sine(f_hz: float, fs: float, n: int, phase: float = 0.0, amp: float = 1.0) -> np.ndarray:
    """x[n] = amp * cos(2π f n / fs + phase).   (n,)"""
    t = np.arange(n) / fs                                   # (n,) seconds
    return amp * np.cos(2 * np.pi * f_hz * t + phase)


def alias_frequency(f_hz: float, fs: float) -> float:
    """The frequency in [0, fs/2] a real sinusoid at f_hz is indistinguishable from after sampling.

    Fold f into [0, fs): r = f mod fs. Then a real cosine at r equals one at fs - r,
    so the apparent frequency is min(r, fs - r)."""
    r = np.mod(f_hz, fs)
    return float(min(r, fs - r))


def quantize(x: np.ndarray, bits: int) -> np.ndarray:
    """Uniform mid-tread quantizer for x in [-1, 1): round to the int grid, clip, scale back.  (N,) -> (N,)"""
    q = 2.0 ** (bits - 1)                                   # e.g. 32768 for 16-bit
    ints = np.clip(np.round(x * q), -q, q - 1)              # integer codes
    return ints / q


def sqnr_db(x: np.ndarray, xq: np.ndarray) -> float:
    """Signal-to-quantization-noise ratio in dB: 10 log10(P_signal / P_error)."""
    err = x - xq
    return float(10 * np.log10(np.mean(x ** 2) / np.mean(err ** 2)))


def sqnr_theory_db(bits: int) -> float:
    """Full-scale sine through a b-bit uniform quantizer: 6.02 b + 1.76 dB.

    Derivation: step Δ = 2/2^b, error ~ U(-Δ/2, Δ/2) so P_e = Δ²/12; P_s = A²/2 with A = 1.
    SQNR = (1/2) / (Δ²/12) = 6 / Δ² = 1.5 * 4^b  ->  10log10(1.5) + b·20log10(2)."""
    return float(10 * np.log10(1.5) + bits * 20 * np.log10(2))


def db(power_ratio: float) -> float:
    return float(10 * np.log10(power_ratio))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2)))


def int16_to_float(x_int: np.ndarray) -> np.ndarray:
    """PCM int16 -> float32 in [-1, 1).   (N,) int16 -> (N,) float32"""
    return x_int.astype(np.float32) / 32768.0


def mu_law_encode(x: np.ndarray, mu: int = 255) -> np.ndarray:
    """G.711 / WaveNet companding: F(x) = sign(x) ln(1 + mu|x|) / ln(1 + mu), then 8-bit codes. (N,) -> (N,) ints"""
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    return np.round((y + 1) / 2 * mu).astype(np.int64)     # 0..255


def mu_law_decode(c: np.ndarray, mu: int = 255) -> np.ndarray:
    y = 2 * (c.astype(np.float64) / mu) - 1
    return np.sign(y) * ((1 + mu) ** np.abs(y) - 1) / mu


# ------------------------------------------------------------- Ch 2: filters

def convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Full linear convolution y[n] = Σ_k h[k] x[n-k], written as loops on purpose.  (N,), (L,) -> (N+L-1,)"""
    N, L = len(x), len(h)
    y = np.zeros(N + L - 1)
    for n in range(N + L - 1):
        for k in range(L):
            if 0 <= n - k < N:
                y[n] += h[k] * x[n - k]
    return y


def freq_response(b: np.ndarray, a: np.ndarray | None, w: np.ndarray) -> np.ndarray:
    """H(e^{jω}) = Σ b_k e^{-jωk} / Σ a_k e^{-jωk}.   w: (W,) rad/sample -> (W,) complex"""
    a = np.array([1.0]) if a is None else a
    zb = np.exp(-1j * np.outer(w, np.arange(len(b))))      # (W, len(b))
    za = np.exp(-1j * np.outer(w, np.arange(len(a))))      # (W, len(a))
    return (zb @ b) / (za @ a)


def preemphasis(x: np.ndarray, alpha: float = 0.97) -> np.ndarray:
    """y[n] = x[n] - α x[n-1]   (first sample passed through).  (N,) -> (N,)"""
    return np.concatenate([x[:1], x[1:] - alpha * x[:-1]])


def iir_filter(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Direct form I: a0 y[n] = Σ b_k x[n-k] - Σ_{k>=1} a_k y[n-k].  (N,) -> (N,)"""
    y = np.zeros(len(x))
    for n in range(len(x)):
        acc = sum(b[k] * x[n - k] for k in range(len(b)) if n - k >= 0)
        acc -= sum(a[k] * y[n - k] for k in range(1, len(a)) if n - k >= 0)
        y[n] = acc / a[0]
    return y


# ----------------------------------------------------------------- Ch 3: DFT

def dft_matrix(N: int) -> np.ndarray:
    """W[k, n] = exp(-2πj k n / N).   (N, N) complex.  X = W @ x."""
    n = np.arange(N)
    return np.exp(-2j * np.pi * np.outer(n, n) / N)


def dft(x: np.ndarray) -> np.ndarray:
    """O(N²) DFT by the definition.  (N,) -> (N,) complex"""
    return dft_matrix(len(x)) @ x


def fft_radix2(x: np.ndarray) -> np.ndarray:
    """Recursive Cooley–Tukey, N a power of two.  (N,) -> (N,) complex"""
    x = np.asarray(x, dtype=complex)
    N = len(x)
    if N == 1:
        return x
    even, odd = fft_radix2(x[0::2]), fft_radix2(x[1::2])   # (N/2,) each
    tw = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd   # twiddles
    return np.concatenate([even + tw, even - tw])


def bin_hz(k: int, fs: float, n_fft: int) -> float:
    return k * fs / n_fft


def fft_flops(N: int) -> tuple[int, float]:
    """Complex multiply count: direct N², radix-2 (N/2) log2 N."""
    return N * N, (N / 2) * np.log2(N)


# --------------------------------------------------------- Ch 4: windows/STFT

def hann(n: int, periodic: bool = True) -> np.ndarray:
    """w[n] = 0.5 - 0.5 cos(2πn/L), L = n (periodic) or n-1 (symmetric).  (n,)"""
    L = n if periodic else n - 1
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / L)


def hamming(n: int, periodic: bool = True) -> np.ndarray:
    L = n if periodic else n - 1
    return 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / L)


def window_metrics(w: np.ndarray, oversample: int = 64) -> dict:
    """Highest side-lobe level (dB) and main-lobe half-width (bins) from a zero-padded FFT."""
    n = len(w)
    W = np.abs(np.fft.rfft(w, n * oversample))
    W = W / W.max()
    # walk down the main lobe to the first local minimum
    i = 1
    while i < len(W) - 1 and not (W[i] <= W[i - 1] and W[i] <= W[i + 1]):
        i += 1
    first_null_bins = i / oversample
    sidelobe_db = 20 * np.log10(W[i:].max())
    return {"sidelobe_db": float(sidelobe_db), "null_bins": float(first_null_bins)}


def n_frames(n_samples: int, n_fft: int, hop: int, center: bool = True) -> int:
    """center=True pads n_fft//2 each side (librosa/torch default): 1 + N // hop.
    center=False: 1 + (N - n_fft) // hop."""
    if center:
        return 1 + n_samples // hop
    return 1 + (n_samples - n_fft) // hop


def frame(x: np.ndarray, win_length: int, hop: int) -> np.ndarray:
    """(N,) -> (T, win_length) with T = 1 + (N - win_length) // hop; frames overlap by win_length-hop."""
    T = 1 + (len(x) - win_length) // hop
    idx = np.arange(win_length)[None, :] + hop * np.arange(T)[:, None]   # (T, win_length)
    return x[idx]


def stft(x: np.ndarray, n_fft: int = 512, hop: int = 160, win_length: int = 400,
         window: str = "hann", center: bool = True) -> np.ndarray:
    """(N,) -> (K = n_fft//2 + 1, T) complex.

    The window (win_length) is zero-padded symmetrically to n_fft, the same
    convention as librosa and torch.stft."""
    w = hann(win_length) if window == "hann" else hamming(win_length)      # (win_length,)
    pad_l = (n_fft - win_length) // 2
    w = np.pad(w, (pad_l, n_fft - win_length - pad_l))                     # (n_fft,)
    if center:
        x = np.pad(x, (n_fft // 2, n_fft // 2), mode="reflect")
    frames = frame(x, n_fft, hop)                                          # (T, n_fft)
    return np.fft.rfft(frames * w, axis=1).T                               # (K, T)


def istft(S: np.ndarray, n_fft: int, hop: int, win_length: int, length: int) -> np.ndarray:
    """Weighted overlap-add inverse of stft(center=True, hann).  (K, T) -> (length,)"""
    w = hann(win_length)
    pad_l = (n_fft - win_length) // 2
    w = np.pad(w, (pad_l, n_fft - win_length - pad_l))
    frames = np.fft.irfft(S.T, n=n_fft, axis=1)                            # (T, n_fft)
    T = frames.shape[0]
    out = np.zeros(n_fft + hop * (T - 1))
    wsum = np.zeros_like(out)
    for t in range(T):
        out[t * hop: t * hop + n_fft] += frames[t] * w
        wsum[t * hop: t * hop + n_fft] += w ** 2
    out = out / np.where(wsum > 1e-10, wsum, 1.0)
    return out[n_fft // 2: n_fft // 2 + length]


# ------------------------------------------------------------ Ch 5: mel, MFCC

def hz_to_mel_htk(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=float) / 700.0)


def mel_to_hz_htk(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=float) / 2595.0) - 1.0)


def hz_to_mel_slaney(f):
    """Slaney / librosa default: linear below 1 kHz (3 mel per 200 Hz... i.e. f/ (200/3)), log above."""
    f = np.asarray(f, dtype=float)
    f_sp = 200.0 / 3
    min_log_hz, min_log_mel = 1000.0, 1000.0 / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-9) / min_log_hz) / logstep, f / f_sp)


def triangular_filterbank(edges_hz: np.ndarray, n_fft: int, fs: float) -> np.ndarray:
    """Triangles on (M+2) edge frequencies, evaluated at the K = n_fft//2+1 bin centres.
    Peak 1 (no area normalisation).  -> (M, K)"""
    K = n_fft // 2 + 1
    f = np.arange(K) * fs / n_fft                                          # (K,)
    M = len(edges_hz) - 2
    fb = np.zeros((M, K))
    for m in range(M):
        lo, c, hi = edges_hz[m], edges_hz[m + 1], edges_hz[m + 2]
        up = (f - lo) / (c - lo)
        down = (hi - f) / (hi - c)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


def mel_filterbank(n_mels: int = 80, n_fft: int = 512, fs: float = 16000, fmin: float = 0.0,
                   fmax: float | None = None) -> np.ndarray:
    """HTK-mel triangles, peak-normalised.  -> (M, K)"""
    fmax = fs / 2 if fmax is None else fmax
    mels = np.linspace(hz_to_mel_htk(fmin), hz_to_mel_htk(fmax), n_mels + 2)
    return triangular_filterbank(mel_to_hz_htk(mels), n_fft, fs)


def linear_filterbank(n_filt: int = 20, n_fft: int = 512, fs: float = 16000) -> np.ndarray:
    """Equally spaced triangles in Hz (the LFCC filterbank).  -> (M, K)"""
    edges = np.linspace(0, fs / 2, n_filt + 2)
    return triangular_filterbank(edges, n_fft, fs)


def dct2_ortho(N: int) -> np.ndarray:
    """Orthonormal DCT-II matrix D[q, m] = s_q cos(π q (m + 1/2) / N).  (N, N); D @ D.T = I."""
    q = np.arange(N)[:, None]
    m = np.arange(N)[None, :]
    D = np.cos(np.pi * q * (m + 0.5) / N) * np.sqrt(2.0 / N)
    D[0] /= np.sqrt(2.0)
    return D


def power_spectrogram(x: np.ndarray, n_fft=512, hop=160, win_length=400) -> np.ndarray:
    """|STFT|².   (N,) -> (K, T)"""
    return np.abs(stft(x, n_fft, hop, win_length)) ** 2


def log_mel(x: np.ndarray, fs=16000, n_fft=512, hop=160, win_length=400, n_mels=80, eps=1e-10) -> np.ndarray:
    """(N,) -> (M, T)"""
    P = power_spectrogram(x, n_fft, hop, win_length)                       # (K, T)
    return np.log(mel_filterbank(n_mels, n_fft, fs) @ P + eps)             # (M, K) @ (K, T) = (M, T)


def cepstra(log_energies: np.ndarray, n_ceps: int) -> np.ndarray:
    """DCT-II along the filter axis, keep the first n_ceps.  (M, T) -> (Q, T)"""
    M = log_energies.shape[0]
    return (dct2_ortho(M) @ log_energies)[:n_ceps]


def mfcc(x, fs=16000, n_fft=512, hop=160, win_length=400, n_mels=40, n_ceps=13):
    """(N,) -> (Q, T)"""
    return cepstra(log_mel(x, fs, n_fft, hop, win_length, n_mels), n_ceps)


def lfcc(x, fs=16000, n_fft=512, hop=160, win_length=320, n_filt=20, n_ceps=20):
    """Linear-frequency cepstral coefficients.  (N,) -> (Q, T)"""
    P = power_spectrogram(x, n_fft, hop, win_length)                       # (K, T)
    E = np.log(linear_filterbank(n_filt, n_fft, fs) @ P + 1e-10)           # (M, T)
    return cepstra(E, n_ceps)


def deltas(c: np.ndarray, width: int = 2) -> np.ndarray:
    """Regression deltas d_t = Σ_n n (c_{t+n} - c_{t-n}) / (2 Σ n²), edges replicated.  (Q, T) -> (Q, T)"""
    T = c.shape[1]
    p = np.pad(c, ((0, 0), (width, width)), mode="edge")
    num = sum(n * (p[:, width + n: width + n + T] - p[:, width - n: width - n + T]) for n in range(1, width + 1))
    return num / (2 * sum(n * n for n in range(1, width + 1)))


def cmvn(c: np.ndarray) -> np.ndarray:
    """Per-coefficient mean and variance normalisation over time.  (Q, T) -> (Q, T)"""
    return (c - c.mean(axis=1, keepdims=True)) / (c.std(axis=1, keepdims=True) + 1e-10)


# -------------------------------------------------------------- Ch 6: CQT/CQCC

def cqt_params(fmin: float, fmax: float, bins_per_octave: int, fs: float) -> dict:
    """Geometric bins f_k = fmin 2^(k/B); Q = 1/(2^(1/B) - 1); N_k = ceil(Q fs / f_k)."""
    n_bins = int(np.ceil(bins_per_octave * np.log2(fmax / fmin) - 1e-9))     # B bins per octave
    k = np.arange(n_bins)
    fk = fmin * 2.0 ** (k / bins_per_octave)
    Q = 1.0 / (2.0 ** (1.0 / bins_per_octave) - 1.0)
    Nk = np.ceil(Q * fs / fk).astype(int)
    return {"n_bins": n_bins, "fk": fk, "Q": Q, "Nk": Nk}


def cqt_naive(x: np.ndarray, fs: float, fmin: float, fmax: float, B: int, hop: int) -> np.ndarray:
    """Direct constant-Q transform by its definition (slow, exact):
    X[k, t] = (1/N_k) Σ_n x[t·hop + n - N_k/2] w_k[n] e^{-2πj Q n / N_k}.   (N,) -> (n_bins, T)"""
    p = cqt_params(fmin, fmax, B, fs)
    Nmax = int(p["Nk"].max())
    xp = np.pad(x, (Nmax // 2, Nmax // 2))
    T = 1 + len(x) // hop
    X = np.zeros((p["n_bins"], T), dtype=complex)
    for k, Nk in enumerate(p["Nk"]):
        n = np.arange(Nk)
        kern = hann(Nk, periodic=False) * np.exp(-2j * np.pi * p["Q"] * n / Nk) / Nk   # (Nk,)
        for t in range(T):
            start = t * hop + Nmax // 2 - Nk // 2
            X[k, t] = np.dot(xp[start:start + Nk], kern)
    return X


def cqcc(x, fs, fmin, fmax, B, hop, n_ceps=20, d_per_octave=16):
    """CQCC (Todisco et al. 2017): |CQT|² -> log -> UNIFORM resampling of the geometric
    frequency axis -> DCT.  (N,) -> (Q, T).

    The resampling step is the whole point: the DCT assumes uniform spacing, the CQT
    is geometric. We linearly resample each frame's log power onto a uniform grid
    whose spacing equals the CQT spacing at fmin * 2^(1/... ) -- here simplified to
    d_per_octave uniform points per octave at the lowest octave, extended linearly."""
    p = cqt_params(fmin, fmax, B, fs)
    L = np.log(np.abs(cqt_naive(x, fs, fmin, fmax, B, hop)) ** 2 + 1e-10)   # (n_bins, T)
    fk = p["fk"]
    step = fmin / d_per_octave                                              # Hz, uniform spacing
    grid = np.arange(fk[0], fk[-1], step)                                   # (U,)
    U = np.stack([np.interp(grid, fk, L[:, t]) for t in range(L.shape[1])], axis=1)  # (U, T)
    return cepstra(U, n_ceps)


# ---------------------------------------------------------------- Ch 7: LPC

def autocorr(x: np.ndarray, p: int) -> np.ndarray:
    """r[k] = Σ_n x[n] x[n+k], k = 0..p.  (N,) -> (p+1,)"""
    return np.array([np.dot(x[:len(x) - k], x[k:]) for k in range(p + 1)])


def levinson(r: np.ndarray, p: int) -> tuple[np.ndarray, float, np.ndarray]:
    """Levinson–Durbin: solve the Toeplitz normal equations in O(p²).
    Returns a (p+1,) with a[0]=1 so A(z) = Σ a_k z^-k, the final prediction error E, and
    the reflection coefficients k_i (|k_i| < 1 iff A(z) is minimum phase)."""
    a = np.zeros(p + 1); a[0] = 1.0
    E = r[0]
    ks = np.zeros(p)
    for i in range(1, p + 1):
        acc = r[i] + np.dot(a[1:i], r[i - 1:0:-1])
        k = -acc / E
        ks[i - 1] = k
        a_prev = a.copy()
        for j in range(1, i):
            a[j] = a_prev[j] + k * a_prev[i - j]
        a[i] = k
        E *= (1 - k * k)
    return a, float(E), ks


def lpc_formants(a: np.ndarray, fs: float) -> np.ndarray:
    """Formant candidates: angles of the complex roots of A(z) in the upper half plane, in Hz."""
    roots = np.roots(a)
    roots = roots[np.imag(roots) > 0]
    return np.sort(np.angle(roots) * fs / (2 * np.pi))


def source_filter_vowel(f0: float, formants: list[tuple[float, float]], fs: float, n: int) -> np.ndarray:
    """Impulse train at f0 through a cascade of 2-pole resonators (centre f, bandwidth bw).  (n,)"""
    src = np.zeros(n)
    src[::int(round(fs / f0))] = 1.0
    y = src
    for f, bw in formants:
        r = np.exp(-np.pi * bw / fs)
        th = 2 * np.pi * f / fs
        a = np.array([1.0, -2 * r * np.cos(th), r * r])
        y = iir_filter(np.array([1.0 - r]), a, y)
    return y


# ---------------------------------------------------- Ch 24: telephony and anti-shortcut preprocessing

def a_law_encode(x: np.ndarray, A: float = 87.6) -> np.ndarray:
    """G.711 A-law companding (continuous form), then 8-bit codes 0..255.
    F(x) = sign(x)·A|x|/(1+ln A)            for |x| < 1/A
         = sign(x)·(1+ln(A|x|))/(1+ln A)    for 1/A <= |x| <= 1"""
    ax = np.abs(x)
    y = np.where(ax < 1 / A, A * ax / (1 + np.log(A)),
                 (1 + np.log(np.maximum(A * ax, 1e-12))) / (1 + np.log(A)))
    y = np.sign(x) * y
    return np.round((y + 1) / 2 * 255).astype(np.int64)


def a_law_decode(c: np.ndarray, A: float = 87.6) -> np.ndarray:
    y = 2 * (c.astype(np.float64) / 255) - 1
    ay = np.abs(y)
    x = np.where(ay < 1 / (1 + np.log(A)), ay * (1 + np.log(A)) / A,
                 np.exp(ay * (1 + np.log(A)) - 1) / A)
    return np.sign(y) * x


def highpass_zero_phase(x: np.ndarray, fs: float = 16000, fc: float = 20.0, order: int = 2) -> np.ndarray:
    """Butterworth high-pass run forward and backward (zero phase). Removes DC and sub-audible
    rumble, which otherwise differ systematically between microphones and generators."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(order, fc, btype="highpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def telephony_bandpass(x: np.ndarray, fs: float, mode: str = "nb", order: int = 4) -> np.ndarray:
    """Band-limit like a telephone channel: narrowband 300-3400 Hz (8 kHz codecs) or
    wideband 50-7000 Hz (16 kHz codecs). Zero-phase Butterworth."""
    from scipy.signal import butter, sosfiltfilt
    lo, hi = (300.0, 3400.0) if mode == "nb" else (50.0, 7000.0)
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def k_weighting(fs: float):
    """ITU-R BS.1770 K-weighting at any sample rate: a high shelf (about +4 dB above ~1.7 kHz,
    the acoustic effect of the head) then a 2nd-order high-pass (RLB curve, ~38 Hz).
    Coefficients from the bilinear-transform parameterisation of B. De Man (2014), which
    reproduces the ITU's published 48 kHz coefficients. Returns [(b, a), (b, a)]."""
    K = np.tan(np.pi * 1681.974450955533 / fs)
    Q, Vh = 0.7071752369554196, 10 ** (3.999843853973347 / 20)
    Vb = Vh ** 0.4996667741545416
    a0 = 1 + K / Q + K * K
    shelf = (np.array([(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0]),
             np.array([1.0, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0]))
    K = np.tan(np.pi * 38.13547087602444 / fs)
    Q = 0.5003270373238773
    a0 = 1 + K / Q + K * K
    hp = (np.array([1.0, -2.0, 1.0]), np.array([1.0, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0]))
    return [shelf, hp]


def integrated_loudness(x: np.ndarray, fs: float = 16000) -> float:
    """BS.1770-4 integrated loudness of a mono signal in LUFS: K-weight, 400 ms blocks with
    75% overlap, absolute gate at -70 LUFS, relative gate 10 LU below the gated mean.
    Returns -inf for silence. Clips shorter than one block return the ungated value."""
    from scipy.signal import lfilter
    y = x.astype(np.float64)
    for b, a in k_weighting(fs):
        y = lfilter(b, a, y)
    T = int(round(0.4 * fs)); step = int(round(0.1 * fs))
    if len(y) < T:
        ms = np.mean(y ** 2)
        return float(-0.691 + 10 * np.log10(ms)) if ms > 0 else float("-inf")
    starts = np.arange(0, len(y) - T + 1, step)
    z = np.array([np.mean(y[s:s + T] ** 2) for s in starts])            # mean square per block
    with np.errstate(divide="ignore"):
        l = -0.691 + 10 * np.log10(z)
    z1 = z[l > -70]
    if len(z1) == 0:
        return float("-inf")
    rel = -0.691 + 10 * np.log10(np.mean(z1)) - 10
    z2 = z[(l > -70) & (l > rel)]
    return float(-0.691 + 10 * np.log10(np.mean(z2)))


def loudness_normalize(x: np.ndarray, fs: float = 16000, target: float = -23.0) -> np.ndarray:
    """Scale to a target integrated loudness (EBU R128's -23 LUFS by default)."""
    L = integrated_loudness(x, fs)
    if not np.isfinite(L):
        return x
    return x * 10 ** ((target - L) / 20)


def kaldi_mel(n_mels: int, n_fft: int, fs: float, fmin: float = 20.0, fmax: float | None = None) -> np.ndarray:
    """Kaldi-style mel filterbank: mel = 1127 ln(1 + f/700), triangles linear in MEL. -> (M, K)"""
    fmax = fs / 2 if fmax is None else fmax
    mel = lambda f: 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)
    edges = np.linspace(mel(fmin), mel(fmax), n_mels + 2)                 # in mel
    fm = mel(np.arange(n_fft // 2 + 1) * fs / n_fft)                      # bin centres in mel
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(n_mels):
        lo, c, hi = edges[m], edges[m + 1], edges[m + 2]
        fb[m] = np.maximum(0, np.minimum((fm - lo) / (c - lo), (hi - fm) / (hi - c)))
    return fb


def kaldi_fbank_stacked(x: np.ndarray, fs: float = 16000, n_mels: int = 80, stride: int = 2) -> np.ndarray:
    """The w2v-BERT 2.0 / SeamlessM4T input, simplified: Kaldi framing (25 ms, 10 ms hop,
    snip_edges), per-frame DC removal, pre-emphasis 0.97, Povey window (Hann^0.85), 512-pt
    power spectrum, 80 Kaldi-mel log energies, per-utterance mean/variance normalisation,
    then pairs of consecutive frames concatenated: (N,) -> (T // 2, 2·80) = (T', 160).
    Not bit-exact with the reference extractor; shapes and frame rate are."""
    win, hop, n_fft = int(0.025 * fs), int(0.010 * fs), 512
    fr = frame(x.astype(np.float64), win, hop)                            # (T, 400)
    fr = fr - fr.mean(1, keepdims=True)
    fr = np.concatenate([fr[:, :1] * (1 - 0.97), fr[:, 1:] - 0.97 * fr[:, :-1]], axis=1)
    povey = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / (win - 1))) ** 0.85
    P = np.abs(np.fft.rfft(fr * povey, n_fft, axis=1)) ** 2               # (T, 257)
    E = np.log(np.maximum(P @ kaldi_mel(n_mels, n_fft, fs).T, 1.1921e-7))  # (T, 80)
    E = (E - E.mean(0)) / (E.std(0) + 1e-7)
    T2 = E.shape[0] // stride
    return E[:T2 * stride].reshape(T2, stride * n_mels)                  # (T', 160)
