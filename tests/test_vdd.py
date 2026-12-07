"""Every number the course quotes about its own code, asserted.

    python tests/test_vdd.py        (or: python -m pytest tests/test_vdd.py)

Grouped by chapter. A failing test means a chapter is wrong, not just the code.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vdd.dsp import *          # noqa: E402,F401
from vdd.metrics import *      # noqa: E402,F401
from vdd.models import *       # noqa: E402,F401
from vdd.ssm import *          # noqa: E402,F401

close = lambda a, b, tol=1e-2: abs(a - b) <= tol


# ---------------------------------------------------------------- Ch 00
def test_ch00_aliasing():
    assert alias_frequency(7000, 10000) == 3000
    assert alias_frequency(9000, 16000) == 7000
    assert alias_frequency(12000, 16000) == 4000
    assert alias_frequency(25000, 16000) == 7000


def test_ch00_sqnr():
    assert close(sqnr_theory_db(8), 49.93) and close(sqnr_theory_db(16), 98.09) and close(sqnr_theory_db(24), 146.26)
    x = sample_sine(997, 48000, 48000)
    assert close(sqnr_db(x, quantize(x, 16)), 98.06, 0.05)
    assert close(sqnr_db(x, quantize(x, 8)), 49.12, 0.05)


def test_ch00_decibels_and_bytes():
    assert close(db(2), 3.01) and close(20 * np.log10(2), 6.02)
    assert 16000 * 2 == 32000 and close(64600 / 16000, 4.0375, 1e-9)


def test_ch00_mulaw():
    assert list(mu_law_encode(np.array([0.0, 0.01, 0.1, 0.5, 1.0]))) == [128, 157, 203, 239, 255]
    x0 = sample_sine(997, 48000, 48000)
    got = []
    for lvl in (0, -20, -40):
        x = x0 * 10 ** (lvl / 20) * 0.999
        got.append((sqnr_db(x, quantize(x, 8)), sqnr_db(x, mu_law_decode(mu_law_encode(x)))))
    assert [round(u, 1) for u, _ in got] == [49.3, 29.7, 11.1]
    assert [round(m, 1) for _, m in got] == [38.4, 37.5, 33.7]


# ---------------------------------------------------------------- Ch 02
def test_ch02_convolution_and_filters():
    assert np.allclose(convolve(np.array([1, 2, 3.]), np.array([1, -1.])), [1, 1, 1, -3])
    g = lambda f: 20 * np.log10(abs(freq_response(np.array([1, -0.97]), None, np.array([2 * np.pi * f / 16000]))[0]))
    assert close(g(100), -26.21) and close(g(1000), -8.28) and close(g(4000), 2.88) and close(g(8000), 5.89)
    assert close(20 * np.log10(abs(freq_response(np.array([1, -0.97]), None, np.array([0.0]))[0])), -30.46)
    H = np.abs(freq_response(np.ones(4) / 4, None, np.array([0, np.pi / 2, np.pi])))
    assert np.allclose(H, [1, 0, 0], atol=1e-12)
    assert np.allclose(iir_filter(np.array([0.1]), np.array([1, -0.9]), np.r_[1, np.zeros(4)]),
                       [0.1, 0.09, 0.081, 0.0729, 0.06561])


# ---------------------------------------------------------------- Ch 03
def test_ch03_dft():
    X = dft(np.array([1., 2, 0, -1]))
    assert np.allclose(X, [2, 1 - 3j, 0, 1 + 3j])
    assert close(np.sum(np.abs(X) ** 2) / 4, 6.0, 1e-12)
    r = np.random.default_rng(0).standard_normal(16)
    assert np.allclose(fft_radix2(r), np.fft.fft(r))
    assert bin_hz(1, 16000, 512) == 31.25
    assert fft_flops(512) == (262144, 2304.0) and close(262144 / 2304, 113.78)


def test_ch03_far_leakage():
    xs = sample_sine(1015.625, 16000, 512)
    lv = {}
    for nm, w in (("rect", np.ones(512)), ("hann", hann(512)), ("hamming", hamming(512))):
        S = np.abs(np.fft.rfft(xs * w)); lv[nm] = 20 * np.log10(S[100] / S.max())
    assert close(lv["rect"], -38.75) and close(lv["hamming"], -57.46) and close(lv["hann"], -117.25)


def test_ch03_leakage():
    on = np.abs(np.fft.rfft(sample_sine(1000.0, 16000, 512))) ** 2
    off = np.abs(np.fft.rfft(sample_sine(1015.625, 16000, 512))) ** 2
    assert close(on[32] / on.sum(), 1.0, 1e-9)
    assert close((off[32] + off[33]) / off.sum(), 0.811, 0.002)


# ---------------------------------------------------------------- Ch 04
def test_ch04_windows():
    assert np.allclose(hann(400), 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400))
    m = {k: window_metrics(w) for k, w in (("rect", np.ones(400)), ("hann", hann(400)), ("hamming", hamming(400)))}
    assert close(m["rect"]["sidelobe_db"], -13.26) and close(m["hann"]["sidelobe_db"], -31.47) \
        and close(m["hamming"]["sidelobe_db"], -42.67)
    assert m["rect"]["null_bins"] == 1.0 and m["hann"]["null_bins"] == 2.0


def test_ch04_frames_and_stft():
    assert n_frames(16000, 512, 160) == 101 and n_frames(16000, 400, 160, center=False) == 98
    assert n_frames(64600, 512, 160) == 404
    x = np.random.default_rng(1).standard_normal(16000)
    S = stft(x)
    assert S.shape == (257, 101)
    assert np.max(np.abs(istft(S, 512, 160, 400, 16000) - x)) < 1e-10


def test_ch04_cola():
    w, acc = hann(400), np.zeros(4000)
    for t in range(0, 3600, 200):
        acc[t:t + 400] += w
    assert np.allclose(acc[1000:2000], 1.0)


# ---------------------------------------------------------------- Ch 05
def test_ch05_mel():
    assert close(float(hz_to_mel_htk(1000)), 1000.0, 0.02) and close(float(hz_to_mel_htk(8000)), 2840.02)
    assert close(float(hz_to_mel_slaney(1000)), 15.0, 1e-9)
    fb = mel_filterbank(80, 512, 16000)
    assert fb.shape == (80, 257)
    assert (fb > 0).sum(1)[0] == 1 and (fb > 0).sum(1)[-1] == 17
    assert np.sum((mel_filterbank(128, 512, 16000) > 0).sum(1) == 0) == 1    # one empty filter
    assert np.allclose(dct2_ortho(40) @ dct2_ortho(40).T, np.eye(40))
    x = sample_sine(440, 16000, 16000)
    assert mfcc(x).shape == (13, 101) and log_mel(x).shape == (80, 101) and lfcc(x).shape == (20, 101)
    assert np.allclose(deltas(np.arange(10.)[None, :] ** 2)[0, 2:8], [4, 6, 8, 10, 12, 14])


def test_ch05_cepstrum_and_coverage():
    m = np.linspace(0, hz_to_mel_htk(8000), 82); e = mel_to_hz_htk(m); c = e[1:-1]
    assert (c >= 4000).sum() == 19
    assert close(e[np.argmin(abs(c - 6800)) + 2] - e[np.argmin(abs(c - 6800))], 463.4, 0.1)
    for f0, q in ((125, 128), (200, 80)):
        y = source_filter_vowel(f0, [(700, 80), (1220, 90), (2600, 120)], 16000, 4000)
        cep = np.fft.irfft(np.log(np.abs(np.fft.rfft(y[1000:1512] * hamming(512))) + 1e-10))
        assert np.argmax(cep[40:300]) + 40 == q


# ---------------------------------------------------------------- Ch 06
def test_ch06_cqt():
    p = cqt_params(15.625, 8000, 96, 16000)
    assert p["n_bins"] == 864 and close(p["Q"], 138.0, 0.01)
    assert p["Nk"][0] == 141312 and p["Nk"][-1] == 278
    X = cqt_naive(sample_sine(440, 16000, 8000), 16000, 110, 4000, 12, 512)
    assert X.shape == (63, 16) and np.argmax(np.abs(X[:, 8])) == 24


def test_ch06_linear_vs_mel_and_cost():
    e = mel_to_hz_htk(np.linspace(0, hz_to_mel_htk(8000), 22))
    assert (e[1:-1] > 4000).sum() == 5 and close(e[-1] - e[-3], 1856.34)
    assert (np.linspace(0, 8000, 22)[1:-1] > 4000).sum() == 10
    p = cqt_params(15.625, 8000, 96, 16000)
    assert p["Nk"].sum() == 19604249 and close(p["fk"][-1] / p["Q"], 57.55)
    assert lfcc(np.random.default_rng(0).standard_normal(64600), win_length=320).shape == (20, 404)


# ---------------------------------------------------------------- Ch 07
def test_ch07_lpc():
    y = source_filter_vowel(120, [(700, 80), (1220, 90), (2600, 120)], 16000, 4000)
    a, E, ks = levinson(autocorr(y[1000:1400] * hamming(400), 12), 12)
    f = lpc_formants(a, 16000)
    assert close(f[0], 713, 15) and close(f[1], 1219, 15) and close(f[2], 2588, 20)
    assert np.all(np.abs(ks) < 1) and close(np.abs(ks).max(), 0.975, 1e-3)
    r = autocorr(y[1000:1400] * hamming(400), 12)
    assert close(10 * np.log10(r[0] / E), 33.66)
    a18, _, _ = levinson(autocorr(y[1000:1400] * hamming(400), 18), 18)
    roots = np.roots(a18); roots = roots[np.imag(roots) > 0]
    f = np.angle(roots) * 16000 / (2 * np.pi); bw = -np.log(np.abs(roots)) * 16000 / np.pi
    narrow = np.sort(f[bw < 400])
    assert len(narrow) == 3 and close(narrow[2], 2608, 5)
    assert np.any((abs(f - 2035) < 5) & (bw > 1500))          # the spurious wide root


# ---------------------------------------------------------------- Ch 08
def test_ch08_imaging():
    f = np.fft.rfftfreq(1600, 1 / 16000)
    u = np.zeros(1600); u[::2] = sample_sine(1000, 8000, 800)
    S = np.abs(np.fft.rfft(u)); assert list(f[S > 0.5 * S.max()]) == [1000.0, 7000.0]
    u = np.zeros(1600); u[::4] = sample_sine(500, 4000, 400)
    S = np.abs(np.fft.rfft(u)); assert list(f[S > 0.5 * S.max()]) == [500.0, 3500.0, 4500.0, 7500.0]
    assert 8 * 10 * 75 == 6000 and 200 * 256 == 51200


# ---------------------------------------------------------------- Ch 09
def test_ch09_metrics():
    b = np.array([2.1, 1.7, 0.9, 0.4, 1.3]); s = np.array([-1.2, 0.5, -0.3, 1.0, -2.0, 0.1, -0.8, 0.2])
    assert close(eer(b, s)[0], 0.225, 1e-12)
    bb, ss_ = gaussian_scores(20000, 20000, 3.0, 0)
    assert close(eer(bb, ss_)[0], 0.0656, 1e-3)
    assert close(dcf_beta(), 1.9, 1e-12)
    d = 3.0
    assert close(cllr(np.zeros(5), np.zeros(5)), 1.0, 1e-12)
    assert close(cllr(d * bb - d * d / 2, d * ss_ - d * d / 2), 0.241, 1e-3)
    assert close(act_dcf(bb, ss_), 0.742, 1e-3) and close(min_dcf(bb, ss_), 0.178, 1e-3)
    C1, C2 = tdcf_constants(0.0, 0.0, 1.0)
    assert close(C1, 0.9405, 1e-12) and close(C2, 0.5, 1e-12)
    C1, C2 = tdcf_constants(0.0242, 0.0242, 0.30)
    assert close(C1, 0.9154, 1e-4) and close(C2, 0.15, 1e-12) and close(min_tdcf(bb, ss_, C1, C2), 0.290, 1e-3)
    assert close(cllr(bb, ss_), 0.636, 1e-3) and close(act_dcf(d * bb - d * d / 2, d * ss_ - d * d / 2), 0.179, 1e-3)


# ------------------------------------------------------------ Ch 10-12
def test_ch10_losses():
    assert close(float(focal_loss(np.array(0.9))), 0.00105, 1e-5)
    assert close(float(-np.log(0.9)), 0.1054, 1e-4)
    logits = np.array([[2.0, 0.0], [0.0, 1.0], [1.0, 1.0]]); y = np.array([0, 1, 1])
    assert close(weighted_ce(logits, y, np.array([0.1, 0.9])), 0.4834, 1e-3)
    assert close(weighted_ce(logits, y, np.array([1.0, 1.0])), 0.3778, 1e-3)
    assert close(float(focal_loss(np.array(0.6))), 0.0817, 1e-4)


def test_ch10_norm_and_oc():
    assert np.allclose(layer_norm(np.array([1., 2, 3, 6]), eps=0), [-1.069, -0.5345, 0, 1.6036], atol=1e-3)
    oc = lambda y, c: np.log1p(np.exp(20 * ((0.9 - c) if y == 0 else (c - 0.2))))
    assert close(oc(0, .95), 0.313, 1e-3) and close(oc(0, .5), 8.0, 1e-3) and close(oc(1, .1), 0.127, 1e-3) and close(oc(1, .5), 6.0, 1e-2)
    r = 0.0
    for m in (2.0, 2.2, 1.8):
        r = 0.9 * r + 0.1 * m
    assert close(r, 0.54, 1e-12)


def test_ch11_conv_arith():
    assert conv_out_len(64600, 129) == 64472
    assert receptive_field(W2V_KERNELS, W2V_STRIDES) == (400, 320)
    assert max_feature_map(np.arange(8.).reshape(1, 4, 2)).shape == (1, 2, 2)
    n = conv_out_len(64000, 129) // 3; lens = [n]
    for _ in range(6):
        n //= 3; lens.append(n)
    assert lens == [21290, 7096, 2365, 788, 262, 87, 29]                     # RawNet2 table
    r = 1
    for dil in (1, 2, 4, 8):
        r += 2 * dil
    assert r == 31 and receptive_field((5, 5, 3), (1, 1, 2)) == (11, 2)
    H = np.abs(np.fft.rfft(sinc_bandpass(300, 600, 129, 16000), 4096)); f = np.fft.rfftfreq(4096, 1 / 16000)
    assert close(H.max(), 0.92) and close(f[np.argmax(H)], 449.2, 0.1)


def test_ch12_attention_shapes():
    r = np.random.default_rng(0)
    x = r.normal(size=(2, 5, 8)); W = [r.normal(size=(8, 8)) for _ in range(4)]
    o, A = mha(x, *W, H=2)
    assert o.shape == (2, 5, 8) and A.shape == (2, 2, 5, 5) and np.allclose(A.sum(-1), 1)


# ------------------------------------------------------------ Ch 13-16
def test_ch13_w2v_frames():
    assert w2v_frames(16000) == 49 and w2v_frames(64600) == 201 and w2v_frames(66800) == 208
    assert w2v_frame_lengths(64600) == [64600, 12919, 6459, 3229, 1614, 806, 403, 201]
    assert w2v_frames(400) == 1 and w2v_frames(399) == 0 and w2v_frames(48000) == 149
    assert close(1 - (1 - 0.065) ** 10, 0.489, 1e-3) and 320 ** 2 == 102400
    assert close(np.log(1 + 100 * np.exp(-3)), 1.79, 1e-2) and close(np.log(101), 4.62, 1e-2)
    assert w2v_feature_encoder_params(False, "group") == 4200448 and w2v_feature_encoder_params(True, "layer") == 4210176


def test_ch14_param_counts():
    assert close(w2v_model_params(768, 12, 3072, False, "group")["total"] / 1e6, 94.37)
    p = w2v_model_params(1024, 24, 4096, True, "layer")
    assert p["total"] == 315438720 and p["per_layer"] == 12596224
    assert close(w2v_model_params(1280, 48, 5120, True, "layer")["total"] / 1e6, 962.50)
    assert close(w2v_model_params(1920, 48, 7680, True, "layer")["total"] / 1e6, 2159.26)


def test_ch15_hubert():
    assert close(1 - 0.92 ** 10, 0.566, 1e-3)
    x = sample_sine(440, 16000, 64600)
    c = mfcc(x, hop=320, win_length=400)                                   # 20 ms hop, as HuBERT's labels
    assert np.vstack([c, deltas(c), deltas(deltas(c))]).shape == (39, 202)
    assert 1601 * 16 * 24 == 614784 and 320 * 16 == 5120
    assert close(10 ** (1 / 80) - 1, 0.0292, 1e-3)


def test_ch16_finetuning_arith():
    assert close(1.1 ** 23, 8.95) and close(1.2 ** 23, 66.25)
    assert 24 * 2 * (1024 * 8 + 8 * 1024) == 786432 and close(786432 / 315438720, 0.0025, 1e-4)
    assert close(24 * 201 * 1024 * 4 / 1e6, 19.76) and close(16 * 25 * 201 * 1024 * 4 / 1e6, 329.3, 0.1)


# ------------------------------------------------------------ Ch 17-19
def test_ch17_aasist_trace():
    t = dict(aasist_trace())
    assert t["residual block 6"] == ("B", 64, 23, 29)
    assert t["GAT-S + pool 0.5"] == ("B", 11, 64) and t["GAT-T + pool 0.7"] == ("B", 20, 64)
    assert t["readout [Tmax,Tavg,Smax,Savg,master]"] == ("B", 160)


def test_ch17_gat_and_ssl_aasist():
    x = np.array([[1., 0], [0, 1], [1, 1]]); w = np.array([1., 1])
    S = np.array([[w @ np.tanh(x[i] * x[j]) for j in range(3)] for i in range(3)])
    A = softmax(S / 2, axis=1)
    assert np.allclose(A[0], [0.3727, 0.2547, 0.3727], atol=1e-4) and np.allclose((A @ x)[2], [0.7113, 0.7113], atol=1e-4)
    assert np.allclose(softmax(S / 100, axis=1)[0], [0.3342, 0.3316, 0.3342], atol=1e-4)
    T = w2v_frames(64600); f, t = 128 // 3, T // 3
    assert (f, t) == (42, 67)
    nS, nT = int(f * .5), int(t * .5)
    assert (nS, nT, int(nT * .5), int(nS * .5)) == (21, 33, 16, 10)


def test_ch18_mhfa():
    r = np.random.default_rng(0)
    L, B, T, F, D, H = 25, 2, 201, 1024, 128, 64
    hid = r.normal(size=(L, B, T, F)).astype(np.float32)
    c, A = mhfa(hid, r.normal(size=L), r.normal(size=L), r.normal(size=(F, D)) * .03,
                r.normal(size=(F, D)) * .03, r.normal(size=(D, H)))
    assert c.shape == (B, H * D) and A.shape == (B, T, H) and np.allclose(A.sum(1), 1)
    cnt = lambda F_, L_: 2 * F_ * 128 + 128 * 64 + 2 * L_ + 8192 * 256 + 256
    assert cnt(1024, 25) == 2367794 and cnt(768, 13) == 2302234 and cnt(1280, 49) == 2433378
    x = np.array([[[1.], [2.], [6.]]]); a = softmax(np.array([0, 0, np.log(2)]))
    mu = (a[:, None] * x[0]).sum(0); sd = np.sqrt((a[:, None] * x[0] ** 2).sum(0) - mu ** 2)
    assert close(mu[0], 3.75, 1e-9) and close(sd[0], 2.278, 1e-3)


def test_ch19_conformer_tcm():
    c = conformer_block_params(144)
    assert c["total"] == 552672
    assert conformer_block_params(144, tcm=True)["tcm_extra"] == 5976
    assert xlsr_conformer_backend_params() == 2358724
    assert xlsr_conformer_backend_params(tcm=True) - xlsr_conformer_backend_params() == 23904
    r = np.random.default_rng(0)
    B, N, D, H = 2, 202, 144, 4
    out = tcm_attention(r.normal(size=(B, N, D)), r.normal(size=(D, 3 * D)) * .05, r.normal(size=(D, D)) * .05,
                        r.normal(size=(D // H, D)) * .1, np.zeros(D), np.zeros((H, D)), H)
    assert out.shape == (B, N, D)
    for H_, inc in ((4, 5976), (6, 4512), (8, 3924)):
        assert conformer_block_params(144, heads=H_, tcm=True)["tcm_extra"] == inc
    args = (r.normal(size=(D, 3 * D)) * .05, r.normal(size=(D, D)) * .05, r.normal(size=(D // H, D)) * .1, np.zeros(D), np.zeros((H, D)), H)
    xx = r.normal(size=(1, N, D)); perm = np.r_[0, 1 + r.permutation(N - 1)]
    o1, o2 = tcm_attention(xx, *args), tcm_attention(xx[:, perm], *args)
    assert np.allclose(o1[:, 0], o2[:, 0]) and np.allclose(o1[:, perm], o2)   # CLS invariant, frames equivariant


# ------------------------------------------------------------ Ch 20-21
def test_ch20_ssm_equivalences():
    r = np.random.default_rng(0)
    T, dk, dv = 7, 4, 3
    q, k, v = r.normal(size=(T, dk)), r.normal(size=(T, dk)), r.normal(size=(T, dv))
    af, ab, de = r.uniform(.5, .99, T), r.uniform(.5, .99, T), r.normal(size=T)
    assert np.allclose(ssd_recurrent(q, k, v, af)[0], ssd_matrix(q, k, v, af))
    assert np.allclose(hydra_matrix(q, k, af, ab, de) @ v, hydra_apply(q, k, v, af, ab, de))
    assert np.allclose(np.diag(add_bidirectional_matrix(q, k, af, ab)), 2 * np.sum(q * k, 1))
    A = -np.array([0.5, 1.0, 2.0]); Ab, Bb = zoh(A, np.ones(3), 0.1); C = np.array([1., -1, .5])
    u = r.normal(size=20)
    assert np.allclose(lti_recurrent(Ab, Bb, C, u)[0], np.convolve(u, lti_kernel(Ab, Bb, C, 20))[:20])
    assert np.allclose(Ab, [0.95122942, 0.90483742, 0.81873075])


def test_ch20_delta_rule():
    k2 = np.array([[1, 0, 0, 0], [1, 0, 0, 0.]]); v2 = np.array([[1., 0], [0, 1.]])
    assert np.allclose(gated_delta_recurrent(k2, k2, v2, np.ones(2), np.ones(2))[0][-1], [0, 1])
    assert np.allclose(ssd_recurrent(k2, k2, v2, np.ones(2))[0][-1], [1, 1])
    T, D, N = 5, 3, 4
    r = np.random.default_rng(1)
    y, hs = selective_scan(r.normal(size=(T, D)), np.abs(r.normal(size=(T, D))), -np.abs(r.normal(size=(D, N))),
                           r.normal(size=(T, N)), r.normal(size=(T, N)), np.ones(D))
    assert y.shape == (T, D) and hs.shape == (T, D, N)
    assert ssm_state_bytes(256, 16) == 16384
    m = mamba_block_params(144)
    assert m["total"] == 145440 and m["dt_rank"] == 9 and ssm_state_bytes(288, 16) == 18432
    Ab, Bb = zoh(np.array([-1.0]), np.array([1.0]), 0.5)
    assert close(Bb[0], 0.3935, 1e-4)
    hl = np.log(0.5) / np.log(np.array([0.95122942, 0.90483742, 0.81873075]))
    assert np.allclose(hl, [13.86, 6.93, 3.47], atol=0.01)
    assert 12 * (18432 + 3456) == 262656 and 2 * 3000 * 144 * 4 * 12 == 41472000


def test_ch21_mambo():
    d = 128; h = int(8 * d / 3)
    assert h == 341 and d * 2 * h + h * d == 130944 and d * 2 * h + h == 87637
    assert d * 3 * d + 3 * d + 3 * d * 4 + 3 * d + d * d + d == 67968
    assert w2v_frames(66800) == 208 and w2v_frames(64000) == 199
    sub_blocks = 5 * (3 + 1 + 1 + 1)
    assert sub_blocks == 30
    sigma = np.sqrt(0.5 * 0.05 * 0.95 * (19963 + 11816) / (19963 * 11816))
    assert close(1.96 * sigma, 0.0035, 1e-4)


def test_ch22_rawboost():
    from vdd.augment import ssi_additive, isd_additive, lnl_convolutive, logistic_calibrate
    from scipy.stats import norm
    r = np.random.default_rng(0)
    x = 0.5 * sample_sine(300, 16000, 16000) + 0.05 * r.standard_normal(16000)
    y, snr = ssi_additive(x, r)
    assert close(10 * np.log10(np.sum(x ** 2) / np.sum((y - x) ** 2)), snr, 1e-9)
    y, n = isd_additive(x, r)
    assert 0 <= n <= 1600 and y.shape == x.shape
    assert lnl_convolutive(x, r).shape == x.shape
    bb, ss = gaussian_scores(20000, 20000, 3.0, 0); lab = np.r_[np.ones(20000), np.zeros(20000)]
    a, b = logistic_calibrate(np.r_[bb, ss], lab)
    assert close(a[0], 2.98, 0.02) and close(b, -4.49, 0.02)
    r2 = np.random.default_rng(5); s2b, s2s = r2.normal(2.5, 1, 20000), r2.normal(0, 1, 20000)
    assert close(eer(s2b, s2s)[0], 0.1053, 1e-3)
    X = np.vstack([np.r_[bb, ss], np.r_[s2b, s2s]]).T
    w, c = logistic_calibrate(X, lab); f = X @ w + c
    assert close(eer(f[:20000], f[20000:])[0], 0.0247, 1e-3) and close(norm.cdf(-np.sqrt(15.25) / 2), 0.0254, 1e-3)
    assert np.allclose(w, [2.91, 2.50], atol=0.02) and close(c, -7.51, 0.02)


def test_ch23_capstone():
    conv = 512 * 10 * 12919 + 512 * 512 * 3 * (6459 + 3229 + 1614 + 806) + 512 * 512 * 2 * (403 + 201)
    proj = 201 * 512 * 1024
    trans = 201 * 24 * 12 * 1024 * 1024 + 24 * 2 * 201 * 201 * 1024
    pos = 201 * 1024 * 64 * 128
    assert close(2 * (conv + proj + trans + pos) / 1e9, 148.76, 0.01)
    assert close(2 * conv / 1e9, 19.81, 0.01) and close(2 * trans / 1e9, 125.37, 0.01) and close(2 * pos / 1e9, 3.37, 0.01)
    per_frame = 2 * (144 * 576 * 2) + (144 * 432 + 144 * 144) + (144 * 576 + 288 * 31 + 288 * 144)
    mac = 4 * (per_frame * 202 + 2 * 202 * 202 * 144) + 201 * 1024 * 144 + 144 * 2
    assert close(2 * mac / 1e9, 1.04, 0.01)
    L_, T_, F_, D_, H_ = 25, 201, 1024, 128, 64
    assert close(2 * (2 * L_ * T_ * F_ + 2 * T_ * F_ * D_ + 2 * T_ * D_ * H_ + H_ * D_ * 256) / 1e9, 0.137, 1e-3)
    assert xlsr_conformer_backend_params(tcm=True) == 2382628


# ------------------------------------------------------------ Part VI (Ch 24-27)
def test_ch24_telephony_preprocessing():
    from scipy.signal import sosfreqz, butter
    x0 = sample_sine(997, 48000, 48000)
    got = []
    for lvl in (0, -20, -40):
        x = x0 * 10 ** (lvl / 20) * 0.999
        got.append(round(sqnr_db(x, a_law_decode(a_law_encode(x))), 1))
    assert got == [38.5, 38.5, 34.0]
    assert list(a_law_encode(np.array([0.0, 0.01, 0.1, 0.5, 1.0]))) == [128, 148, 201, 239, 255]
    sos = butter(2, 20, btype="highpass", fs=16000, output="sos")
    g = lambda f: 2 * 20 * np.log10(abs(sosfreqz(sos, worN=[f], fs=16000)[1][0]))
    assert close(g(20), -6.02) and close(g(5), -48.2, 0.05) and close(g(100), -0.01)
    sos = butter(4, [300, 3400], btype="bandpass", fs=8000, output="sos")
    g = lambda f: 2 * 20 * np.log10(abs(sosfreqz(sos, worN=[f], fs=8000)[1][0]))
    assert close(g(300), -6.02) and close(g(3800), -79.29, 0.05)
    b1, a1 = k_weighting(48000)[0]
    assert np.allclose(b1, [1.53512485958697, -2.69169618940638, 1.19839281085285])   # ITU-R BS.1770 table
    assert np.allclose(k_weighting(48000)[1][1], [1, -1.99004745483398, 0.99007225036621])
    assert close(integrated_loudness(sample_sine(997, 48000, 48000), 48000), -3.01, 0.005)
    assert close(integrated_loudness(loudness_normalize(0.1 * sample_sine(997, 16000, 16000)), 16000), -23.0, 1e-6)
    assert kaldi_fbank_stacked(np.random.default_rng(0).standard_normal(64600)).shape == (201, 160)


def test_ch24_streaming():
    from vdd.stream import window_starts, sprt_thresholds, sprt_step, decision_latency, three_zone, ewma_step
    assert list(window_starts(160000)) == [0, 32000, 64000, 96000] and list(window_starts(30000)) == [0]
    a, b = sprt_thresholds(0.01, 0.01)
    assert close(a, -4.595, 1e-3) and close(b, 4.595, 1e-3)
    assert close(decision_latency(4, 2, 3, 0.06), 8.06, 1e-12)
    assert three_zone(-3, -2.5, 2.6) == "block" and three_zone(0, -2.5, 2.6) == "abstain"
    assert close(ewma_step(ewma_step(None, 2.0), 0.0), 1.4, 1e-12)
    r = np.random.default_rng(1); err = {}
    for rho in (0.0, 0.8):
        wrong = 0
        for _ in range(20000):
            s, n, e = 0, 0, r.normal()
            while True:
                n += 1
                e = rho * e + np.sqrt(1 - rho ** 2) * r.normal() if n > 1 else e
                s, dec = sprt_step(s, -4.5 + 3 * e, a, b)
                if dec != "continue":
                    break
            wrong += dec != "fake"
        err[rho] = wrong / 20000
    assert err[0.0] < 0.005 and 0.02 < err[0.8] < 0.04 and err[0.8] > 5 * err[0.0]   # Ch 24: ~0.3% vs ~3%
    # streaming Mamba step == offline selective scan
    T, D, N = 6, 3, 4
    x, dl = r.normal(size=(T, D)), np.abs(r.normal(size=(T, D)))
    A, Bs, Cs = -np.abs(r.normal(size=(D, N))), r.normal(size=(T, N)), r.normal(size=(T, N))
    y_off, _ = selective_scan(x, dl, A, Bs, Cs, np.ones(D))
    h = np.zeros((D, N))
    for t in range(T):
        y_t, h = mamba_stream_step(h, x[t], dl[t], A, Bs[t], Cs[t], np.ones(D))
        assert np.allclose(y_t, y_off[t])


def test_ch24_reverb_and_splices():
    from vdd.augment import synthetic_rir, schroeder_rt60, cross_segment_mix, abstention_thresholds
    assert close(schroeder_rt60(synthetic_rir(0.5)), 0.500, 0.005)
    y, m = cross_segment_mix(np.zeros(64000), np.ones(64000), np.random.default_rng(0))
    assert m.sum() == 40 and len(m) == 200 and close(y.max(), 1.0, 1e-12)
    bb, ss_ = gaussian_scores(20000, 20000, 3.0, 0); d = 3.0
    tl, th, ab_b, ab_s = abstention_thresholds(d * bb - d * d / 2, d * ss_ - d * d / 2, 0.01, 0.01)
    assert close(tl, -2.533, 1e-3) and close(th, 2.626, 1e-3) and close(ab_b, 0.2551, 1e-4) and close(ab_s, 0.2444, 1e-4)


def test_ch25_operational_metrics():
    bb, ss_ = gaussian_scores(20000, 20000, 3.0, 0); d = 3.0
    raw = fixed_threshold_report(bb, ss_, 0.0)
    assert close(raw["fnr"], 0.50015, 1e-5) and close(raw["accuracy"], 0.74915, 1e-5)
    cal = fixed_threshold_report(d * bb - d * d / 2, d * ss_ - d * d / 2, 0.0)
    assert close(cal["accuracy"], 0.9344, 1e-4) and close(cal["fpr"], 0.06305, 1e-5)
    pf = 1 / (1 + np.exp(np.r_[d * bb - d * d / 2, d * ss_ - d * d / 2])); isf = np.r_[np.zeros(20000), np.ones(20000)]
    assert expected_calibration_error(pf, isf) < 0.005
    assert close(expected_calibration_error(1 / (1 + np.exp(np.r_[bb, ss_])), isf), 0.0742, 1e-3)
    lo, hi = bootstrap_ci(lambda b, s: eer(b, s)[0], bb[:2000], ss_[:2000], n_boot=300)
    assert lo < eer(bb[:2000], ss_[:2000])[0] < hi and close(eer_ci_parametric(0.0655, 2000, 2000), 0.0108, 1e-4)


def test_ch25_frontends_and_peft():
    p = w2v_bert2_params()
    assert p["total"] == 580493120 and p["per_layer"] == 24180288
    assert close((w2v_model_params(1280, 48, 5120, True, "layer")["total"] + p["total"]) / 1e6, 1543.0, 0.1)
    assert wpt_params() == 245760 and close(wpt_params() / p["total"], 0.00042, 1e-5)
    assert 24 * 2 * lora_params(1024, 1024, 8) == 786432
    r = np.random.default_rng(0)
    x, W = r.normal(size=(5, 16)), r.normal(size=(16, 8))
    assert np.allclose(lora_linear(x, W, r.normal(size=(16, 4)), np.zeros((4, 8)), 8.0), x @ W)
    Q = r.normal(size=(4, 8)); Aq, Dq = haar_dwt_rows(Q)
    assert np.allclose((Aq ** 2).sum() + (Dq ** 2).sum(), (Q ** 2).sum())                  # orthonormal
    e = np.array([[1.0, 0.0]]); Wc = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert aam_softmax_loss(e, Wc, np.array([0]), m=0.2) > aam_softmax_loss(e, Wc, np.array([0]), m=0.0)
    assert list(nearest_centroid(np.array([[0.9, 0.1], [0.1, 0.9]]), Wc.T)) == [0, 1]


def test_ch26_localization():
    lab = np.zeros(200, bool); lab[90:110] = True
    g = labels_to_grid(lab, 20, 160)
    assert g.sum() == 3 and len(g) == 25 and list(np.where(g)[0]) == [11, 12, 13]
    pred = np.zeros(25, bool); pred[11:14] = True
    assert segment_f1(pred, g) == 1.0
    pred[11] = False; pred[20] = True
    assert close(segment_f1(pred, g), 2 * 2 / (2 * 2 + 1 + 1), 1e-12)


def test_ch27_provenance():
    from scipy.signal import resample_poly
    from vdd.provenance import ss_embed, ss_detect, sha256_bytes, pcm16_bytes
    r = np.random.default_rng(0)
    x = source_filter_vowel(120, [(700, 80), (1220, 90), (2600, 120)], 16000, 64000)
    x = x / np.max(np.abs(x)) * 0.5 + 0.01 * r.standard_normal(64000)
    y = ss_embed(x, 1234, -30)
    assert close(10 * np.log10(np.mean((y - x) ** 2) / np.mean(x ** 2)), -30.0, 1e-9)
    assert close(ss_detect(y, 1234), 8.04, 0.01) and close(np.sqrt(64000) * 10 ** (-30 / 20), 8.0, 0.01)
    null = [ss_detect(x, k) for k in range(200)]
    assert close(np.std(null), 1.86, 0.01) and close(np.max(np.abs(null)), 5.20, 0.01)
    tel = resample_poly(telephony_bandpass(resample_poly(y, 1, 2), 8000, "nb"), 2, 1)
    assert close(ss_detect(mu_law_decode(mu_law_encode(tel)), 1234), 8.09, 0.01)
    assert sha256_bytes(pcm16_bytes(y)) != sha256_bytes(pcm16_bytes(y + 1 / 32768))
    assert close(ss_detect(np.r_[0.0, y[:-1]], 1234), 5.35, 0.01)                         # Ex 27.2: 1-sample desync


def test_ch25_backends_from_released_code():
    from vdd.backends import (sls_init, sls_forward, sls_params, nes2net_init, nes2net_forward, nes2net_params,
                              bottle2neck_x_init, bottle2neck_x, pellav3_head_init, pellav3_head, pellav3_backend_params)
    r = np.random.default_rng(0)
    # SLS: fc1 input 67·341 = 22,847 fixes the crop at 201 frames; 23.4M back-end parameters
    sp = sls_params()
    assert sp["fc1"] == 22847 * 1024 + 1024 and sp["total"] == 23399429
    lp, gate = sls_forward(0.1 * r.normal(size=(24, 2, 201, 1024)), sls_init(r))
    assert lp.shape == (2, 2) and np.allclose(np.exp(lp).sum(1), 1) and gate.shape == (2, 24)
    assert np.all((gate > 0) & (gate < 1))                       # independent sigmoid gates, not a softmax
    # Nes2Net-X: no 1024->128 reduction, 511,014 parameters with SE ratio 1, T preserved
    np_ = nes2net_params()
    assert np_["per_block"] == 72307 and np_["total"] == 511014
    blk = bottle2neck_x_init(r)
    x = r.normal(size=(2, 128, 30))
    assert bottle2neck_x(x, blk).shape == (2, 128, 30)
    blk["conv3"] = (np.zeros_like(blk["conv3"][0]), np.zeros(128))
    assert np.allclose(bottle2neck_x(x, blk), x)                 # zero last conv -> exact identity (residual)
    assert nes2net_forward(r.normal(size=(2, 40, 1024)), nes2net_init(r)).shape == (2,)
    # Pellav3: the two encoders plus this back end reproduce the released forward-path count exactly
    xl = w2v_model_params(1280, 48, 5120, True, "layer")["total"] - 1280      # minus masked_spec_embed
    wb = w2v_bert2_params()["total"] - 1024
    assert pellav3_backend_params()["total"] == 1105228 and xl + wb + 1105228 == 1544093452
    p = pellav3_head_init(r)
    hx, hw = 0.1 * r.normal(size=(49, 2, 201, 1280)), 0.1 * r.normal(size=(25, 2, 200, 1024))
    mw = np.ones((2, 200)); mw[1, 150:] = 0
    both = pellav3_head(hx, hw, mw, p)
    one = pellav3_head(hx[:, 1:], hw[:, 1:], mw[1:], p)
    assert both.shape == (2,) and close(both[1], one[0], 1e-9)    # no BatchNorm: items are independent


def test_ch24_real_codecs():
    from vdd import codecs
    if not codecs.ffmpeg_ok():
        print("  (skipped: ffmpeg not installed)"); return
    av = codecs.available()
    x = source_filter_vowel(120, [(700, 80), (1220, 90), (2600, 120)], 16000, 32000)
    x = 0.5 * x / np.max(np.abs(x))
    from scipy.signal import resample_poly
    x8 = resample_poly(resample_poly(x, 1, 2), 2, 1)                 # what an 8 kHz channel can carry
    snr = {}
    for k in ("g711_mu", "g711_a", "gsm_fr", "opus_nb"):
        if av[k]:
            y = codecs.codec_roundtrip(x, 16000, codecs.CODECS[k])
            assert y.shape == x.shape
            snr[k] = codecs.snr_db(x8 if codecs.CODECS[k].fs == 8000 else x, y)
    if "g711_mu" in snr and "gsm_fr" in snr:
        assert snr["g711_mu"] > 35 and snr["g711_a"] > 35 and snr["gsm_fr"] < 25   # waveform vs parametric
    y, lost = codecs.packet_loss(x, 16000, 0.1, np.random.default_rng(0))
    assert lost.shape == (100,) and y.shape == x.shape


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    bad = 0
    for f in fns:
        try:
            f(); print("PASS", f.__name__)
        except AssertionError as e:
            bad += 1; print("FAIL", f.__name__, e)
    print(f"\n{len(fns) - bad}/{len(fns)} passed")
    sys.exit(1 if bad else 0)
