/* ============================================================
   widgets.js — this course's interactive figures, registered into the
   shared VIZ table of viz.js (same theme handling, same rebuild on theme
   change, same control snapshot/restore).

   Colour rule (axes.js): the time hue (--dim-2) only ever means the time
   axis, the frequency hue (--dim-5) only ever means frequency. Everything
   else is ink, accent or stamp.

   Every widget is a pure function of its visible controls: no timers, no
   hidden state, nothing that changes unless the reader moves a control.
   ============================================================ */
(function () {
  if (typeof VIZ === "undefined") return;

  /* ---------- small helpers (SVG that scales to its container) ---------- */
  function svgBox(el, W, H, label) {
    const sv = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label || "" });
    sv.style.width = "100%"; sv.style.height = "auto"; sv.style.display = "block"; sv.style.maxWidth = W + "px"; sv.style.margin = "0 auto";
    el.appendChild(sv);
    return sv;
  }
  function line(sv, pts, col, w, dash) {
    const d = pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" ");
    const a = { d, fill: "none", stroke: col, "stroke-width": w || 1.6 };
    if (dash) a["stroke-dasharray"] = dash;
    return sv.appendChild(svgEl("path", a));
  }
  function rect(sv, x, y, w, h, fill, op) {
    return sv.appendChild(svgEl("rect", { x, y, width: Math.max(0, w), height: Math.max(0, h), fill, "fill-opacity": op == null ? 1 : op }));
  }
  function dot(sv, x, y, r, col) { return sv.appendChild(svgEl("circle", { cx: x, cy: y, r, fill: col })); }
  function txt(sv, x, y, s, col, anchor, size) { return svgText(sv, x, y, s, col, { anchor: anchor || "start", size: size || 11 }); }
  function axes(sv, x0, y0, x1, y1) {
    line(sv, [[x0, y1], [x1, y1]], C.grid, 1);
    line(sv, [[x0, y0], [x0, y1]], C.grid, 1);
  }
  function readout(el) {
    const d = document.createElement("div");
    d.style.cssText = "margin-top:10px;font-family:var(--mono);font-size:12.5px;color:var(--ink-2);line-height:1.75";
    el.appendChild(d);
    return d;
  }
  function select(row, label, options, val, onchange) {
    const l = document.createElement("label");
    l.innerHTML = `${label} <select>${options.map(o => `<option value="${o[0]}"${String(o[0]) === String(val) ? " selected" : ""}>${o[1]}</option>`).join("")}</select>`;
    row.appendChild(l);
    const s = l.querySelector("select");
    s.onchange = () => onchange(s.value);
    return s;
  }
  const TIME = () => C.axis.time, FREQ = () => C.axis.headdim;
  /* Draw at the container's real width (clamped), so text keeps its size on
     phones instead of being scaled down with a fixed-width viewBox. */
  const widthOf = host => Math.max(330, Math.min(860, Math.round(host.clientWidth || 640)));
  const fmt = (v, d = 1) => Number(v).toFixed(d);

  /* ======================================================
     1. alias — sampling a cosine; what the samples imply
     ====================================================== */
  function vizAlias(el) {
    panel(el, "Sampling and aliasing",
      "A cosine at f (thin line) sampled at fs (dots). The thick line is the lowest-frequency cosine through the same dots: what any reconstruction will hear.");
    const row = ctlRow(el);
    let f = 7, fs = 10;
    slider(row, "f (Hz)", 1, 30, f, v => { f = v; draw(); });
    slider(row, "fs (Hz)", 4, 40, fs, v => { fs = v; draw(); });
    const host = document.createElement("div"); el.appendChild(host);
    const out = readout(el);
    function draw() {
      host.innerHTML = "";
      const W = widthOf(host), H = 200, x0 = 36, x1 = W - 10, yc = 100, A = 70, dur = 1.0;
      const sv = svgBox(host, W, H, "sampled cosine");
      axes(sv, x0, 20, x1, 180);
      line(sv, [[x0, yc], [x1, yc]], C.grid, 1, "3 3");
      const X = t => x0 + (x1 - x0) * t / dur;
      const r = ((f % fs) + fs) % fs, fa = Math.min(r, fs - r);
      const pts = [], pa = [];
      for (let i = 0; i <= 600; i++) { const t = i / 600 * dur; pts.push([X(t), yc - A * Math.cos(2 * Math.PI * f * t)]); pa.push([X(t), yc - A * Math.cos(2 * Math.PI * fa * t)]); }
      line(sv, pts, C.fainter, 1.1);
      line(sv, pa, C.accent, 2.6);
      for (let n = 0; n / fs <= dur + 1e-9; n++) { const t = n / fs; dot(sv, X(t), yc - A * Math.cos(2 * Math.PI * f * t), 4, TIME()); }
      txt(sv, x0, 14, "time (s) →", TIME());
      txt(sv, x1, 196, "1.0 s", C.faint, "end", 10);
      const ok = f < fs / 2;
      out.innerHTML = `Nyquist = fs/2 = <b>${fmt(fs / 2)}</b> Hz. ` + (ok
        ? `f = ${f} Hz is below it: the samples pin down the cosine uniquely (alias = f).`
        : `f = ${f} Hz is above it: the samples are identical to a <b>${fmt(fa)} Hz</b> cosine. ` +
          `Fold: ${f} mod ${fs} = ${fmt(r)}; min(${fmt(r)}, ${fs} − ${fmt(r)}) = ${fmt(fa)} Hz.`);
    }
    draw();
  }

  /* ======================================================
     2. dft — magnitude spectrum, leakage and windows
     ====================================================== */
  function vizDFT(el) {
    panel(el, "DFT of a sampled cosine: bins, leakage, windows",
      "N = 64 samples at fs = 64 Hz, so bin k sits at exactly k Hz. Move f off a bin centre and watch energy leak into every bin.");
    const row = ctlRow(el);
    let f10 = 100, win = "rect";
    slider(row, "f × 10 (Hz)", 10, 300, f10, v => { f10 = v; draw(); });
    select(row, "window", [["rect", "rectangular"], ["hann", "Hann"], ["hamming", "Hamming"]], win, v => { win = v; draw(); });
    const host = document.createElement("div"); el.appendChild(host);
    const out = readout(el);
    function draw() {
      host.innerHTML = "";
      const N = 64, f = f10 / 10;
      const w = n => win === "hann" ? 0.5 - 0.5 * Math.cos(2 * Math.PI * n / N) : win === "hamming" ? 0.54 - 0.46 * Math.cos(2 * Math.PI * n / N) : 1;
      const x = []; for (let n = 0; n < N; n++) x.push(Math.cos(2 * Math.PI * f * n / N) * w(n));
      const K = N / 2 + 1, mag = [];
      for (let k = 0; k < K; k++) { let re = 0, im = 0; for (let n = 0; n < N; n++) { re += x[n] * Math.cos(2 * Math.PI * k * n / N); im -= x[n] * Math.sin(2 * Math.PI * k * n / N); } mag.push(Math.hypot(re, im)); }
      const peak = Math.max(...mag), dbv = mag.map(m => 20 * Math.log10(Math.max(m / peak, 1e-6)));
      const W = widthOf(host), H = 300, x0 = 44, x1 = W - 10;
      const sv = svgBox(host, W, H, "DFT magnitude");
      // time panel
      const yt = 60, At = 40, Xt = n => x0 + (x1 - x0) * n / (N - 1);
      line(sv, [[x0, yt], [x1, yt]], C.grid, 1, "3 3");
      for (let n = 0; n < N; n++) { line(sv, [[Xt(n), yt], [Xt(n), yt - At * x[n]]], C.fainter, 1); dot(sv, Xt(n), yt - At * x[n], 2.2, TIME()); }
      txt(sv, x0, 12, "x[n]·w[n], n = 0…63  (time →)", TIME());
      // spectrum panel, dB from 0 to -80
      const y0 = 130, y1 = 280, Y = d => y0 + (y1 - y0) * Math.min(1, -d / 80), bw = (x1 - x0) / K;
      axes(sv, x0, y0, x1, y1);
      for (const d of [0, -20, -40, -60, -80]) { txt(sv, x0 - 4, Y(d) + 4, String(d), C.faint, "end", 9); line(sv, [[x0, Y(d)], [x1, Y(d)]], C.grid, .6, "2 4"); }
      for (let k = 0; k < K; k++) rect(sv, x0 + k * bw + 1, Y(dbv[k]), bw - 2, y1 - Y(dbv[k]), FREQ(), .85);
      txt(sv, x0, y0 - 8, "|X[k]| in dB re peak, k = 0…32  (frequency →)", FREQ());
      const frac = mag.map(m => m * m), tot = frac.reduce((a, b) => a + b, 0);
      const k0 = Math.round(f), near = (frac[Math.floor(f)] + (Math.ceil(f) !== Math.floor(f) ? frac[Math.ceil(f)] : 0)) / tot;
      out.innerHTML = `f = ${fmt(f)} Hz, bin spacing fs/N = 1 Hz. Nearest bin k = ${k0}. ` +
        `Share of energy in the bin(s) touching f: <b>${(100 * near).toFixed(1)}%</b>. ` +
        `Highest bin more than 3 bins away: <b>${fmt(Math.max(...dbv.filter((_, k) => Math.abs(k - f) > 3)), 1)} dB</b>.`;
    }
    draw();
  }

  /* ======================================================
     3. stft — framing arithmetic and the output shape
     ====================================================== */
  function vizSTFT(el) {
    panel(el, "Framing a waveform into an STFT",
      "Choose the analysis parameters. Every frame is win_length samples, windowed, zero-padded to n_fft, transformed. center=True pads n_fft/2 on both ends.");
    const row = ctlRow(el);
    let ms = 100, win = 400, hop = 160, nfft = 512, center = true;
    slider(row, "duration (ms)", 30, 300, ms, v => { ms = v; draw(); });
    select(row, "win_length", [[320, "320 (20 ms)"], [400, "400 (25 ms)"], [512, "512 (32 ms)"]], win, v => { win = +v; if (nfft < win) nfft = 512; draw(); });
    select(row, "hop", [[80, "80 (5 ms)"], [160, "160 (10 ms)"], [200, "200 (12.5 ms)"], [320, "320 (20 ms)"]], hop, v => { hop = +v; draw(); });
    select(row, "n_fft", [[512, "512"], [1024, "1024"]], nfft, v => { nfft = +v; draw(); });
    toggle(row, "center", center, v => { center = v; draw(); });
    const host = document.createElement("div"); el.appendChild(host);
    const out = readout(el);
    function draw() {
      host.innerHTML = "";
      const fs = 16000, N = Math.round(fs * ms / 1000);
      const T = center ? 1 + Math.floor(N / hop) : Math.max(0, 1 + Math.floor((N - win) / hop));
      const K = nfft / 2 + 1;
      const W = widthOf(host), x0 = 20, x1 = W - 20;
      const pad = center ? nfft / 2 : 0, span = N + 2 * pad;
      const X = s => x0 + (x1 - x0) * (s + pad) / span;
      const show = Math.min(T, 24), H = 70 + show * 9;
      const sv = svgBox(host, W, H, "frames");
      rect(sv, X(0), 30, X(N) - X(0), 14, C.cell, 1);
      if (center) { rect(sv, X(-pad), 30, X(0) - X(-pad), 14, C.grid, .5); rect(sv, X(N), 30, X(N + pad) - X(N), 14, C.grid, .5); }
      txt(sv, X(0), 24, `${N} samples`, TIME());
      for (let t = 0; t < show; t++) {
        const c = center ? t * hop - pad + (nfft - win) / 2 : t * hop;   // window start within padded coords
        const y = 54 + t * 9;
        rect(sv, X(c), y, X(c + win) - X(c), 6, TIME(), .55);
      }
      if (T > show) txt(sv, x0, H - 4, `… ${T - show} more frames`, C.faint);
      out.innerHTML = `T = ${center ? `1 + ⌊N / hop⌋ = 1 + ⌊${N} / ${hop}⌋` : `1 + ⌊(N − win) / hop⌋ = 1 + ⌊(${N} − ${win}) / ${hop}⌋`} = <b>${T}</b> frames · ` +
        `K = n_fft/2 + 1 = <b>${K}</b> bins · bin spacing ${fmt(fs / nfft, 2)} Hz · frame rate ${fmt(fs / hop, 1)} Hz<br>` +
        `STFT shape <b>(K, T) = (${K}, ${T})</b>, complex; overlap ${win - hop > 0 ? win - hop : 0} samples (${fmt(Math.max(0, 100 * (win - hop) / win), 0)}%).`;
    }
    draw();
  }

  /* ======================================================
     4. melfb — the mel (or linear) filterbank matrix
     ====================================================== */
  function vizMelFB(el) {
    panel(el, "Triangular filterbanks: mel vs linear",
      "Each triangle is one row of the (M, K) matrix that multiplies a power spectrum. Mel spends its filters on low frequencies; linear (LFCC) spaces them evenly.");
    const row = ctlRow(el);
    let M = 40, nfft = 512, scale = "mel";
    slider(row, "filters M", 8, 128, M, v => { M = v; draw(); });
    select(row, "n_fft", [[256, "256"], [512, "512"], [1024, "1024"]], nfft, v => { nfft = +v; draw(); });
    select(row, "scale", [["mel", "mel (HTK)"], ["linear", "linear"]], scale, v => { scale = v; draw(); });
    const host = document.createElement("div"); el.appendChild(host);
    const out = readout(el);
    const mel = f => 2595 * Math.log10(1 + f / 700), imel = m => 700 * (Math.pow(10, m / 2595) - 1);
    function draw() {
      host.innerHTML = "";
      const fs = 16000, K = nfft / 2 + 1;
      const edges = [];
      for (let i = 0; i < M + 2; i++) edges.push(scale === "mel" ? imel(mel(fs / 2) * i / (M + 1)) : (fs / 2) * i / (M + 1));
      const W = widthOf(host), H = 190, x0 = 30, x1 = W - 10, y0 = 30, y1 = 160;
      const sv = svgBox(host, W, H, "filterbank");
      axes(sv, x0, y0, x1, y1);
      const X = f => x0 + (x1 - x0) * f / (fs / 2);
      let empty = 0;
      for (let m = 0; m < M; m++) {
        const lo = edges[m], c = edges[m + 1], hi = edges[m + 2];
        let nz = 0;
        for (let k = 0; k < K; k++) { const f = k * fs / nfft; if (f > lo && f < hi) nz++; }
        if (nz === 0) empty++;
        line(sv, [[X(lo), y1], [X(c), y0], [X(hi), y1]], nz === 0 ? C.danger : FREQ(), nz === 0 ? 2 : 1.1);
      }
      for (let k = 0; k < K; k += Math.max(1, Math.round(K / 64))) line(sv, [[X(k * fs / nfft), y1], [X(k * fs / nfft), y1 + 4]], C.fainter, 1);
      txt(sv, x0, y0 - 10, "frequency (Hz) →", FREQ());
      txt(sv, x0, 178, "0", C.faint, "middle", 10); txt(sv, X(4000), 178, "4000", C.faint, "middle", 10); txt(sv, x1, 178, "8000", C.faint, "end", 10);
      const w0 = edges[2] - edges[0], wl = edges[M + 1] - edges[M - 1];
      out.innerHTML = `Matrix shape <b>(M, K) = (${M}, ${K})</b>. First filter spans ${fmt(w0, 1)} Hz, last spans ${fmt(wl, 1)} Hz ` +
        `(FFT bins are ${fmt(fs / nfft, 2)} Hz apart). ` + (empty ? `<b style="color:var(--stop)">${empty} filter(s) contain no FFT bin centre</b>: their output is always 0, and log(0) needs an epsilon.` : "Every filter covers at least one bin centre.");
    }
    draw();
  }

  /* ======================================================
     5. w2v — the conv feature encoder, layer by layer
     ====================================================== */
  function vizW2V(el) {
    panel(el, "The wav2vec 2.0 feature encoder: samples to frames",
      "Seven 1-D convolutions, 512 channels each. Every layer: L_out = ⌊(L_in − k) / s⌋ + 1. Shared by wav2vec 2.0, XLS-R, MMS, HuBERT and WavLM.");
    const row = ctlRow(el);
    let n = 64600;
    select(row, "input", [[400, "400 samples (25 ms)"], [16000, "16000 (1 s)"], [64600, "64600 (AASIST crop)"], [66800, "66800 (MamBo crop)"], [160000, "160000 (10 s)"]], n, v => { n = +v; draw(); });
    const host = document.createElement("div"); el.appendChild(host);
    const out = readout(el);
    const KS = [10, 3, 3, 3, 3, 2, 2], SS = [5, 2, 2, 2, 2, 2, 2];
    function draw() {
      host.innerHTML = "";
      const L = [n];
      KS.forEach((k, i) => L.push(Math.floor((L[i] - k) / SS[i]) + 1));
      const W = widthOf(host), narrow = W < 500, H = 8 * 30 + 16, x0 = narrow ? 100 : 150, x1 = W - (narrow ? 118 : 80), fs = narrow ? 10 : 11;
      const sv = svgBox(host, W, H, "conv encoder lengths");
      const lg = v => Math.log10(Math.max(v, 1));
      L.forEach((v, i) => {
        const y = 10 + i * 30, w = (x1 - x0) * lg(v) / lg(n);
        txt(sv, 4, y + 14, i === 0 ? "waveform" : `conv${i - 1} k${KS[i - 1]} s${SS[i - 1]}`, C.dim, "start", fs);
        rect(sv, x0, y + 2, w, 16, TIME(), .7);
        txt(sv, x0 + w + 5, y + 15, (i === 0 ? "(B, " : "(B, 512, ") + v + ")", C.fg, "start", fs);
      });
      out.innerHTML = `Bar length is log-scaled. Total stride 5·2⁶ = <b>320 samples = 20 ms</b>; receptive field <b>400 samples = 25 ms</b>. ` +
        `${n} samples → <b>T = ${L[7]}</b> frames; then the feature projection maps (B, ${L[7]}, 512) → (B, ${L[7]}, 1024) for a 24-layer Large model.`;
    }
    draw();
  }

  /* ======================================================
     6. ssm — memory of a discretised state: exp(ΔA)^l
     ====================================================== */
  function vizSSM(el) {
    panel(el, "How a state space model remembers",
      "One state channel with A < 0. After discretisation the state is multiplied by Ā = exp(ΔA) every step, so an input l steps ago is weighted by Ā^l. Selective models choose Δ per token.");
    const row = ctlRow(el);
    let a10 = 10, dlog = -10;
    slider(row, "−A × 10", 1, 50, a10, v => { a10 = v; draw(); });
    slider(row, "log₂ Δ × 4", -24, 8, dlog, v => { dlog = v; draw(); });
    const host = document.createElement("div"); el.appendChild(host);
    const out = readout(el);
    function draw() {
      host.innerHTML = "";
      const A = -a10 / 10, dt = Math.pow(2, dlog / 4), Ab = Math.exp(dt * A), Bb = (Ab - 1) / A;
      const W = widthOf(host), H = 200, x0 = 40, x1 = W - 10, y0 = 20, y1 = 170, Lmax = 100;
      const sv = svgBox(host, W, H, "state memory kernel");
      axes(sv, x0, y0, x1, y1);
      const pts = [];
      for (let l = 0; l <= Lmax; l++) pts.push([x0 + (x1 - x0) * l / Lmax, y1 - (y1 - y0) * Math.pow(Ab, l)]);
      line(sv, pts, C.accent, 2.4);
      txt(sv, x0, 14, "weight on the input l steps ago, Ā^l", C.fg);
      txt(sv, x1, 190, "l = 100 steps", C.faint, "end", 10);
      txt(sv, x0, 190, "l = 0  (steps back in time →)", TIME(), "start", 10);
      const half = Ab < 1 ? Math.log(0.5) / Math.log(Ab) : Infinity;
      out.innerHTML = `A = ${fmt(A, 1)}, Δ = ${dt.toPrecision(3)} → Ā = exp(ΔA) = <b>${Ab.toFixed(4)}</b>, B̄ = (Ā − 1)/A = ${Bb.toPrecision(3)}. ` +
        `Half-life: <b>${isFinite(half) ? fmt(half, 1) : "∞"}</b> steps. Small Δ: the state barely changes (long memory, the token is mostly ignored). ` +
        `Large Δ: Ā → 0 (the state resets to the current token).`;
    }
    draw();
  }

  /* ======================================================
     7. det — two score distributions, a threshold, EER and DCF
     ====================================================== */
  function vizDET(el) {
    panel(el, "Scores, thresholds, EER and DCF",
      "Bona fide scores ~ N(d′, 1), spoof scores ~ N(0, 1). Accept as bona fide when score ≥ τ. Move τ; the EER is where the two error rates meet.");
    const row = ctlRow(el);
    let d10 = 30, t10 = 15;
    slider(row, "separation d′ × 10", 0, 60, d10, v => { d10 = v; draw(); });
    slider(row, "threshold τ × 10", -30, 90, t10, v => { t10 = v; draw(); });
    const host = document.createElement("div"); el.appendChild(host);
    const out = readout(el);
    const erf = x => { const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + 0.3275911 * x); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return s * y; };
    const Phi = x => 0.5 * (1 + erf(x / Math.SQRT2));
    function draw() {
      host.innerHTML = "";
      const d = d10 / 10, tau = t10 / 10;
      const W = widthOf(host), H = 210, x0 = 20, x1 = W - 10, y0 = 20, y1 = 170, lo = -4, hi = 10;
      const X = s => x0 + (x1 - x0) * (s - lo) / (hi - lo), pdf = (s, m) => Math.exp(-0.5 * (s - m) * (s - m)) / Math.sqrt(2 * Math.PI);
      const Y = p => y1 - (y1 - y0) * p / 0.42;
      const sv = svgBox(host, W, H, "score distributions");
      axes(sv, x0, y0, x1, y1);
      const fill = (m, from, to, col) => { const p = [[X(from), y1]]; for (let s = from; s <= to; s += 0.05) p.push([X(s), Y(pdf(s, m))]); p.push([X(to), y1]); sv.appendChild(svgEl("path", { d: "M" + p.map(q => q.join(" ")).join(" L") + " Z", fill: col, "fill-opacity": .3 })); };
      fill(0, tau, hi, C.danger); fill(d, lo, tau, C.stamp);
      const cs = (m, col) => { const p = []; for (let s = lo; s <= hi; s += 0.05) p.push([X(s), Y(pdf(s, m))]); line(sv, p, col, 2); };
      cs(0, C.danger); cs(d, C.ok);
      line(sv, [[X(tau), y0 - 6], [X(tau), y1]], C.accent, 2, "5 3");
      txt(sv, X(0), Y(0.4) - 4, "spoof", C.danger, "middle"); txt(sv, X(d), Y(0.4) - 4, "bona fide", C.ok, "middle");
      txt(sv, X(tau) + 4, y0, "τ", C.accent);
      txt(sv, x1, 192, "score →", C.faint, "end", 10);
      const pm = Phi(tau - d), pf = 1 - Phi(tau), beta = 1.9;
      out.innerHTML = `P<sub>miss</sub> (bona fide rejected) = <b>${(100 * pm).toFixed(2)}%</b> · P<sub>fa</sub> (spoof accepted) = <b>${(100 * pf).toFixed(2)}%</b> · ` +
        `DCF = β·P<sub>miss</sub> + P<sub>fa</sub> = 1.9·${pm.toFixed(4)} + ${pf.toFixed(4)} = <b>${(beta * pm + pf).toFixed(4)}</b><br>` +
        `EER for this d′ = Φ(−d′/2) = <b>${(100 * Phi(-d / 2)).toFixed(2)}%</b>, reached at τ = d′/2 = ${fmt(d / 2, 2)}.`;
    }
    draw();
  }

  Object.assign(VIZ, { alias: vizAlias, dft: vizDFT, stft: vizSTFT, melfb: vizMelFB, w2v: vizW2V, ssm: vizSSM, det: vizDET });
})();
