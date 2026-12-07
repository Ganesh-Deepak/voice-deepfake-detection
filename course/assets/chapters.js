/* Single source of truth for the course outline.
   Used by index.html (roadmap + progress) and by every chapter (prev/next nav
   and the sidebar). Order here IS the dependency order: each chapter uses what
   the previous one built. */

/* This course's identity in the library (docs/PLATFORM.md in
   transformers-from-scratch). course.js reads it for the masthead, the
   progress key and the Library switcher. */
const COURSE = {
  slug: "voicedd",
  title: "Voice Deepfake <i>Detection</i>",
  store: "voicedd-progress-v1",
};

const PARTS = [
  {
    n: "Part 0", t: "Sound as Numbers",
    d: "Signal processing from zero: every feature a detector has ever used, derived and computed",
    ch: [
      { id: "00", f: "ch00-sampling.html", t: "Sound, Sampling and Quantization",
        s: "Pressure to integers: Nyquist, aliasing, bit depth, the 6 dB per bit rule, decibels", tag: "80 min" },
      { id: "01", f: "ch01-sinusoids.html", t: "Sinusoids, Phasors and Complex Numbers",
        s: "Why every audio tool thinks in e^(jωn): frequency, phase, and the inner product", tag: "70 min" },
      { id: "02", f: "ch02-filters.html", t: "Convolution, Filters and LTI Systems",
        s: "Impulse responses, FIR and IIR, frequency response, pre-emphasis, and why a CNN is a filter bank", tag: "85 min" },
      { id: "03", f: "ch03-dft.html", t: "The Discrete Fourier Transform",
        s: "Derived as a change of basis: bins, symmetry, leakage, zero padding, the FFT, Parseval", tag: "95 min" },
      { id: "04", f: "ch04-stft.html", t: "Windows, Frames and the STFT",
        s: "Framing arithmetic, Hann vs Hamming, the time-frequency trade-off, spectrograms and their shapes", tag: "90 min" },
      { id: "05", f: "ch05-mel-mfcc.html", t: "Mel Filterbanks, Log-Mel and MFCC",
        s: "The mel scale, the filterbank matrix, log compression, the DCT, deltas and CMVN", tag: "85 min" },
      { id: "06", f: "ch06-lfcc-cqcc.html", t: "LFCC, CQT, CQCC and Countermeasure Features",
        s: "Why anti-spoofing went linear and constant-Q: the features that beat MFCC on fakes", tag: "90 min" },
      { id: "07", f: "ch07-speech.html", t: "Speech Production: Source, Filter, Pitch and LPC",
        s: "Glottal source, vocal tract, formants, linear prediction: what a fake has to get right", tag: "75 min" },
    ]
  },
  {
    n: "Part I", t: "The Problem",
    d: "What attackers build, and how detectors are scored",
    ch: [
      { id: "08", f: "ch08-deepfakes.html", t: "How Voice Deepfakes Are Made",
        s: "TTS, voice conversion, neural vocoders, codec language models, and the artifacts each leaves", tag: "75 min" },
      { id: "09", f: "ch09-metrics.html", t: "Datasets, Protocols and Metrics",
        s: "ASVspoof 2019, 2021 and 5, In-the-Wild; EER, t-DCF, minDCF and Cllr derived and computed", tag: "90 min" },
    ]
  },
  {
    n: "Part II", t: "Neural Building Blocks",
    d: "The layers every detector is assembled from, with every shape traced",
    ch: [
      { id: "10", f: "ch10-nn.html", t: "Neural Network Mechanics for Audio",
        s: "Linear layers, activations, BatchNorm vs LayerNorm, cross-entropy, weighted CE, focal loss, AdamW", tag: "85 min" },
      { id: "11", f: "ch11-cnn.html", t: "Convolutional Networks for Audio",
        s: "Conv1d/2d shape arithmetic, receptive fields, SincNet, ResNet, SE, LCNN's max-feature-map, RawNet2", tag: "95 min" },
      { id: "12", f: "ch12-transformer.html", t: "Attention and the Transformer Layer",
        s: "Self-attention from scratch, multi-head reshapes, positional schemes, pre/post-norm, FFN, class tokens", tag: "95 min" },
    ]
  },
  {
    n: "Part III", t: "Self-Supervised Frontends",
    d: "The pre-trained encoders that turned anti-spoofing around",
    ch: [
      { id: "13", f: "ch13-wav2vec2.html", t: "wav2vec 2.0: The Template",
        s: "The 7-layer conv encoder, 20 ms frames, masking, product quantization, the contrastive loss", tag: "100 min" },
      { id: "14", f: "ch14-xlsr-mms.html", t: "XLS-R and MMS: Scaling Across Languages",
        s: "300M to 2B parameters, 128 to 1,406 languages: what changed, what did not, and what it costs", tag: "60 min" },
      { id: "15", f: "ch15-hubert-wavlm.html", t: "HuBERT and WavLM: Predicting Hidden Units",
        s: "k-means targets, masked prediction, gated relative position bias, denoising by utterance mixing", tag: "85 min" },
      { id: "16", f: "ch16-ssl-frontend.html", t: "Plugging an SSL Encoder into a Detector",
        s: "Hidden-state stacks, layer weighting, fine-tuning, layer-wise learning rates, memory and compute", tag: "75 min" },
    ]
  },
  {
    n: "Part IV", t: "Backends",
    d: "Everything that turns a frame sequence into one score",
    ch: [
      { id: "17", f: "ch17-aasist.html", t: "Graph Attention and AASIST",
        s: "Graphs from spectro-temporal maps, GAT, HS-GAL, master nodes, max graph operation, SSL-AASIST", tag: "100 min" },
      { id: "18", f: "ch18-pooling-mhfa.html", t: "Pooling Backends: Statistics, Attentive, MHFA",
        s: "From mean pooling to multi-head factorized attentive pooling over every SSL layer", tag: "75 min" },
      { id: "19", f: "ch19-conformer-tcm.html", t: "Conformer and Temporal-Channel Modeling",
        s: "Macaron FFNs, the convolution module, XLSR-Conformer, and TCM's head tokens", tag: "90 min" },
      { id: "20", f: "ch20-ssm.html", t: "State Space Models: S4 to Mamba-2, Hydra and Gated DeltaNet",
        s: "Continuous systems, discretization, selective scans, SSD, quasiseparable mixers, the delta rule; every state explicit", tag: "120 min" },
      { id: "21", f: "ch21-mamba-detectors.html", t: "Mamba Detectors: XLSR-Mamba, Fake-Mamba, XLSR-MamBo",
        s: "Bidirectional strategies, hybrid SSM-attention topologies, and MamBo-3-Hydra-N3 traced end to end", tag: "90 min" },
    ]
  },
  {
    n: "Part V", t: "Making It Work",
    d: "Training that generalizes, and the whole pipeline in one trace",
    ch: [
      { id: "22", f: "ch22-training.html", t: "Training, Augmentation and Generalization",
        s: "RawBoost derived, codec and channel effects, shortcuts like silence, calibration, fusion, partial spoofs", tag: "90 min" },
      { id: "23", f: "ch23-capstone.html", t: "Capstone: Every Tensor from Waveform to Score",
        s: "One utterance through XLS-R and four backends, with every shape, parameter count and FLOP", tag: "3-6 hrs" },
    ]
  },
  {
    n: "Part VI", t: "Production and the 2026 Frontier",
    d: "Phone channels, streaming decisions, fixed-threshold evaluation, new front ends, localisation and provenance",
    ch: [
      { id: "24", f: "ch24-telephony-streaming.html", t: "Telephony, Codecs and Streaming Detection",
        s: "G.711 to EVS, A-law, 20 Hz high-pass, BS.1770 loudness, reverberation, windowed scoring, EWMA and SPRT with explicit state, three-zone decisions", tag: "90 min" },
      { id: "25", f: "ch25-frontends-peft-eval.html", t: "Evaluation Reality, New Front Ends and Efficient Tuning",
        s: "2026 benchmarks read critically, metrics at a fixed threshold, ECE and intervals, w2v-BERT 2.0 counted exactly, LoRA, wavelet prompts, source attribution", tag: "100 min" },
      { id: "26", f: "ch26-localization-xai.html", t: "Partial Spoofs, Localisation and Explanations",
        s: "Neural speech edits, frame labels and grids, Fake-F1, top-k pooling, cross-segment mixing, occlusion and sub-band ablation with faithfulness tests", tag: "80 min" },
      { id: "27", f: "ch27-provenance-regulation.html", t: "Watermarks, Provenance and Regulation",
        s: "A spread-spectrum watermark as a hypothesis test, AudioSeal and WavMark, C2PA hashing, EU AI Act Article 50, California's AI Transparency Act, defence in depth", tag: "75 min" },
    ]
  },
];

/* flat list for prev/next */
const CHAPTERS = PARTS.flatMap(p => p.ch);
