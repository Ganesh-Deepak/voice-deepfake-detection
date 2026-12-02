# Voice Deepfake Detection from First Principles

A complete, interactive course for building and understanding voice deepfake (spoofing) detectors: from *"what is a
sample"* through the Fourier transform, mel/LFCC/CQCC features and speech production, to self-supervised encoders
(wav2vec 2.0, XLS-R, MMS, HuBERT, WavLM) and the backends that sit on them (AASIST, MHFA, Conformer + TCM, Mamba,
Mamba-2, Hydra, Gated DeltaNet, XLSR-Mamba, Fake-Mamba and XLSR-MamBo, including the MamBo-3-Hydra-N3 configuration).

It is built in the same "Field Manual" design system as
[Transformers From Scratch](https://github.com/Ganesh-Deepak/transformers-from-scratch) and plugs into the same library
(shared theme, progress and Library switcher), with one deliberate difference: **no study console, focus mode or sprint
timer**. Every section is always on the page; nothing changes state unless the reader moves a control.

## Start here

```bash
python3 -m http.server 8000 --directory course      # then open http://127.0.0.1:8000/
pip install -r requirements.txt                     # numpy, scipy
python tests/test_vdd.py                            # 35 test groups: every number the course computes
```

## What's here

```
course/                 24 chapters + home page (open index.html)
  assets/               style.css, course.js, axes.js, viz.js, fonts/  (vendored design system)
                        widgets.js   this course's 7 interactive figures
                        chapters.js  the outline (order lives here and nowhere else)
                        courses.js   the library registry, with this course added
vdd/                    reference implementation, numpy only, shapes on every line
  dsp.py                sampling, quantization, convolution, filters, DFT/FFT, STFT/ISTFT,
                        mel/linear filterbanks, MFCC, LFCC, CQT, CQCC, deltas, LPC (Levinson)
  metrics.py            EER, DET curves, minDCF/actDCF (ASVspoof 5), Cllr, t-DCF constants
  models.py             conv arithmetic, receptive fields, wav2vec 2.0 frame and parameter counts,
                        attention, attentive pooling, MHFA, TCM attention, Conformer/TCM counts,
                        AASIST shape trace, sinc filters, MFM, losses, Mamba block counts
  ssm.py                ZOH, LTI recurrence = convolution, selective scan, SSD (recurrent = matrix),
                        Hydra quasiseparable mixer (matrix = two shifted scans), Gated DeltaNet
  augment.py            RawBoost (LnL, ISD, SSI) following the released code; logistic calibration/fusion
tests/
  test_vdd.py           asserts every quoted number and every recurrent/parallel equivalence
  check_ui.js           structure, WCAG contrast in both themes, colour-blind-safe axis hues,
                        manifest and link integrity, no raw LaTeX, no hidden-state UI
```

## The curriculum

| Part | Chapters | |
|---|---|---|
| **0 · Sound as Numbers** | 0–7 | Sampling and aliasing, phasors, LTI filters and pre-emphasis, the DFT, windows and the STFT, mel/MFCC, LFCC/CQT/CQCC and phase features, speech production and LPC |
| **I · The Problem** | 8–9 | How TTS, VC, vocoders and codec LMs make fakes (and the imaging artifact derived); ASVspoof 2019/2021/5, In-the-Wild; EER, minDCF, Cllr, t-DCF |
| **II · Building Blocks** | 10–12 | Layouts, norms (BatchNorm's state made explicit), losses (weighted CE, focal, OC-softmax); CNNs, SincNet, LCNN, RawNet2; attention and the transformer layer |
| **III · SSL Frontends** | 13–16 | wav2vec 2.0 in full; XLS-R and MMS with cost tables; HuBERT and WavLM; plugging an encoder into a detector |
| **IV · Backends** | 17–21 | AASIST traced through its code; pooling and MHFA; Conformer and TCM; state space models from S4 to Hydra and Gated DeltaNet; Mamba detectors and XLSR-MamBo |
| **V · Making It Work** | 22–23 | RawBoost, codecs, shortcuts, checkpoint selection, calibration and fusion; the capstone trace and build plan |

Every chapter has worked examples with every number shown, shape annotations on every tensor, about three quiz
questions per major section with explanations of the distractors, 4–6 exercises with solutions, and sources.

## Accuracy policy

- Architecture details come from the primary papers and, where the paper is silent or differs, from the authors'
  released code (AASIST, SSL_Anti-spoofing, tcm_add, XLSR-MamBo) and the public Hugging Face configs. Where code and paper
  differ (for example the XLSR-MamBo input projection order or AASIST's fixed sinc filters), the chapter says which it follows.
- Results tables are copied from the paper that reports them, with the paper named.
- Every number the course computes itself is asserted in `tests/test_vdd.py`; claims that disagreed with the computation
  were corrected to the measured value.

## Deploy (GitHub Pages)

The site is static. In the repository settings, **Pages → Build and deployment → Deploy from a branch → `main` / root**.
The root `index.html` redirects to `course/index.html`, and `.nojekyll` is present. GitHub Pages from a private repository
requires a paid plan; on a free plan, make the repository public first. The course is then served at
`https://ganesh-deepak.github.io/voice-deepfake-detection/`.
