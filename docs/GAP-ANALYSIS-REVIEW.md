# Review of the December 2026 Gap Analysis

The gap analysis *"Voice Deepfake Detection: Repository Audit, Gap Analysis & Specialist SOTA Guide (December 2026)"*
motivated Part VI of this course (Chapters 24–27) and most of the new reference code. This document records what we checked
against primary sources, what we corrected, and what we deliberately did not adopt. Checked on 7 December 2026.

**Overall verdict.** The diagnosis is right. The course stopped at ASVspoof-style evaluation, and it lacked telephony channels,
streaming decisions, fixed-threshold metrics, w2v-BERT 2.0, parameter-efficient tuning, partial-spoof localisation and provenance.
Most of the headline numbers do trace to real papers. Several claims, however, are stronger than their sources:

- a few come from vendor reports or aggregator pages rather than primary results;
- one evaluation feature (Elo) is not in the paper it is attributed to;
- the regulatory dates are simplified in a way that matters.

## 1. Claims verified against primary sources

| Claim | Source checked | Status |
|---|---|---|
| Speech DF Arena: XLSR+SLS 13.84% average / 15.68% pooled EER; XLSR-Mamba 20.12% pooled | Dowerah et al., arXiv:2509.02859 | ✔ (XLSR-Mamba's *average* is 14.21%, close to SLS; only its pooled EER is far worse) |
| Reverberation pushes XLSR+SLS and TCM to about 27% EER; overlap hurts TCM (27.32%) | ibid., Table 4: 18.76 → 27.02, 18.85 → 27.78 | ✔ |
| Podonos set: 4,524 clips, 2,262 / 2,262, VCTK / LJ Speech / LibriTTS, 6 formats, default thresholds | ARCAS report, arXiv:2611.27215 | ✔ (see the caveats in §2) |
| Podonos telephony tracks: G.711 μ/A, AMR-NB 12.2, G.729, GSM-FR; EVS-WB 24.4/13.2, AMR-WB 23.85/12.65 | ibid. | ✔ as a *track definition*; no telephony results had been published |
| VoxENES: MP3 raises AST-ASVspoof5 EER from 26.7% to 48.4%; AASIST2 57.86% | arXiv:2607.11706 | ✔ |
| w2v-BERT 2.0: ~600M parameters, 4.5M hours, 143+ languages, 80-bin fbank stacked to 160-d, 24 Conformer layers | Seamless paper (arXiv:2312.05187) and the HF config | ✔; we count exactly 580,493,120 parameters (`w2v_bert2_params`) |
| Pellav3: XLS-R 1B (49 states) + w2v-BERT 2.0 (25 states), 256-d Res2 branches, concatenated to 512, ASP, Linear(1024, 1), 1.54B parameters | HF model card | ✔; the parameter count is consistent with 962.5M + 580.5M |
| Pellav3 preprocessing: DC removal, 20 Hz zero-phase 2nd-order HPF, −23 LUFS, 4 s windows every 2 s | HF model card | ✔ |
| WPT: frozen w2v-BERT 2.0, under 1% of parameters trained, 1.96% / 1.04% EER, 87% / 96% relative reductions | UZH-CL, arXiv:2610.08844 | ✔ (6th and 3rd place on the two tracks) |
| PartialEdit: VoiceCraft / SSR-Speech edits, 20 ms labels, 160 ms evaluation grid, cross-segment mixing at 0.2 | arXiv:2611.26903 | ✔ |
| Nes2Net: about 87% lower back-end compute | arXiv:2504.05657 | ✔ |
| Kumar et al.: WavLM-Large + LoRA, conditional AAM + centre loss, 0.49% EER / 0.09 minDCF on ASVspoof 5, ~99% attribution, 12-sample centroids | Interspeech 2026 abstract | ✔ from the abstract only; the full paper was not checked |
| ASVspoof 5: neural codecs among the hardest conditions | TASLP overview, arXiv:2601.03944 | ✔ (EnCodec and EnCodec+MP3 are hardest, then 8 kHz codecs) |
| AudioSeal sample-level localisation; WavMark below 0.5% BER over common attacks | arXiv:2401.17264, arXiv:2308.12770 | ✔ (WavMark: 0.48% averaged over 10 attacks, 32 bit/s) |

## 2. Claims corrected, qualified or not adopted

1. **"Speech DF Arena uses pairwise Elo ratings (K = 32, init 1500)."** Not found in arXiv:2509.02859, which reports per-dataset,
   average and pooled EER. We did not implement `elo_update`. Elo also assumes pairwise "matches"; detectors are not compared that
   way in the paper.

2. **The Podonos results table.** Treat it as a claim, not a measurement:
   - The detailed description comes from a technical report by Neural Defend, whose own system tops the table.
   - Commercial systems submitted their own predictions.
   - VCTK, one of the real-speech sources, is also the source corpus of ASVspoof 2019 LA, so academic models trained there have seen
     its speakers. That is not "out of domain" for the real class.

   We verified the aggregate statement that 9 of the 11 downloadable systems scored 47.63–62.89% accuracy. We did not reproduce the
   per-vendor rows, latencies or FPR/FNR values, so the course does not quote them.

3. **"AASIST2 at 57.86% EER is actively inverting predictions because it memorised silence and channel shortcuts."** An EER above 50%
   does mean the ranking is inverted on that set. The *cause* is a hypothesis that the source does not establish. The course states the
   number and offers shortcuts as one possible explanation. It treats a related fact as a warning sign: white noise *lowered* one
   model's EER.

4. **"w2v-BERT 2.0 consistently outperforms XLS-R under dialect and channel shift."** The cited evidence is one challenge system
   (Arabic). That is a reasonable expectation given the pre-training data, not an established general result.

5. **"Full fine-tuning ... causes catastrophic OOD collapse."** This is overstated. Many of the best published systems, including
   XLSR+SLS (the Arena's best average) and XLSR-AASIST, fine-tune the whole encoder. Parameter-efficient tuning helps on small
   in-domain sets and saves memory. Chapter 25 also notes that it does not save forward compute.

6. **"Pellav2/3 use an RMS fallback for clips shorter than 0.4 s" and "trim trailing digital silence."** *Corrected in a later pass.* The
   model card does not mention the fallback, but Pellav3's released inference code does: below 0.4 s, or when the gated measure is
   undefined, it uses the RMS level minus 0.691 dB. So the gap analysis was right about the fallback. There is no trailing-silence
   trimming of the audio; only the w2v-BERT filterbank path drops trailing exact zeros. Chapter 24 now quotes the released pipeline
   step by step.

7. **Explainability numbers:**
   - GDice/F1 of about 9–13 for Grad-CAM/SHAP versus about 48–57 for diffusion segmentation (`ADDSegDiff`, `SpecSegDiff`), `GATR`.
   - 90.1% for `FT-GRPO` audio LLMs.

   These are cited to an aggregator page, not to primary papers with released evaluations, so we did not quote them. Chapter 26 teaches
   occlusion, sub-band ablation and gradient maps. Each is a few lines of code, and the chapter adds the deletion (faithfulness) test,
   which any of these methods, including the newer ones, should pass.

8. **"SAL (Segment-Aware Localization)."** We could not confirm this expansion of the acronym, so the course describes the model
   instead of naming it.

9. **EU AI Act dates.** "Took effect 2 August 2026 for new systems and 2 December 2026 for systems already on the market" mixes two
   things:
   - Article 50 applies from 2 August 2026.
   - The reported Digital Omnibus grace period to 2 December 2026 concerns the Article 50(2) *marking* duty for systems already
     placed on the market. It does not cover the whole article.

   Chapter 27 states this and asks readers to confirm it in the Official Journal. The secondary source cited (a professional-services
   blog post) is not the legal text.

10. **California.** SB 942 as amended by AB 853 became operative on 2 August 2026 for covered providers with more than 1 million
    monthly users. SB 1000 (signed 30 September 2026) renamed the detection tool a "disclosure verification tool". The gap analysis's
    one-line summary omits the user threshold.

11. **"Survives MP3 re-encoding, volume changes, and splicing" (watermarks).** This depends on the scheme and the attack. Re-synthesis
    through a vocoder or a neural codec is a known removal route. Chapter 27 builds a toy watermark, measures what breaks it, and
    finds two surprises: a 1-sample shift already lowers the statistic from 8.0 to 5.4, and a 0.5% time stretch destroys it.

12. **Latency targets ("< 150 ms per window, RTF < 0.10").** These are reasonable compute budgets, but the user-visible delay to a
    decision is dominated by the window length: 4 s of audio must arrive first. Chapter 24 derives W + (n − 1)h + c and shows that a 10×
    faster model saves 270 ms of an 8 s decision.

13. **Sources of lower quality.** The cited IRE Journals paper and vendor blog posts are not used as evidence in the course. Many of the
    analysis's GitHub links are wrapped in Google search redirects and do not resolve directly.

## 3. What was added (mapping to the roadmap)

| Roadmap item | Done in | Notes |
|---|---|---|
| A-law, 20 Hz zero-phase HPF, BS.1770 loudness, NB/WB band-pass, Kaldi fbank stacked to 160-d | `vdd/dsp.py` | K-weighting reproduces the ITU 48 kHz coefficients exactly; a 997 Hz full-scale sine reads −3.010 LUFS |
| Fixed-threshold report, bootstrap CI, ECE, segment F1, label grids | `vdd/metrics.py` | plus the parametric EER interval; no Elo (see §2.1) |
| Reverberation, cross-segment mixing, abstention thresholds | `vdd/augment.py` | synthetic RIR with a Schroeder RT60 check |
| Streaming state step | `vdd/ssm.py: mamba_stream_step` | equal to the offline scan step by step |
| Windows, EWMA, SPRT, three zones, latency | `vdd/stream.py` (new) | SPRT error inflation under window correlation, measured |
| w2v-BERT 2.0 count, LoRA, WPT prompts, Haar DWT, AAM softmax, nearest centroid | `vdd/models.py` | |
| Toy watermark and byte hashing | `vdd/provenance.py` (new) | |
| Chapters 24–27 | `course/` | Part VI, "Production and the 2026 Frontier" |
| `pyproject.toml`, CI | root, `.github/workflows/ci.yml` | CI runs the numeric tests and the UI checks |

**Added in a second pass:**

- **SLS, Nes2Net-X and Pellav3's dual-view head as NumPy forward passes** (`vdd/backends.py`), transcribed from the authors' released
  code rather than the papers. Parameter counts: SLS 23,399,429; Nes2Net-X 511,014; Pellav3 head 1,105,228. With the two encoders, the
  Pellav3 count reconciles exactly with the 1,544,093,452 forward-path parameters printed by its code. Note that the Nes2Net repository's
  released models use WavLM-Large and target singing-voice detection; the speech configurations live in a separate repository.
- **Real codecs** (`vdd/codecs.py`): G.711 μ/A, G.726, GSM-FR, G.722, Opus and MP3 through ffmpeg, plus packet loss. AMR-NB/WB, G.729
  and EVS have no encoder in stock ffmpeg; the module lists their reference implementations instead of approximating them.

**Not done, and why:**

- **A PyTorch/ONNX streaming example.** It is out of scope for a dependency-free reference package; it could go in a separate
  `examples/` folder.
- **A `LICENSE` file.** Choosing a license is the repository owner's decision.
