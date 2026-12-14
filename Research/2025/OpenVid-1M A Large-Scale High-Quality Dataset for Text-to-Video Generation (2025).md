---
title: "OpenVid-1M: A Large-Scale High-Quality Dataset for Text-to-Video Generation (2025)"
aliases:
  - OpenVid-1M
  - OpenVidHD-0.4M
  - MVDiT
authors:
  - Kepan Nan
  - Rui Xie
  - Penghao Zhou
  - Tiehan Fan
  - Zhenheng Yang
  - Zhijie Chen
  - Xiang Li
  - Jian Yang
  - Ying Tai
year: 2025
venue: "ICLR 2025"
doi: "10.48550/arXiv.2407.02371"
arxiv: "https://arxiv.org/abs/2407.02371"
code: "https://github.com/NJU-PCALab/OpenVid-1M"
citations: 0
dataset:
  - OpenVid-1M (~1.02M clips, ~2,051 hours, >=512x512)
  - OpenVidHD-0.4M (433K 1080p clips, ~1,200 hours)
tags:
  - paper
  - deep-learning
  - video-generation
  - video-data-curation
  - data-curation
  - captioning
  - diffusion-transformer
fields:
  - vision
  - generative-models
  - video-understanding
  - data-centric-ai
related:
  - "[[Panda-70M Captioning 70M Videos with Multiple Cross-Modality Teachers (2024)|Panda-70M]]"
  - "[[Koala-36M A Large-Scale Video Dataset Improving Consistency between Fine-Grained Conditions and Video Content (2025)|Koala-36M]]"
  - "[[MiraData A Large-Scale Video Dataset with Long Durations and Structured Captions (2024)|MiraData]]"
  - "[[Wan Open and Advanced Large-Scale Video Generative Models (2025)|Wan]]"
predecessors:
  - "[[Panda-70M Captioning 70M Videos with Multiple Cross-Modality Teachers (2024)|Panda-70M]]"
  - "[[InternVid A Large-Scale Video-Text Dataset for Multimodal Understanding and Generation (2024)|InternVid]]"
successors: []
impact: ⭐⭐⭐⭐☆
status: "to-read"
---

# Summary
Academic and open-source teams training Text-to-Video (T2V) Diffusion Transformers face a painful trap: legacy sets like `WebVid-10M` are low-resolution and watermarked, while giant pools like `Panda-70M` lack aesthetic, blur, and motion filtering and carry terse 13-word captions. **OpenVid-1M** (ICLR 2025) builds a compact, ultra-clean open T2V dataset directly tailored to academic compute budgets by filtering, splitting, and densely re-captioning four open video pools (**Panda-50M**, **Open-Sora-Plan**, **CelebV-HQ**, and **ChronoMagic**).

Using the **Cascaded Cut Detector** (from Stable Video Diffusion), a parallel intersection of **LAION Aesthetics (top 20%) $\cap$ CLIP temporal consistency (mid band) $\cap$ UniMatch optical flow (mid band)**, **DOVER-Technical** clarity filtering, and **LLaVA-v1.6-34B** dense re-captioning (~126.5 words avg), the authors release **~1.02M clips** ($\ge 512 \times 512$, ~2,051 hours) plus **OpenVidHD-0.4M** (433K 1080p clips, ~1,200 hours) and propose **MVDiT** — achieving massive high-resolution generation improvements over Panda-50M-HD (**VQA aesthetic 73.46 vs. 13.48**, **warping error 0.0052 vs. 0.0136**).

# Key Idea
> Carve 1M crisp, expressive T2V clips (and 433K 1080p clips) out of noisy open video pools by intersecting top-20% aesthetics, mid-band CLIP temporal consistency, mid-band UniMatch optical flow, DOVER technical clarity, and 126-word LLaVA-34B dense captions.

# Method
1. **Multi-Pool Raw Aggregation:** Combines four open sources — **Panda-50M** (bulk diversity), **Open-Sora-Plan**, **CelebV-HQ** (~35K high-res human faces), and **ChronoMagic** (time-lapse/metamorphic dynamics).
2. **Scene Splitting:** Uses Stable Video Diffusion's **Cascaded Cut Detector** to split multi-shot videos into clean single-shot clips.
3. **Parallel Multi-Signal Quality Intersection ($S_I = S_A \cap S_T \cap S_M$) + Clarity Gate:**
   - **Aesthetics ($S_A$):** **LAION Aesthetics Predictor** retaining the **top 20%** highest-scoring clips.
   - **Temporal Consistency ($S_T$):** Adjacent-frame **CLIP embedding cosine similarity** filtered to a **moderate band** — discarding *both* ultra-low similarity (flicker/cuts) and ultra-high similarity (static freeze-frames).
   - **Motion Amplitude ($S_M$):** **UniMatch** optical flow filtered to a **moderate band** — removing both motionless clips and chaotic/blurry motion.
   - **Technical Clarity:** **DOVER (`DOVER-Technical`)** removes blurry, heavily compressed, or artifact-laden clips.
   - *Design choice:* Uses percentile / bounded-range cutoffs calibrated per source rather than brittle single global numbers.
4. **Dense Expressive Re-Captioning (`LLaVA-v1.6-34B`):** Replaces short 13-word captions with dense, multi-sentence descriptions averaging **~126.5 words** in OpenVid-1M (**~104.5 words** in OpenVidHD-0.4M).
5. **Final Statistics:**
   - **OpenVid-1M:** **~1,019,957 clips**, **~2,051 hours**, avg duration **7.2s**, all $\ge 512 \times 512$, avg **126.5 words**.
   - **OpenVidHD-0.4M:** **433K 1080p clips**, **~1,200 hours**, avg duration **9.6s**, avg **104.5 words**.

# Results
- **Controlled $256 \times 256$ Dataset Comparison (identical Open-Sora STDiT, 50K steps, Table 3):**
  - *WebVid:* `VQA_A` 67.24, `VQA_T` **67.89**, `Blip_bleu` 21.84.
  - *Panda:* `VQA_A` 68.12, `VQA_T` 67.45, `Blip_bleu` 22.10.
  - **OpenVid-1M:** `VQA_A` **70.53**, `VQA_T` 67.62, `Blip_bleu` **22.95**.
- **High-Resolution $1024 \times 1024$ Generation (`MVDiT` vs. `Panda-50M-HD`):**
  - *Panda-50M-HD:* `VQA_A` 13.48, `VQA_T` 42.89, `Blip_bleu` 21.78, Warping Error 0.0136.
  - **OpenVidHD-0.4M + MVDiT:** `VQA_A` **73.46**, `VQA_T` **68.58**, `Blip_bleu` **23.45**, Warping Error **0.0052**.

# Why it Mattered
- Gave academic labs a **plug-and-play, directly downloadable 1080p high-quality T2V dataset** (`OpenVid-1M` / `OpenVidHD-0.4M`) that doesn't require filtering 70M raw YouTube clips from scratch.
- Demonstrated cleanly why **two-sided (band-pass) filtering** on *both* CLIP temporal consistency and optical flow is essential for video: too low = flicker/cuts or stillness, too high = static frames or chaotic blur!

# Architectural Pattern
- **Band-Pass Video Filtering ($S_A \cap S_T \cap S_M$ + DOVER):** Keep the *upper tail* of aesthetics and technical clarity (`LAION`, `DOVER`), while keeping the *middle band* of temporal similarity (`CLIP`) and optical flow (`UniMatch`), then re-caption densely with a 34B VLM.

# Connections
- **Contemporaries:** [[MiraData A Large-Scale Video Dataset with Long Durations and Structured Captions (2024)|MiraData]], [[Koala-36M A Large-Scale Video Dataset Improving Consistency between Fine-Grained Conditions and Video Content (2025)|Koala-36M]], [[Movie Gen A Cast of Media Foundation Models (2024)|Movie Gen]].
- **Influence:** Widely adopted open dataset for training and fine-tuning academic DiT video models (including Open-Sora and community 1080p video checkpoints).

# Implementation Notes
- Hosted directly on Hugging Face (`nkp37/OpenVid-1M`) under CC-BY-4.0 (subject to upstream video source licenses).
- Combining `DOVER-Technical` with `LAION Aesthetics` separates *technical sharpness/compression artifacts* from *subjective visual appeal*.

# Critiques / Limitations
- **Short Clip Duration Skew:** Average clip duration is **7.2s** (with a notable fraction under 3s), limiting long-horizon narrative modeling compared to MiraData (72.1s avg).
- **Complex Physics & Multi-Object Dynamics:** Even on clean 1080p clips, DiTs still struggle with intricate physical interactions and long-range consistency.
- **Inherited Upstream Licensing & Portrait Privacy:** Aggregating Panda-50M, CelebV-HQ, and ChronoMagic inherits upstream license constraints, web biases, and deepfake/likeness concerns.

# Repro / Resources
- Paper: <https://arxiv.org/abs/2407.02371>
- Official Repo: <https://github.com/NJU-PCALab/OpenVid-1M>
- Dataset (Hugging Face): <https://huggingface.co/datasets/nkp37/OpenVid-1M>

---

# Educational Connections

## Undergraduate-Level Concepts
- **Band-Pass vs. High-Pass Filtering:** Why temporal consistency (`CLIP`) and motion (`UniMatch`) require *two-sided* range bounds rather than simple `> threshold` cutoffs.
- **Set Intersection & Percentile Calibration:** Combining independent signal filters via $S_I = S_A \cap S_T \cap S_M$ using source-relative percentiles.

## Postgraduate-Level Concepts
- **Perceptual vs. Technical Video Quality Assessment:** Decoupling subjective aesthetics (`LAION`) from low-level compression/blur artifacts (`DOVER-Technical`).
- **Multimodal Video Diffusion Transformers (`MVDiT`):** Jointly attending over visual and dense 126-word semantic text tokens at $1024 \times 1024$ resolution.

---

# My Notes
- How this connects to my projects: Super clean illustration of **two-sided band-pass video filtering** (`CLIP` temporal sim + `UniMatch` optical flow) — a simple visual diagram of why both extremes are bad (static vs. chaotic/flicker) will make our blog post immediately intuitive!
- Open questions: How does OpenVid-1M's hard set intersection ($S_A \cap S_T \cap S_M$) compare in retention efficiency against Koala-36M's holistic learned VTSS scorer?
- Possible extensions: Pair OpenVid-1M (1M ultra-clean clips, band-pass filter) with Koala-36M (36M clips, learned VTSS + AdaLN conditioning) in our data-curation blog post.
