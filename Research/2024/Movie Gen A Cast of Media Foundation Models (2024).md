---
title: "Movie Gen: A Cast of Media Foundation Models (2024)"
aliases:
  - Movie Gen
  - Meta Movie Gen
authors:
  - Adam Polyak
  - Amit Zohar
  - Andrew Brown
  - Andros Tjandra
  - Animesh Sinha
  - Ann Lee
  - Apoorv Vyas
  - Bowen Shi
  - Chih-Yao Ma
  - Ching-Yao Chuang
  - et al.
year: 2024
venue: "arXiv (Meta GenAI Technical Report)"
doi: "10.48550/arXiv.2410.13720"
arxiv: "https://arxiv.org/abs/2410.13720"
code: ""
citations: 0
dataset:
  - O(100M) curated video-text pairs
  - O(1B) curated image-text pairs
  - Movie Gen Video Bench (1,000+ prompts)
tags:
  - paper
  - deep-learning
  - video-generation
  - video-data-curation
  - image-data-curation
  - flow-matching
  - captioning
fields:
  - vision
  - generative-models
  - multimodal-learning
  - data-centric-ai
related:
  - "[[Wan Open and Advanced Large-Scale Video Generative Models (2025)|Wan]]"
  - "[[Koala-36M A Large-Scale Video Dataset Improving Consistency between Fine-Grained Conditions and Video Content (2025)|Koala-36M]]"
  - "[[Panda-70M Captioning 70M Videos with Multiple Cross-Modality Teachers (2024)|Panda-70M]]"
  - "[[Automatic Data Curation for Self-Supervised Learning A Clustering-Based Approach (2024)|Vo et al. SSL Data Curation]]"
predecessors:
  - "[[Panda-70M Captioning 70M Videos with Multiple Cross-Modality Teachers (2024)|Panda-70M]]"
  - "[[Improving Image Generation with Better Captions DALL-E 3 (2023)|DALL-E 3]]"
successors:
  - "[[Wan Open and Advanced Large-Scale Video Generative Models (2025)|Wan]]"
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
**Meta Movie Gen** presents a frontier suite of media foundation models — led by a **30B-parameter Flow-Matching Video Transformer** (generating 16s HD videos at 16 FPS over a 73K-token Temporal Autoencoder latent space), a **7B spatial upsampler** reaching 1080p via MultiDiffusion, and a **13B synchronized 48kHz audio generator**.

For data-engineering researchers, **Section 3 of Movie Gen** is a goldmine: it publishes one of the most thorough blueprints of an industrial **billion-image + hundred-million-video pretraining curation pipeline**, detailing every stage from resolution/aspect-ratio balancing, video OCR watermark stripping, FFmpeg shot splitting, and VMAF motion filtering to **copy-detection deduplication**, **$k$-means $1/\sqrt{N}$ long-tail concept balancing**, a **600-verb human action taxonomy**, **LLaMa3-Video captioning** with a **16-class camera-motion prefix classifier**, and progressive 256px $\to$ 768px $\to$ 1080p + high-aesthetic SFT curricula.

# Key Idea
> Scale frontier video generation (30B Flow-Matching Transformer) with a four-stage industrial curation engine — visual filtering, VMAF/static motion gating, $1/\sqrt{N}$ cluster concept balancing, and LLaMa3-Video captions prefixed with a 16-class camera-motion taxonomy.

# Method
**Overall Pre-Training Scale:** $\mathcal{O}(100\text{M})$ curated video-text pairs (raw videos 4s–2m) + $\mathcal{O}(1\text{B})$ curated image-text pairs.

### Stage 1 — Visual Filtering (6 Filters)
1. **Resolution floor:** Drops videos with width or height $< 720\text{px}$ ($\ge 768\text{px}$ for high-res subsets).
2. **Aspect-ratio balancing:** Targets **60% landscape / 40% portrait** in general pretraining, shifting to **80% landscape / 20% portrait** in high-res stages for cinematic composition and steadier motion.
3. **Video OCR text removal:** Drops clips cluttered with overlaid subtitles, banners, or watermarks.
4. **Scene-boundary splitting:** Slices raw videos via **FFmpeg** scene detection into single-shot **4s–16s** clips.
5. **Frame-level visual classifiers:** Lightweight models reject poor aesthetics, low sharpness, **letterboxing/pillarboxing borders**, and distracting VFX overlays.
6. **Start-transition trimming:** Following Panda-70M, trims the opening seconds of clips starting at raw-video `t = 0` (which often contain intro transitions or shaky camera setup).

### Stage 2 — Motion Filtering
- Dedicated **static video detector** removes still/near-static images.
- **VMAF motion scores** and **motion vectors** enforce natural, non-trivial motion (pruning both stagnant and chaotically blurry footage).
- **PySceneDetect** + stability checks remove jittery handheld footage and slideshow effects.
- Frame rates: original FPS ($\ge 16\text{ FPS}$) in pretraining; standardized **16 FPS / 24 FPS** in fine-tuning.

### Stage 3 — Deduplication & Concept Balancing
- **Copy-detection deduplication** removes near-duplicate clips in embedding space.
- **Inverse-Square-Root Concept Balancing:** Embeds clips with a joint video-text model, runs **$k$-means clustering** (merging duplicate clusters), and resamples clips proportional to $1 / \sqrt{\text{cluster size}}$ to flatten Zipfian head dominance while preserving rare tail concepts.
- **Human-Action Coverage:** Uses a taxonomy of **600 human verbs and expressions** with zero-shot video retrieval to ensure rich human coverage ($\ge 60\%$ human-containing clips in high-res subsets).

### Stage 4 — Dense Captioning, Camera Control & Curriculum
- **Captioner Mix:** Fine-tuned **LLaMa3-Video** generating **~100-word captions** (**70% from 8B + 30% from 70B**).
- **16-Class Camera Motion Classifier:** Classifies clips into 16 cinematic camera moves (*zoom in/out, push/pull, pan left/right, truck left/right, tilt up/down, pedestal up/down, arc, tracking, static, handheld*) and **programmatically prefixes high-confidence labels to captions** for controllable camera direction.
- **Progressive Curriculum & SFT:** T2I warm-up at 256px ($\mathcal{O}(1\text{B})$ images) $\to$ joint T2I + T2V at 256px $\to$ 768px multi-aspect (up to 73K tokens / 16s @ 16 FPS) $\to$ 7B spatial upsampler to 1080p $\to$ small high-aesthetic SFT set + **human-in-the-loop LLaMa3-70B prompt rewriting** to bridge short user prompts to 100-word training captions.

# Results
Blind human A/B evaluations on **Movie Gen Video Bench** (1,000+ prompts; reported as Net Win Rate = Win% $-$ Loss%):
- **vs. Luma Dream Machine 1.6:** **+60.58%** overall quality net win (+61.83% realness).
- **vs. Runway Gen-3:** **+35.02%** overall quality net win (+48.49% realness).
- **vs. OpenAI Sora** (public promo samples): **+8.23%** overall quality net win.
- **vs. Kling 1.5:** **+3.87%** overall quality net win (slightly behind on strict text alignment at $-1.99\%$).

# Why it Mattered
- Gave the entire community a rare, detailed look inside a **frontier 30B production video data engine**, proving that concept balancing ($1/\sqrt{N}$), OCR/border cleanup, VMAF motion gating, and explicit camera-motion caption prefixes are core pillars of cinema-grade video synthesis.
- Validated **joint T2I + T2V progressive resolution training** (warming up on $\mathcal{O}(1\text{B})$ images before scaling to 768px video + a separate 7B 1080p upsampler).

# Architectural Pattern
- **Four-Stage Video Funnel:** `Visual filters (res/AR/OCR/border/shot/trim) -> Motion filters (static/VMAF/jitter) -> Embedding dedup + 1/sqrt(N) k-means concept balancing -> LLaMa3-Video captions + 16-class camera prefix`.
- **Two-tier captioning economics:** Mix 70% fast 8B VLM captions with 30% higher-detail 70B captions to scale to $\mathcal{O}(100\text{M})$ clips affordably.

# Connections
- **Contemporaries:** [[Koala-36M A Large-Scale Video Dataset Improving Consistency between Fine-Grained Conditions and Video Content (2025)|Koala-36M]], [[MiraData A Large-Scale Video Dataset with Long Durations and Structured Captions (2024)|MiraData]], [[Wan Open and Advanced Large-Scale Video Generative Models (2025)|Wan]].
- **Influence:** Set the template for industrial video curation pipelines — combining copy-detection dedup (from DINOv2), cluster concept balancing (from Vo et al.), and dense LLM recaptioning + inference prompt rewriting (from DALL-E 3).

# Implementation Notes
- Pre-computing and caching Temporal Autoencoder (TAE) latents is essential for 30B-parameter training efficiency across 73K-token sequences.
- Using **MultiDiffusion** weighted latent averaging across sliding windows in the 7B upsampler eliminates temporal seam artifacts when scaling 768px clips to 1080p.

# Critiques / Limitations
- **Closed Weights & Undisclosed Filter Retention Rates:** Weights, datasets, and per-stage attrition statistics are not publicly released due to likeness/misinformation safety concerns.
- **Native 1080p Compute Wall:** Directly training the 30B backbone at native 1080p remains too expensive, requiring a separate 7B upsampler stage.
- **Complex Physics & Strict Constraint Alignment:** Slight negative text-alignment margin vs. Kling 1.5 ($-1.99\%$) and ongoing industry-wide failure modes on chaotic multi-object physics and fine anatomical consistency.

# Repro / Resources
- Paper: <https://arxiv.org/abs/2410.13720>
- Meta AI Overview: <https://ai.meta.com/research/publications/movie-gen-a-cast-of-media-foundation-models/>

---

# Educational Connections

## Undergraduate-Level Concepts
- **Video Processing & Compression Signals:** Video frame rates, scene-cut detection (`FFmpeg`), letterboxing/aspect ratios, and VMAF video-quality/motion metrics.
- **Probability & Sampling:** Inverse-square-root cluster reweighting ($w_c \propto 1/\sqrt{N_c}$) as a smooth compromise between uniform sampling ($1/N_c$) and empirical sampling ($1$).

## Postgraduate-Level Concepts
- **Flow Matching & Spatio-Temporal Autoencoders:** Training 30B DiT models in compressed 3D video latent spaces with progressive resolution/token curricula.
- **Distribution Matching at Inference:** Bridging the train/test prompt-length gap via human-in-the-loop LLM prompt rewriting.

---

# My Notes
- How this connects to my projects: Directly ties together almost every concept across our vault — copy-detection dedup (`DINOv2`), cluster balancing (`Vo et al.`), dense recaptioning + prompt upsampling (`DALL-E 3`), and temporal video editing/generation!
- Open questions: How sensitive is video quality to the $1/\sqrt{N}$ exponent vs. $1/N$ full uniform balancing (Vo et al.)?
- Possible extensions: Draw Movie Gen's 4-stage video funnel side by side with FineWeb's LLM funnel in our data-processing blog post to show how text vs. video curation mirror and diverge from each other.
