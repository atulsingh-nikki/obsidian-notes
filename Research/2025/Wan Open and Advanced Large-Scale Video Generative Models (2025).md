---
title: "Wan: Open and Advanced Large-Scale Video Generative Models (2025)"
aliases:
  - Wan
  - Wan2.1
  - Wan-VAE
authors:
  - Team Wan (Alibaba Group)
  - Ang Wang
  - Baole Ai
  - Bin Wen
  - Chaojie Mao
  - Jingren Zhou
  - Yingya Zhang
  - et al.
year: 2025
venue: "arXiv (Alibaba Technical Report, 2025)"
doi: "10.48550/arXiv.2503.20314"
arxiv: "https://arxiv.org/abs/2503.20314"
code: "https://github.com/Wan-Video/Wan2.1"
citations: 0
dataset:
  - Billions of curated images and videos (pre-training)
  - Top-20% expert-scored images + 12-category balanced high-motion videos (post-training)
  - Wan-Bench (1,035 prompts, 14 dimensions)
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
  - "[[Movie Gen A Cast of Media Foundation Models (2024)|Movie Gen]]"
  - "[[Koala-36M A Large-Scale Video Dataset Improving Consistency between Fine-Grained Conditions and Video Content (2025)|Koala-36M]]"
  - "[[OpenVid-1M A Large-Scale High-Quality Dataset for Text-to-Video Generation (2025)|OpenVid-1M]]"
  - "[[MiraData A Large-Scale Video Dataset with Long Durations and Structured Captions (2024)|MiraData]]"
predecessors:
  - "[[Movie Gen A Cast of Media Foundation Models (2024)|Movie Gen]]"
  - "[[Koala-36M A Large-Scale Video Dataset Improving Consistency between Fine-Grained Conditions and Video Content (2025)|Koala-36M]]"
successors: []
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
**Wan (Wan2.1)** is Alibaba's open-weight suite of Flow-Matching Video Diffusion Transformers (**1.3B** consumer-GPU friendly at ~8.2 GB VRAM, and **14B** flagship) built atop a 3D causal spatio-temporal VAE (`Wan-VAE`, $4\times$ temporal / $8\times 8$ spatial compression) and bilingual **umT5-XXL** text encoder. On VBench, **Wan2.1-T2V-14B** reaches **86.22% total score** (surpassing OpenAI Sora's 84.28% and HunyuanVideo's 83.24%), while even the compact 1.3B model hits **83.96%**.

A central contribution of the report (Section 3) is its **transparent 4-step billion-scale image & video curation pipeline**: (1) fast fundamental filtering (dropping ~50% of raw junk via OCR area ratio, aesthetics, NSFW, watermark/letterbox cropping, blur, and grid detection); (2) **100-cluster visual quality scoring** with human-trained expert scorers to protect long-tail styles; (3) **6-tier RAFT optical-flow motion stratification** separating optimal subject motion from static, camera-only, occluded, and shaky footage; and (4) a dedicated **bilingual visual-text branch** plus an internal **dense captioning MLLM** conditioned on OCR, Grounding DINO counts/relations, identities, and camera angles, fed into a 4-stage progressive 256p $\to$ 480p $\to$ 720p curriculum.

# Key Idea
> Pair open 1.3B/14B Flow-Matching Video DiTs with a 4-step image-and-video curation engine — fundamental artifact cleanup, 100-cluster expert visual balancing, 6-tier RAFT motion stratification, and OCR/object-aware dense captioning across a progressive 256p $\to$ 720p curriculum.

# Method
### Pre-Filtering & 4-Step Pre-Training Data Pipeline (Section 3.1)
- **Scale & Deduplication:** Starts from **"billions of images and videos"** (internal copyrighted + web sources) deduplicated via perceptual/embedding copy detection.
1. **Step 1 — Fundamental Dimensions (drops ~50% raw data):** Lightweight filters for OCR text-to-frame area ratio, LAION-5B baseline aesthetics, NSFW safety, watermark/logo detection, heuristic black-border/letterbox cropping, exposure/tone anomalies, grid/split-screen detection, motion/focus blur, and resolution/aspect-ratio/FPS/duration floors.
2. **Step 2 — Cluster-Balanced Visual Quality Scoring:** Partitions candidate visuals into **~100 visual-feature clusters**, collects human 1–5 annotations on representative subsets to train an **expert visual quality scorer**, and enforces balanced per-cluster quotas so global quality thresholds do not erase rare visual styles.
3. **Step 3 — 6-Tier Motion Quality Stratification (`RAFT` Optical Flow):** Computes dense optical flow via **RAFT** and classifies every video into **6 motion tiers**:
   - *Tier 1 (Optimal):* clean, prominent subject motion (prioritized).
   - *Tier 2 (Medium):* noticeable motion with minor occlusions/crowds (kept in pretraining for diversity).
   - *Tier 3 (Static):* crisp high-quality static shots like interviews (**not dropped**, heavily down-sampled).
   - *Tier 4 (Camera-only):* pans/drone shots with minimal subject movement (low sampling priority).
   - *Tier 5 (Low-quality motion):* chaotic crowds/severe occlusion (**excluded**).
   - *Tier 6 (Shaky handheld):* camera shake & motion blur (**strictly excluded**).
4. **Step 4 — Bilingual Visual-Text Branch:** Combines synthetically rendered English/Chinese glyph images with OCR-mined real text videos/images (annotated via OCR + Qwen2-VL) to enable crisp bilingual on-screen text rendering.

### Dense Captioning & Progressive Training Curriculum
- **Dense Captioning MLLM:** LLaVA-style ViT + Qwen LLM trained to output chronological dense captions enriched with **OCR priors**, **Grounding DINO object counts & spatial relations**, **identities/landmarks**, and **camera angles/actions**.
- **4-Stage Progressive Pre-training + Post-training:**
  1. Low-res T2I image bootstrapping $\to$
  2. Low-res joint image + video (~192p–256p, 16 fps) $\to$
  3. Mid-res **480p** joint image + 5s video (81 frames @ 16 fps) with tighter quality thresholds $\to$
  4. High-res **720p** with higher diffusion timestep shift (up to $\kappa = 10$).
  - **Post-training (SFT):** Top-20% expert-scored images + high-motion videos balanced across **12 semantic categories**; for I2V, **SigLIP first-frame-to-subsequent-frame cosine similarity** enforces strict identity consistency.

# Results
- **VBench Public Leaderboard:**
  - **Wan2.1-T2V-14B:** **86.22%** Total (**86.67%** Visual Quality, **84.44%** Semantic Consistency) — beating OpenAI Sora (84.28% / 85.51% / 79.35%) and HunyuanVideo (83.24% / 85.09% / 75.82%).
  - **Wan2.1-T2V-1.3B:** **83.96%** Total (84.92% Quality, 80.10% Semantic) while running on ~8.19 GB VRAM.
- **Wan-Bench (1,035 prompts, 14 dimensions):** Wan 14B weighted total **0.724** vs. Sora 0.700, Kling 0.693, HunyuanVideo 0.673; Physical Plausibility **0.939** (vs. Sora 0.933); Action Instruction Following **0.917** (vs. Sora 0.783, HunyuanVideo 0.844).

# Why it Mattered
- Brought **frontier-grade open-weight video generation** (1.3B and 14B) alongside a remarkably clear production data recipe covering both **visual text rendering** and **6-tier motion stratification** (explicitly distinguishing static vs. camera-only vs. optimal subject motion!).

# Architectural Pattern
- **Stratify instead of binary-drop:** Partition motion into 6 behavioral buckets (keeping static and camera-only clips at down-sampled weights while strictly banning shaky/chaotic clips) and partition aesthetics across 100 visual clusters so rare artistic styles survive filtering.
- **Tool-grounded dense captioning:** Feed OCR detections and Grounding DINO object counts as explicit context into the dense captioning MLLM to curb hallucination and boost prompt compliance.

# Connections
- **Contemporaries:** [[Movie Gen A Cast of Media Foundation Models (2024)|Movie Gen]], [[Koala-36M A Large-Scale Video Dataset Improving Consistency between Fine-Grained Conditions and Video Content (2025)|Koala-36M]], [[OpenVid-1M A Large-Scale High-Quality Dataset for Text-to-Video Generation (2025)|OpenVid-1M]].
- **Influence:** `Wan2.1` quickly became one of the most widely adopted open video DiT backbones and reference data pipelines for academic and industry video generation.

# Implementation Notes
- Open weights (`Wan2.1-T2V-1.3B`, `14B`, `I2V`) and inference code are hosted at `Wan-Video/Wan2.1` and Hugging Face `Wan-AI`; training corpus remains internal.
- Using **SigLIP cosine similarity** across frames for I2V post-training data selection is a clean, lightweight way to enforce temporal identity preservation.

# Critiques / Limitations
- **Speech / Vocal Audio Limits:** Speech-heavy splits were isolated in audio-integrated variants, leaving realistic human vocalizations weak.
- **Extreme Motion & Complex Physics:** Very rapid camera pans or dense multi-object collisions can still trigger temporal or anatomical artifacts.
- **1.3B vs. 14B Semantic Gap:** Consumer-friendly 1.3B trails 14B noticeably on intricate multi-object prompts and physics.
- **VBench Blind Spots:** Automated VBench scores reward surface smoothness/aesthetics more than deep causal physics.

# Repro / Resources
- Paper: <https://arxiv.org/abs/2503.20314>
- Official Repo: <https://github.com/Wan-Video/Wan2.1>
- Weights (Hugging Face): <https://huggingface.co/Wan-AI>

---

# Educational Connections

## Undergraduate-Level Concepts
- **Optical Flow & Signal Quality:** Using dense optical flow (`RAFT`) to separate subject motion, global camera motion, static scenes, and handheld shake.
- **Clustering & Stratified Sampling:** Per-cluster quality quotas (~100 visual clusters) preventing majority-style bias during threshold filtering.

## Postgraduate-Level Concepts
- **3D Causal Autoencoders & Flow Matching:** Spatio-temporal latent compression $(4\times, 8\times, 8\times)$ and resolution-dependent diffusion timestep shifting ($\kappa$).
- **Progressive Multi-Stage Curricula:** Coupling spatial resolution scaling (256p $\to$ 480p $\to$ 720p) with monotonically stricter data quality/motion thresholds.

---

# My Notes
- How this connects to my projects: Wan's **6-tier motion taxonomy** and **100-cluster aesthetic quota** are super practical patterns for curating video editing/generation data without losing static interviews or niche visual styles.
- Open questions: How sensitive is physical plausibility (`0.939`) to the exact sampling ratio between Tier 1 (optimal subject motion) and Tier 4 (camera-only motion)?
- Possible extensions: Compare Wan's 4-step pipeline side by side with Movie Gen's Section 3 pipeline in our upcoming data-processing blog post.
