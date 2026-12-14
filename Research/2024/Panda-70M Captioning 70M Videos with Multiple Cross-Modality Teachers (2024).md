---
title: "Panda-70M: Captioning 70M Videos with Multiple Cross-Modality Teachers (2024)"
aliases:
  - Panda-70M
authors:
  - Tsai-Shien Chen
  - Aliaksandr Siarohin
  - Willi Menapace
  - Ekaterina Deyneka
  - Hsiang-wei Chao
  - Byung Eun Jeon
  - Yuwei Fang
  - Hsin-Ying Lee
  - Jian Ren
  - Ming-Hsuan Yang
  - Sergey Tulyakov
year: 2024
venue: "CVPR 2024"
doi: "10.48550/arXiv.2402.19479"
arxiv: "https://arxiv.org/abs/2402.19479"
code: "https://github.com/snap-research/Panda-70M"
citations: 0
dataset:
  - HD-VILA-100M (3.8M raw source videos)
  - Panda-70M (70.8M video-caption clips, ~166.8K hours)
tags:
  - paper
  - deep-learning
  - video-generation
  - video-understanding
  - video-data-curation
  - captioning
  - distillation
fields:
  - vision
  - video-understanding
  - multimodal-learning
  - data-centric-ai
related:
  - "[[InternVid A Large-Scale Video-Text Dataset for Multimodal Understanding and Generation (2024)|InternVid]]"
  - "[[OpenVid-1M A Large-Scale High-Quality Dataset for Text-to-Video Generation (2025)|OpenVid-1M]]"
  - "[[Koala-36M A Large-Scale Video Dataset Improving Consistency between Fine-Grained Conditions and Video Content (2025)|Koala-36M]]"
  - "[[MiraData A Large-Scale Video Dataset with Long Durations and Structured Captions (2024)|MiraData]]"
predecessors:
  - "[[InternVid A Large-Scale Video-Text Dataset for Multimodal Understanding and Generation (2024)|InternVid]]"
successors:
  - "[[OpenVid-1M A Large-Scale High-Quality Dataset for Text-to-Video Generation (2025)|OpenVid-1M]]"
  - "[[Koala-36M A Large-Scale Video Dataset Improving Consistency between Fine-Grained Conditions and Video Content (2025)|Koala-36M]]"
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
**Panda-70M** (Snap Research, CVPR 2024) addresses two chronic bottlenecks in large-scale video dataset construction: (1) raw long videos contain abrupt cuts, gradual fades, and drifting scenes that break single-shot training clips, and (2) no single video-captioning VLM excels across all video styles and modalities. Starting from **3.8M high-resolution YouTube videos** (from `HD-VILA-100M`, mostly 720p), Panda-70M introduces a **two-stage semantics-aware splitting and ImageBind event-stitching pipeline** to produce **70.8 million semantically consistent clips** (~166.8K hours, averaging **8.5 seconds**).

To caption all 70.8M clips accurately at scale, the authors run **8 diverse cross-modality teacher models** (combining video frames, subtitles, and metadata across Video-LLaMA, VideoChat, Video-ChatGPT, BLIP-2, and MiniGPT-4), train a **fine-tuned UMT retrieval selector on 100K human caption preferences** (with hard-negative mining among the 8 candidates) to pick the best caption per clip, and finally distill the entire ensemble into a single fast **Vicuna-7B multimodal student captioner** — improving downstream captioning, retrieval (+7.0% MSR-VTT R@1), and text-to-video generation (AnimateDiff FVD 499.3 $\to$ 421.9).

# Key Idea
> Split long videos cleanly with PySceneDetect + ImageBind semantic stitching, generate 8 cross-modality teacher captions per clip, select the winner via a human-trained UMT hard-negative scorer, and distill the ensemble into one fast student captioner across 70.8M clips.

# Method
1. **Two-Stage Semantics-Aware Splitting & Event Stitching:**
   - *Stage 1 (`cutscene_detect.py`):* Applies **PySceneDetect (`ContentDetector`)** (threshold ~`25–27`, min 15 frames) to cut at hard scene transitions, and recursively splits long uncut segments (`>7s`) into 5-second chunks so gradual fades or semantic drifts are isolated.
   - *Stage 2 (`event_stitching.py`):* Extracts **ImageBind** visual embeddings at clip boundaries:
     - **Stitching:** Re-merges adjacent over-segmented chunks whose boundary ImageBind feature distance satisfies $\le 1.0$.
     - **Filtering:** Discards unstable transition/fade clips whose internal start-to-end semantic drift exceeds the ImageBind threshold.
2. **Multi-Teacher Cross-Modality Captioning (31 $\to$ 8 Teachers):**
   - Evaluates **31 candidate configurations** varying cross-modal inputs (**Visual + Subtitles + Metadata**) across **6 base architectures** (*Video-LLaMA*, *VideoChat*, *VideoChat Text*, *Video-ChatGPT*, *BLIP-2*, *MiniGPT-4*), pruning via human evaluation to **8 diverse teachers** run on every clip.
3. **Hard-Negative UMT Caption Selector (100K Human Annotations):**
   - Human annotators pick the best of the 8 randomized candidate captions on **100K clips**.
   - Fine-tunes **Unmasked Teacher (UMT)** with Video-Text Contrastive (VTC) + Video-Text Matching (VTM) losses and **hard-negative weighting**: winning caption weight `1.0`, the other 7 teacher candidates weight `1.0`, and random cross-video negatives weight `0.01`. Runs across all **70.8M clips** to select the optimal caption (averaging **13.2 words**).
4. **Distilled Multimodal Student Captioner:**
   - Compresses the expensive 8-teacher + selector pipeline into a single **EVA-CLIP + Q-Former + Vicuna-7B** student (8 frames @ $224 \times 224$) with an optional text Q-Former trained using **random text dropout** so the student learns strong visual grounding rather than shortcutting via metadata/subtitles.

# Results
- **Zero-Shot Video Captioning (Table 3 — MSR-VTT / MSVD):**
  - *Official Video-LLaMA:* MSR-VTT B4 5.8 / CIDEr 14.3; MSVD B4 12.7 / CIDEr 38.5.
  - *Video-LLaMA on Panda-2M:* MSR-VTT B4 23.5 / CIDEr 29.1; MSVD B4 31.2 / CIDEr 47.0.
  - **Distilled Vision-Only Student (Panda-70M):** MSR-VTT **B4 25.4 / CIDEr 31.5 / BERT 87.9**; MSVD **B4 32.8 / CIDEr 49.2 / BERT 90.2**.
- **Video–Text Retrieval (Table 5 — UMT on MSR-VTT R@1):** Official UMT **37.2%** T2V $\to$ **Panda-5M 44.2%** (**+7.0 pp** lift).
- **Zero-Shot Text-to-Video Generation (Table 6 — AnimateDiff):** WebVid official baseline **FVD 499.3** (CLIPSim 0.2869) $\to$ **Panda-2M FVD 421.9** (CLIPSim 0.2880).

# Why it Mattered
- Became the **canonical raw/intermediate video clip pool** for the next generation of T2V datasets: both **OpenVid-1M** and **Koala-36M** directly built on Panda-70M's source videos, and **Movie Gen** explicitly adopted Panda-70M's start-transition trimming insight.
- Pioneered **multi-teacher caption ensembling + human-preference retrieval selection + student distillation** for billion-scale video annotation.

# Architectural Pattern
- **Ensemble-Select-Distill Captioning:** Combine heterogeneous multimodal teachers (frames + audio subtitles + metadata) $\to$ train a hard-negative selector on 100K human choices $\to$ distill into one fast student model for scalable inference.
- **Cut-and-Stitch Clip Construction:** Over-split safely (`PySceneDetect` + 5s chunks) then stitch semantically continuous neighbors (`ImageBind`).

# Connections
- **Contemporaries:** [[InternVid A Large-Scale Video-Text Dataset for Multimodal Understanding and Generation (2024)|InternVid]], [[MiraData A Large-Scale Video Dataset with Long Durations and Structured Captions (2024)|MiraData]].
- **Influence:** Served directly as the upstream source pool refined by [[OpenVid-1M A Large-Scale High-Quality Dataset for Text-to-Video Generation (2025)|OpenVid-1M]] (adding aesthetic/DOVER/UniMatch filters + LLaVA-34B dense captions) and [[Koala-36M A Large-Scale Video Dataset Improving Consistency between Fine-Grained Conditions and Video Content (2025)|Koala-36M]] (replacing PySceneDetect with Color-Struct SVM + VTSS + 202-word captions).

# Implementation Notes
- Random text/metadata dropout during student distillation is a crucial trick — without it, captioners lazily echo YouTube titles instead of describing what actually happens in the pixels.
- Open-sourced splitting/stitching scripts (`cutscene_detect.py`, `event_stitching.py`) and 70.8M clip URL/timestamp/caption tables on GitHub.

# Critiques / Limitations
- **No Visual Quality / Motion / Blur Filtering:** Does not apply LAION-Aesthetic, optical-flow, DOVER clarity, or OCR/watermark filters, so raw Panda-70M retains many blurry, static, low-aesthetic, or flickering clips (the exact gap fixed by OpenVid-1M and Koala-36M).
- **Short Captions (13.2 Words Avg):** Concise one-sentence captions work well for retrieval, but lack the camera-motion, lighting, and background density required by modern DiT video generators.
- **Inherited YouTube Biases & Copyright:** Sourced from HD-VILA-100M/YouTube; includes an opt-out takedown mechanism.

# Repro / Resources
- Paper: <https://arxiv.org/abs/2402.19479>
- Official Repo: <https://github.com/snap-research/Panda-70M>
- Project Page: <https://snap-research.github.io/Panda-70M/>

---

# Educational Connections

## Undergraduate-Level Concepts
- **Contrastive & Hard-Negative Learning:** Why weighting the 7 rejected teacher captions at `1.0` vs. random negatives at `0.01` teaches a retrieval selector fine-grained semantic discrimination.
- **Knowledge Distillation:** Compressing an expensive 8-model teacher ensemble + reranker into a single student model.

## Postgraduate-Level Concepts
- **Cross-Modal Teacher Fusion & Modality Dropout:** Exploiting auxiliary metadata/subtitles during teacher annotation while preventing modality shortcutting via random text dropout in the student.
- **Semantic Temporal Segmentation:** Combining low-level pixel cut detectors with foundation-model boundary embeddings (`ImageBind`).

---

# My Notes
- How this connects to my projects: Panda-70M is the bridge between first-gen video corpora (`WebVid-10M`, `HD-VILA-100M`) and modern DiT video datasets (`OpenVid-1M`, `Koala-36M`, `Movie Gen`).
- Open questions: How much better does Panda-70M's student captioner perform if trained with dense 150+ word targets instead of 13-word captions?
- Possible extensions: Great case study for "why you need *both* visual/motion filtering AND dense captions" by comparing Panda-70M directly against OpenVid-1M and Koala-36M.
