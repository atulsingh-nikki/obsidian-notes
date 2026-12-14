---
title: "InternVid: A Large-Scale Video-Text Dataset for Multimodal Understanding and Generation (2024)"
aliases:
  - InternVid
  - ViCLIP
  - InternVid-10M-FLT
authors:
  - Yi Wang
  - Yinan He
  - Yizhuo Li
  - Kunchang Li
  - Jiashuo Yu
  - Xin Ma
  - Xinyuan Chen
  - Yaohui Wang
  - Ping Luo
  - Ziwei Liu
  - Yali Wang
  - Limin Wang
  - Yu Qiao
year: 2024
venue: "ICLR 2024 (Spotlight)"
doi: "10.48550/arXiv.2307.06942"
arxiv: "https://arxiv.org/abs/2307.06942"
code: "https://github.com/OpenGVLab/InternVideo/tree/main/Data/InternVid"
citations: 0
dataset:
  - InternVid (234M video-text clips, 7.1M videos, ~760K hours)
  - InternVid-10M-DIV / InternVid-10M-FLT / InternVid-Aesthetics-18M
tags:
  - paper
  - deep-learning
  - video-understanding
  - video-generation
  - video-data-curation
  - data-curation
  - captioning
fields:
  - vision
  - video-understanding
  - multimodal-learning
  - data-centric-ai
related:
  - "[[Panda-70M Captioning 70M Videos with Multiple Cross-Modality Teachers (2024)|Panda-70M]]"
  - "[[OpenVid-1M A Large-Scale High-Quality Dataset for Text-to-Video Generation (2025)|OpenVid-1M]]"
  - "[[MiraData A Large-Scale Video Dataset with Long Durations and Structured Captions (2024)|MiraData]]"
  - "[[V-JEPA 2 Self-Supervised Video Models Enable Understanding Prediction and Planning (2025)|V-JEPA 2]]"
predecessors:
  - "[[CLIP Learning Transferable Visual Models From Natural Language Supervision (2021)|CLIP]]"
successors:
  - "[[Panda-70M Captioning 70M Videos with Multiple Cross-Modality Teachers (2024)|Panda-70M]]"
  - "[[OpenVid-1M A Large-Scale High-Quality Dataset for Text-to-Video Generation (2025)|OpenVid-1M]]"
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
**InternVid** (OpenGVLab / Shanghai AI Lab, ICLR 2024 Spotlight) is one of the largest open video-text pretraining corpora built for both video understanding and video generation: **234 million clips** (4.1B words) sliced from **7.1 million YouTube videos** (~760K hours, 85% at 720p, mostly watermark-free compared to WebVid-10M).

Rather than relying on noisy user titles or raw ASR transcripts, InternVid introduces a **multi-scale automated video captioning pipeline** — pairing **BLIP-2** on middle frames (coarse) with low-FPS **Tag2Text** frame descriptions synthesized into cohesive video captions via an LLM (**Vicuna**) — and demonstrates via **ViCLIP** ablations that **diversity sampling (`InternVid-10M-DIV`) + video–text alignment filtering (`InternVid-10M-FLT`, top 30% `UMT-SIM`)** on just 10M clips beats naive scaling to **200M unfiltered clips** on zero-shot action recognition and retrieval.

# Key Idea
> Scale watermark-free video-text pretraining to 234M clips via PySceneDetect splitting and multi-scale frame-to-LLM captioning — while proving that diversity + alignment filtering on 10M clips (`InternVid-10M-FLT`) beats 200M unfiltered clips.

# Method
1. **Global Multi-Scenario Sourcing:** Harvests **7.1M YouTube videos** (~760K hours; avg raw video ~6.4 min) across multiple countries/languages using action and popularity queries spanning **16 scenarios**, filtered with safe queries + a binary NSFW classifier.
2. **Scene Splitting & Basic Dynamics Gating:** Slices raw videos via **PySceneDetect** (threshold `27`) into clips averaging **11.7s** (~85% between 0–10s), automatically discarding static clips and extreme slideshow-like dynamics.
3. **Multi-Scale Automated Captioning (avg 17.6 words):**
   - *Coarse scale:* **BLIP-2** captions the middle frame of each clip.
   - *Fine scale:* lightweight **Tag2Text** captions frames at low FPS (objects, scenes, actions), and a pretrained LLM (**Vicuna**) synthesizes those per-frame descriptions into a coherent temporal video caption.
4. **Curated Task-Specific Subsets:**
   - **`InternVid-10M-DIV`:** Samples clips inversely proportional to source video length to minimize within-video redundancy and maximize distinct-video diversity.
   - **`InternVid-10M-FLT`:** Combines `DIV` with **Unmasked Teacher Similarity (`UMT-SIM`)**, keeping only clips in the **top 30%** of video–caption cosine similarity.
   - **`InternVid-Aesthetics-18M` / `InternVid-10M-AES`:** Uniformly samples 4 frames per clip, scores each with the **LAION aesthetic predictor**, takes the maximum score (e.g., $\ge 4$), and targets text-to-video generation.

# Results
- **Zero-Shot Action Recognition (`ViCLIP-L`, Top-1 / Avg %, Table 3):**
  - *WebVid-10M:* K400 59.88 / 71.03, K600 58.66 / 69.84, K700 50.23 / 61.86.
  - *InternVid-200M (unfiltered):* K400 59.80 / 71.09, K600 57.80 / 69.34, K700 49.30 / 61.25.
  - *InternVid-10M-DIV:* K400 63.00 / 74.15, K600 60.68 / 72.07, K700 52.50 / 64.59.
  - **InternVid-10M-FLT (10M curated):** **K400 64.80 / 75.70**, **K600 62.20 / 73.53**, **K700 54.30 / 66.38** (+5.0 pp K400 over 20× larger unfiltered InternVid-200M!).
- **Zero-Shot Video–Text Retrieval (`ViCLIP` T2V / V2T R@1 %, Table 5):**
  - *WebVid-10M:* MSR-VTT 35.6 / 33.1, MSVD 45.3 / 69.0, DiDeMo 14.5 / 23.3.
  - **InternVid-10M-FLT:** MSR-VTT **42.4 / 41.3**, MSVD **49.1 / 75.1**, DiDeMo **18.4 / 27.9**, LSMDC **20.1 / 16.9**.
- **Zero-Shot Text-to-Video Generation (UCF-101 / MSR-VTT, Table 6/7):** Adding `InternVid-Aesthetics-18M` to a WebVid-10M T2V baseline improves **IS 13.97 $\to$ 21.04**, **FID 98.25 $\to$ 60.25**, **FVD 705.25 $\to$ 616.51**, and **CLIPSIM 0.2657 $\to$ 0.2951**.

# Why it Mattered
- Proved for **video** the exact same data-centric law DataComp proved for images: **10M diverse, alignment-filtered clips (`InternVid-10M-FLT`) outperform 200M raw clips** by +5% on Kinetics-400 zero-shot!
- Pioneered the **frame captioner (`Tag2Text`) $\to$ LLM temporal synthesis (`Vicuna`)** pattern that scaled video captioning past 200M clips before native Video-LLMs became cheap enough to run at scale.

# Architectural Pattern
- **Frame-to-LLM Multi-Scale Video Captioning:** Run a fast image tagger/captioner on sparse keyframes and summarize across time with an LLM, then decouple **understanding subsets** (`DIV + UMT-SIM`) from **generation subsets** (`LAION-Aesthetic`).

# Connections
- **Contemporaries:** [[DataComp In Search of the Next Generation of Multimodal Datasets (2023)|DataComp]], [[Panda-70M Captioning 70M Videos with Multiple Cross-Modality Teachers (2024)|Panda-70M]].
- **Influence:** Set the foundation for the subsequent video-curation wave (`InternVid -> Panda-70M -> OpenVid-1M / MiraData -> Koala-36M`).

# Implementation Notes
- Does not include optical flow scoring, OCR density filtering, or explicit copy-detection deduplication in the base 234M pool — making the `DIV`, `FLT`, and `AES` filtered splits far more practical than the raw 234M dump.
- Metadata and subset indices are hosted on Hugging Face under `OpenGVLab`.

# Critiques / Limitations
- **YouTube / Copyright Domain Skew:** Public YouTube availability excludes or under-represents surveillance, professional sports broadcasts, feature films, and formal documentaries.
- **Short Caption Ceiling:** Averaging 17.6 words captures core action/subject semantics well for ViCLIP retrieval, but lacks the dense camera/lighting/motion detail later shown critical for DiT video generation (cf. MiraData 318 words, Koala-36M 202 words).
- **Inherited Biases & Residual Privacy:** Web-mined videos carry demographic skews and automated captioners miss fine-grained attributes.

# Repro / Resources
- Paper: <https://arxiv.org/abs/2307.06942>
- Official Repo: <https://github.com/OpenGVLab/InternVideo/tree/main/Data/InternVid>
- Hugging Face Collection: <https://huggingface.co/collections/OpenGVLab/internvid-65b9aa0a89e2f69d07d46b00>

---

# Educational Connections

## Undergraduate-Level Concepts
- **Sampling & Diversity:** Inverse-video-length sampling (`DIV`) to prevent long single videos from flooding training batches with redundant clips.
- **Multimodal Similarity Filtering:** Top-30% cosine similarity thresholding (`UMT-SIM`) between video and caption embeddings.

## Postgraduate-Level Concepts
- **Quality vs. Quantity in Video Pretraining:** Empirical demonstration that 10M curated clips (`FLT`) beat 200M uncurated clips across zero-shot transfer.
- **Multi-Scale Caption Distillation:** Combining single-frame global semantics (`BLIP-2`) with sparse temporal frame captions summarized by an LLM.

---

# My Notes
- How this connects to my projects: The `InternVid-10M-FLT` (64.8% K400) vs. `InternVid-200M` (59.8% K400) result is one of the sharpest quantitative arguments in all of video ML for curating before scaling!
- Open questions: How much of `DIV`'s huge jump (+6.3% K400 over random 10M) comes purely from eliminating near-duplicate clips from the same source video?
- Possible extensions: Use the `InternVid -> Panda-70M -> OpenVid-1M -> Koala-36M` progression to trace how video caption lengths evolved (`17.6 -> 13.2 -> 126.5 -> 202 words`) alongside shot splitting and motion filters.
