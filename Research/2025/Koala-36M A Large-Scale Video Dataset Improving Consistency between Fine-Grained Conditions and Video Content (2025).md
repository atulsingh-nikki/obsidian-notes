---
title: "Koala-36M: A Large-Scale Video Dataset Improving Consistency between Fine-Grained Conditions and Video Content (2025)"
aliases:
  - Koala-36M
  - VTSS
  - Color-Struct SVM
authors:
  - Qiuheng Wang
  - Yukai Shi
  - Jiarong Ou
  - Rui Chen
  - Ke Lin
  - Jiahao Wang
  - Boyuan Jiang
  - Haotian Yang
  - Mingwu Zheng
  - Xin Tao
  - Fei Yang
  - Pengfei Wan
  - Di Zhang
year: 2025
venue: "CVPR 2025"
doi: "10.48550/arXiv.2410.08260"
arxiv: "https://arxiv.org/abs/2410.08260"
code: "https://github.com/KlingAIResearch/Koala-36M"
citations: 0
dataset:
  - Koala-36M (36M clips, ~137.5K hours, 720p)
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
  - "[[MiraData A Large-Scale Video Dataset with Long Durations and Structured Captions (2024)|MiraData]]"
  - "[[OpenVid-1M A Large-Scale High-Quality Dataset for Text-to-Video Generation (2025)|OpenVid-1M]]"
  - "[[Movie Gen A Cast of Media Foundation Models (2024)|Movie Gen]]"
predecessors:
  - "[[Panda-70M Captioning 70M Videos with Multiple Cross-Modality Teachers (2024)|Panda-70M]]"
  - "[[MiraData A Large-Scale Video Dataset with Long Durations and Structured Captions (2024)|MiraData]]"
successors: []
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
**Koala-36M** (Kuaishou / Kling AI Research, CVPR 2025) isolates the pure impact of **video data processing quality**: starting from the **exact same raw web video corpus as Panda-70M**, it replaces every weak link in the curation pipeline to produce **36 million 720p clips** (~137,500 hours, averaging **13.75 seconds** and **202-word structured captions**).

Its three core pipeline innovations are: (1) a learned **Color-Struct SVM (CSS)** transition detector that jumps from PySceneDetect's 45.7% accuracy to **77.4% accuracy / 94.0% recall** on shot cuts; (2) a multi-branch **Training Suitability Assessment (TSA)** network predicting a holistic **Video Training Suitability Score (VTSS)** instead of brittle independent hard thresholds; and (3) **fine-grained metric conditioning** via AdaLN (injecting Clarity, Aesthetic, and Motion scores directly into the DiT during training so users can steer quality at inference time). On VBench, models trained from scratch on Koala-36M jump from Panda-70M's `0.6493` total score to **`0.7460`** (+0.097) using nearly half as many clips.

# Key Idea
> Starting from the exact same raw videos as Panda-70M, replacing brittle shot detectors and hard filter thresholds with Color-Struct SVM splitting, a learned VTSS quality network, 202-word structured captions, and AdaLN metric conditioning boosts VBench total score from 0.649 to 0.746.

# Method
1. **Improved Transition / Shot Splitting (`Color-Struct SVM / CSS`):**
   - Replaces threshold-based `PySceneDetect` (which confuses fast camera/subject motion with scene cuts and misses subtle fades) with a linear **Color-Struct SVM** operating on frame-transition probability distributions.
   - Boosts transition detection accuracy from `45.74%` (`PySceneDetect hsl+edge`, recall `41.46%`) to **`77.41%` accuracy / `93.95%` recall / `75.47%` precision**.
2. **Holistic Quality Filtering (`TSA` Network & `VTSS`):**
   - Independent hard cutoffs on aesthetics, clarity, and motion discard too many useful clips while letting freeze-frames or compression artifacts slip through.
   - Trains a **multi-branch Training Suitability Assessment (TSA)** model predicting a unified scalar **VTSS**:
     - *Dynamic branch:* **3D Swin Transformer** capturing temporal stability and natural motion.
     - *Static branch:* **ConvNeXt** capturing frame sharpness, detail, and aesthetic composition.
     - *Metric branch:* fuses precomputed **Clarity**, **Aesthetic**, and **Motion** scores supervised against human suitability judgments.
3. **Structured 202-Word Video Captioning:**
   - Bootstraps seed structured annotations with **GPT-4V**, then fine-tunes an open-source Video-LLM (LLaVA-style vLLM) to annotate all 36M clips at **202 words average** (vs. ~13.2 words in Panda-70M) across **6 explicit dimensions**: *Subject*, *Actions*, *Environment*, *Visual Language* (lighting/composition/style), *Camera Language* (motion/angle/focal length), and *World Knowledge*.
4. **Fine-Grained Metric Conditioning (Zero Inference Overhead):**
   - Rather than discarding moderate-quality clips completely, embeds scalar **Clarity, Aesthetic, and Motion scores** via frequency embeddings + MLP, adds them to the diffusion timestep embedding, and injects them via **AdaLN**. At inference time, setting high target metric scores steers the generator toward crisp, high-motion outputs.

# Results
- **Controlled T2V Training Comparison on VBench (Table 2, same raw video source):**
  - *Panda-70M baseline (70M clips, 13.2-word captions):* Quality `0.7343`, Semantic `0.3093`, **Total `0.6493`**.
  - *Koala-36M (unconditioned, 36M clips, 202-word captions):* Quality `0.7819`, Semantic `0.4504`, **Total `0.7156`**.
  - **Koala-36M + Metric AdaLN conditioning:** Quality **`0.7846`**, Semantic **`0.5915`**, **Total `0.7460`** (+0.282 jump in Semantic score over Panda-70M!).
- **Dataset Scale:** **36M clips** at **720p**, average duration **13.75s** (~137,500 hours), average caption **202 words**.

# Why it Mattered
- Provided a **clean controlled proof** on an identical raw video corpus (Panda-70M's source videos) that **curation mechanics alone** — accurate shot splitting, learned holistic filtering (VTSS), structured 200-word captions, and metric conditioning — yield a massive leap in T2V quality and semantic fidelity.
- Open-sourced both the **Koala-36M metadata** and the **VTSS/TSA filter model** on Hugging Face, giving the open community production-grade video curation tooling from the Kling AI research team.

# Architectural Pattern
- **Filter AND Condition:** Instead of relying purely on destructive binary filtering (which shrinks unique video diversity), combine a **holistic learned suitability filter (VTSS)** with **continuous quality conditioning (AdaLN)** so the model learns from broader data while generating at top-tier quality on demand.
- **Proprietary Teacher $\to$ Distilled Open Video-LLM Captioner:** Use GPT-4V only on a seed set, then fine-tune a fast open Video-LLM to caption tens of millions of clips economically.

# Connections
- **Contemporaries:** [[Movie Gen A Cast of Media Foundation Models (2024)|Movie Gen]], [[OpenVid-1M A Large-Scale High-Quality Dataset for Text-to-Video Generation (2025)|OpenVid-1M]], [[Wan Open and Advanced Large-Scale Video Generative Models (2025)|Wan]].
- **Influence:** Directly advances the video curation lineage `InternVid -> Panda-70M -> MiraData -> Koala-36M` and demonstrates how Kling-scale industrial teams curate training video.

# Implementation Notes
- Both the dataset metadata (`Koala-36M/Koala-36M-v1`) and the trained TSA/VTSS filter (`Koala-36M/Training_Suitability_Assessment`) are publicly hosted on Hugging Face.
- Injecting Clarity/Aesthetic/Motion via timestep AdaLN adds negligible parameters and zero extra attention tokens compared to stuffing numerical tags into the text prompt.

# Critiques / Limitations
- **Scale Ceiling for Frontier (>1B) DiTs:** The authors explicitly note that 36M clips (~137.5K hours) is **still insufficient for training frontier >1B-parameter video generation models** at full compute optimality.
- **Upfront Extraction Cost:** Computing Clarity, Aesthetic, Motion, CSS transitions, TSA/VTSS scores, and 202-word vLLM captions across tens of millions of videos carries substantial preprocessing GPU cost.

# Repro / Resources
- Paper: <https://arxiv.org/abs/2410.08260>
- Official Repo: <https://github.com/KlingAIResearch/Koala-36M>
- Dataset & TSA/VTSS Model: <https://huggingface.co/datasets/Koala-36M/Koala-36M-v1>

---

# Educational Connections

## Undergraduate-Level Concepts
- **Machine Learning Basics:** Linear SVMs on histogram/distribution features (`Color-Struct SVM`) vs. fixed heuristic thresholds (`PySceneDetect`).
- **Deep Learning Building Blocks:** Adaptive Layer Normalization (**AdaLN**) and sinusoidal frequency embeddings for conditioning neural networks on continuous scalars.

## Postgraduate-Level Concepts
- **Multi-Branch Video Assessment:** Combining 3D spatio-temporal backbones (`3D Swin`) with 2D spatial backbones (`ConvNeXt`) to score video training suitability holistically.
- **Data Filtering vs. Data Conditioning:** Preserving training data volume by turning quality metrics into explicit conditional inputs rather than hard drop thresholds.

---

# My Notes
- How this connects to my projects: The **Filter + AdaLN Condition** idea is a huge design insight for *any* multimodal/generative dataset — instead of throwing away 90% of imperfect clips, teach the model what quality/motion looks like and request high quality at inference time!
- Open questions: How does Koala-36M's VTSS score generalize to non-YouTube domains (e.g., cinema footage, animation, or egocentric video)?
- Possible extensions: Use the Panda-70M vs. Koala-36M controlled comparison (exact same raw videos, +0.097 VBench jump!) as a centerpiece case study in our upcoming data-processing blog post.
