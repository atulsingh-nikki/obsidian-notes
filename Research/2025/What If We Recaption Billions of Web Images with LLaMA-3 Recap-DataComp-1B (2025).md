---
title: "What If We Recaption Billions of Web Images with LLaMA-3? (Recap-DataComp-1B) (2025)"
aliases:
  - Recap-DataComp-1B
  - Recap-CLIP
authors:
  - Xianhang Li
  - Haoqin Tu
  - Mude Hui
  - Zeyu Wang
  - Bingchen Zhao
  - Junfei Xiao
  - Sucheng Ren
  - Jieru Mei
  - Qing Liu
  - Huangjie Zheng
  - Yuyin Zhou
  - Cihang Xie
year: 2025
venue: "ICML 2025"
doi: "10.48550/arXiv.2406.08478"
arxiv: "https://arxiv.org/abs/2406.08478"
code: "https://github.com/UCSC-VLAA/Recap-DataComp-1B"
citations: 0
dataset:
  - DataComp-1B (source pool)
  - Recap-DataComp-1B (~1.3B recaptioned web images)
  - LLaVA-665k & HQ-Edit (~200k GPT-4V/DALL-E 3 pairs)
tags:
  - paper
  - deep-learning
  - multimodal
  - synthetic-data
  - captioning
  - image-data-curation
  - clip
  - diffusion-transformer
fields:
  - vision
  - multimodal-learning
  - generative-models
  - data-centric-ai
related:
  - "[[Improving Image Generation with Better Captions DALL-E 3 (2023)|DALL-E 3]]"
  - "[[DataComp In Search of the Next Generation of Multimodal Datasets (2023)|DataComp]]"
  - "[[SigLIP 2 Multilingual Vision-Language Encoders with Improved Semantic Understanding Localization and Dense Features (2025)|SigLIP 2]]"
predecessors:
  - "[[Improving Image Generation with Better Captions DALL-E 3 (2023)|DALL-E 3]]"
  - "[[DataComp In Search of the Next Generation of Multimodal Datasets (2023)|DataComp]]"
successors: []
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
OpenAI's DALL-E 3 paper proved that dense synthetic recaptioning dramatically boosts text-to-image models, yet both the captioner and dataset remained closed. **Recap-DataComp-1B** (ICML 2025; arXiv June 2024) brings billion-scale synthetic recaptioning into the open-source ecosystem by fine-tuning **`LLaVA-1.5-LLaMA-3-8B`** (CLIP ViT-L/14 + 2-layer MLP + LLaMA-3-8B, further tuned on ~200k `HQ-Edit` pairs) and recaptioning **~1.3 billion images** from **DataComp-1B** — expanding average caption length nearly **4.8×** from **10.22 words** to **49.43 words**.

Crucially, the authors systematically test synthetic-vs.-original caption mixing across **both discriminative (CLIP)** and **generative (DiT)** pretraining and uncover a sharp divergence: **discriminative CLIP** suffers on ImageNet zero-shot classification if trained on 100% recaptions and requires blending original alt-text (optimal retrieval around 60% recaptions; best classification/retrieval balance at 20% recaptions), whereas **generative T2I DiT** achieves its strongest FID (**$-$8.4**), CLIP score (**+3.1%**), and GPT-4V preference (**+1.1/5**) at **90%–100% synthetic recaptions**.

# Key Idea
> Open-source 1.3B LLaMA-3-8B synthetic image recaptions (`Recap-DataComp-1B`), revealing that generative T2I models thrive on 90–100% dense recaptions while discriminative CLIP models require a hybrid mix with original short alt-text.

# Method
1. **Open-Source Captioner (`LLaVA-1.5-LLaMA-3-8B`):**
   - Frozen **CLIP ViT-L/14** vision encoder + 2-layer MLP projector + **LLaMA-3-8B** backbone.
   - Trained in three stages: (1) MLP alignment, (2) visual instruction tuning on **LLaVA-665k**, and (3) specialized descriptive tuning on **HQ-Edit** (~200k high-resolution GPT-4V / DALL-E 3 pairs) for richer visual grounding.
2. **Billion-Scale Recaptioning Compute:**
   - Runs greedy decoding (max 128 output tokens) across **~1.3B DataComp-1B images**.
   - Throughput: **382 images/sec** on a **TPU-v4-256** pod (~**29 days** total compute).
   - Average caption length grows from **10.22 words** (raw DataComp-1B alt-text) to **49.43 words** (~4.8× richer).
3. **Caption Mixing Ratio ($p$):**
   - During training, sample the **original alt-text with probability $p$** and the **synthetic recaption with probability $1 - p$**:
     - *Discriminative CLIP:* $p = 0.0$ (100% synthetic) hurts ImageNet zero-shot; $p = 0.4$ (60% synthetic) maximizes retrieval; $p = 0.8$ (20% synthetic) preserves ImageNet accuracy while delivering strong retrieval gains.
     - *Generative T2I DiT:* $p = 0.1$ (90% synthetic) or $p = 0.0$ (100% synthetic) performs best.

# Results
- **Discriminative CLIP ViT-B/16 (Table 3):**
  - *Raw DataComp-1B ($p = 1.0$):* ImageNet-1K **70.5%**, COCO R@1 I$\to$T **59.5%** / T$\to$I **38.9%**, Flickr30k R@1 I$\to$T **84.1%** / T$\to$I **64.4%**.
  - *Recap-DataComp-1B ($p = 0.8$, 20% synthetic):* ImageNet-1K **69.8%** ($-$0.7%), COCO R@1 I$\to$T **62.8%** (**+3.3%**), T$\to$I **42.7%** (**+3.8%**), Flickr30k I$\to$T **86.7%** (**+2.6%**), T$\to$I **67.1%** (**+2.7%**).
  - Across ViT scales (including L/14, L/16, H/14), Recap-CLIP delivers **+3.1% to +5.0%** average zero-shot retrieval gains (up to +5.6% on Flickr30k and +8.4% on COCO).
- **Generative T2I DiT on COCO-30K (Table 7):**
  - *DiT-Base/4 (Recap vs. Raw DataComp-1B):* **FID $-$8.4** (better), **CLIP Score +3.1%**, **Recap-CLIP Score +8.4%**, **GPT-4V alignment +1.1** points (1–5 scale, 3,000 images).
  - *Scaled DiT-L/2 ($p = 0.0$, pure recaptions):* **FID 25.14**, **CLIP Score 34.82**.

# Why it Mattered
- Democratized billion-scale synthetic image recaptioning by releasing **1.3B open synthetic captions** plus the exact captioner weights (`tennant/llava-llama-3-8b-hqedit`) on Hugging Face.
- Established the **task-dependent synthetic mixing law**: generative models want near-100% dense descriptions, whereas discriminative contrastive encoders need raw entity-rich alt-text blended back in.

# Architectural Pattern
- **Offline VLM Recaptioning + Stochastic Mix Ratio $p$:** Keep *both* raw web alt-text and dense VLM recaptions side-by-side in Parquet shards, and tune the mixing probability $p$ per downstream training objective (CLIP vs. DiT).

# Connections
- **Contemporaries:** [[Improving Image Generation with Better Captions DALL-E 3 (2023)|DALL-E 3]], [[SigLIP 2 Multilingual Vision-Language Encoders with Improved Semantic Understanding Localization and Dense Features (2025)|SigLIP 2]], [[Panda-70M Captioning 70M Videos with Multiple Cross-Modality Teachers (2024)|Panda-70M]].
- **Influence:** `Recap-DataComp-1B` became a standard open dataset for long-context CLIP encoders, open T2I DiT models, and multimodal VLM pretraining.

# Implementation Notes
- Standard 77-token CLIP text encoders truncate 50–128 token dense recaptions; unlocking full gains often pairs Recap-DataComp-1B with extended-context text encoders.
- Storing recaptions alongside original alt-text lets a single dataset serve both discriminative and generative training runs simply by changing $p$.

# Critiques / Limitations
- **Classification Degradation at $p = 0.0$:** Pure dense recaptions dilute short, entity-focused web labels (brand names, species, landmarks), hurting zero-shot ImageNet classification.
- **VLM Hallucinations & Bias:** `LLaVA-1.5-LLaMA-3-8B` occasionally hallucinates objects/attributes and propagates pretraining biases of CLIP/LLaMA-3.
- **Compute Footprint:** Recaptioning 1.3B images still required ~29 days on TPU-v4-256 even with an 8B model and greedy decoding.

# Repro / Resources
- Paper: <https://arxiv.org/abs/2406.08478>
- Official Repo: <https://github.com/UCSC-VLAA/Recap-DataComp-1B>
- Dataset (Hugging Face): <https://huggingface.co/datasets/UCSC-VLAA/Recap-DataComp-1B>
- Captioner Checkpoint: `tennant/llava-llama-3-8b-hqedit`

---

# Educational Connections

## Undergraduate-Level Concepts
- **Probability & Mixture Sampling:** Bernoulli caption-mixing parameter $p \in [0, 1]$ balancing short entity labels against dense scene descriptions.
- **Evaluation Metrics:** Cross-modal retrieval Recall@1 (I$\to$T and T$\to$I) vs. zero-shot classification accuracy vs. Fréchet Inception Distance (FID).

## Postgraduate-Level Concepts
- **Discriminative vs. Generative Supervision Density:** Why generative models require high-entropy complete descriptions of every visual attribute, whereas contrastive classifiers benefit from concise taxonomic/entity labels.

---

# My Notes
- How this connects to my projects: Gives hard empirical proof (with open weights and open data!) of *when* synthetic recaptioning helps and *when* 100% synthetic data hurts.
- Open questions: Does recaptioning with an OCR-aware VLM (like Qwen2-VL or SigLIP-2-style captioners) eliminate the ImageNet drop at $p = 0.0$?
- Possible extensions: Contrast Recap-DataComp-1B's image caption mixing ($p = 0.8$ vs. $p = 0.0$) with Nemotron-CC's real+synthetic LLM text blend in our upcoming blog post.
