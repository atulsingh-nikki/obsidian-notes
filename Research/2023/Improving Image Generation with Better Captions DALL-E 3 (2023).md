---
title: "Improving Image Generation with Better Captions (DALL-E 3) (2023)"
aliases:
  - DALL-E 3
  - Better Captions
  - Synthetic Recaptioning
authors:
  - James Betker
  - Gabriel Goh
  - Li Jing
  - Tim Brooks
  - Jianfeng Wang
  - Linjie Li
  - Long Ouyang
  - Juntang Zhuang
  - Joyce Lee
  - Yufei Guo
  - Wesam Manassra
  - Prafulla Dhariwal
  - Casey Chu
  - Yunxin Jiao
  - Aditya Ramesh
year: 2023
venue: "OpenAI Technical Report (2023)"
doi: ""
arxiv: "https://cdn.openai.com/papers/dall-e-3.pdf"
code: "https://github.com/openai/dalle3-eval-samples"
citations: 0
dataset:
  - Proprietary web image corpus recaptioned 95% DSC / 5% raw alt-text
  - MSCOCO Captions
  - DrawBench
  - T2I-CompBench
tags:
  - paper
  - deep-learning
  - image-generation
  - synthetic-data
  - captioning
  - data-curation
  - diffusion
fields:
  - vision
  - generative-models
  - multimodal-learning
  - data-centric-ai
related:
  - "[[What If We Recaption Billions of Web Images with LLaMA-3 Recap-DataComp-1B (2025)|Recap-DataComp-1B]]"
  - "[[Movie Gen A Cast of Media Foundation Models (2024)|Movie Gen]]"
  - "[[Koala-36M A Large-Scale Video Dataset Improving Consistency between Fine-Grained Conditions and Video Content (2025)|Koala-36M]]"
  - "[[LAION-5B An Open Large-Scale Dataset for Training Next Generation Image-Text Models (2022)|LAION-5B]]"
predecessors:
  - "[[CLIP Learning Transferable Visual Models From Natural Language Supervision (2021)|CLIP]]"
  - "[[LAION-5B An Open Large-Scale Dataset for Training Next Generation Image-Text Models (2022)|LAION-5B]]"
successors:
  - "[[What If We Recaption Billions of Web Images with LLaMA-3 Recap-DataComp-1B (2025)|Recap-DataComp-1B]]"
  - "[[Movie Gen A Cast of Media Foundation Models (2024)|Movie Gen]]"
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
**DALL-E 3** (*Improving Image Generation with Better Captions*, OpenAI 2023) catalyzed one of the biggest data-centric paradigm shifts in generative AI: diagnosing that text-to-image (T2I) models fail to follow detailed prompts not primarily because of diffusion architecture limits, but because **web-scraped alt-text systematically omits backgrounds, spatial arrangements, colors, object counts, styles, and visible text**.

OpenAI solves this by training a **bespoke autoregressive image captioner** (conditioned on CLIP visual features) fine-tuned to generate long, paragraph-length **Descriptive Synthetic Captions (DSC)**, replacing raw alt-text across their training corpus at a **95% synthetic / 5% ground-truth blend**, and pairing the diffusion generator (with a **T5-XXL** text encoder and a bespoke diffusion VAE decoder) with **inference-time GPT-4 prompt upsampling** to match short user queries to the dense training caption distribution. The resulting DALL-E 3 model leaps ahead of DALL-E 2 and SDXL across MSCOCO CLIP score, DrawBench (81.0% vs. 51.1% SDXL), T2I-CompBench, and blind human ELO evaluations.

# Key Idea
> Replace noisy, sparse web alt-text with 95% VLM-generated Descriptive Synthetic Captions (DSC) during training — and use an LLM at inference time to upsample short user prompts into that exact dense distribution.

# Method
1. **Bespoke Image Captioner:**
   - Autoregressive language model conditioned on compressed visual representations $F(i)$ from a pre-trained CLIP image encoder, pre-trained jointly with next-token log-likelihood $\sum_{(i,t)} \sum_{j=1}^N \log P_\theta(t_j \mid t_{<j}, F(i))$ and CLIP alignment.
   - Fine-tuned into two variants to ablate caption detail:
     - **Short Synthetic Captions (SSC):** describes only the main subject.
     - **Descriptive Synthetic Captions (DSC):** paragraph-length descriptions detailing main subjects, background surroundings, spatial layout, counts, colors, sizes, artistic styles, and prominent visible scene text.
2. **Synthetic-to-Ground-Truth Blending (95% / 5%):**
   - Ablated DSC/raw-web blends at **65%, 80%, 90%, and 95% synthetic**.
   - 65% lagged badly and was terminated early; prompt-following improved monotonically up to **95% DSC + 5% ground-truth web captions** (keeping 5% raw text guards against synthetic distribution overfitting and preserves niche proper nouns).
3. **Generator & Decoder Architecture:** Latent diffusion model conditioned on **T5-XXL** text embeddings, decoded through a **bespoke diffusion decoder** over a Rombach-style VAE latent space for sharper fine textures and rendered text.
4. **Inference-Time Prompt Upsampling:** Because training on 95% paragraph-length DSC creates a train–test mismatch with terse user prompts, **GPT-4** automatically rewrites user prompts at inference time into detailed DSC-style paragraphs before passing them to DALL-E 3.

# Results
- **Automated Prompt-Following Evaluations (Table 1):**
  - **MSCOCO CLIP Score:** DALL-E 3 **32.0** vs. DALL-E 2 31.4, SDXL 1.0+Refiner 30.5.
  - **DrawBench Short (GPT-V % correct):** DALL-E 3 **70.4%** vs. DALL-E 2 49.0%, SDXL 46.9%.
  - **DrawBench Upsampled / Long (GPT-V % correct):** DALL-E 3 **81.0%** vs. DALL-E 2 52.4%, SDXL 51.1%.
  - **T2I-CompBench B-VQA:** Colors **81.1%** (vs. SDXL 61.9%), Shape **67.5%** (vs. 61.9%), Texture **80.7%** (vs. 55.2%).
- **Blind Human Evaluation ELO Scores (Table 2):**
  - *Prompt Following (DALL-E 3 Eval):* **DALL-E 3 +153.3** vs. Midjourney v5.2 $-104.8$, SDXL $-189.5$.
  - *Style (DALL-E 3 Eval):* **DALL-E 3 +74.0** vs. Midjourney v5.2 $+30.9$, SDXL $-95.7$.
  - *Coherence (MSCOCO):* **DALL-E 3 +71.0** vs. Midjourney v5.2 $+48.9$, SDXL $-84.2$.
  - *DrawBench ELO:* **DALL-E 3 +61.7** vs. SDXL $-34.0$, DALL-E 2 $-79.3$.

# Why it Mattered
- Permanently changed **every** image and video generative pretraining pipeline afterward: almost no frontier T2I or T2V model (Recap-DataComp-1B, Movie Gen, MiraData, Koala-36M, Wan) trains solely on raw web alt-text anymore — **synthetic VLM recaptioning + inference prompt upsampling** became universal standard practice.
- Proved that fixing **label/caption density** on existing images can deliver larger quality leaps than scaling generator parameters alone.

# Architectural Pattern
- **Recaption + Mix (95/5) + Inference Upsample:** Train a dedicated descriptive captioner $\to$ replace 95% of raw alt-text with dense synthetic paragraphs (retaining 5% raw text for entity coverage) $\to$ rewrite short user prompts at test time with an LLM to close the distribution gap.

# Connections
- **Contemporaries:** [[DataComp In Search of the Next Generation of Multimodal Datasets (2023)|DataComp]], [[PaLI A Jointly-Scaled Multilingual Language-Image Model and WebLI (2023)|PaLI / WebLI]].
- **Influence:** Directly inspired open-source billion-scale recaptioning in [[What If We Recaption Billions of Web Images with LLaMA-3 Recap-DataComp-1B (2025)|Recap-DataComp-1B]] and dense video captioning + prompt rewriting in [[Movie Gen A Cast of Media Foundation Models (2024)|Movie Gen]], [[Koala-36M A Large-Scale Video Dataset Improving Consistency between Fine-Grained Conditions and Video Content (2025)|Koala-36M]], and [[Wan Open and Advanced Large-Scale Video Generative Models (2025)|Wan]].

# Implementation Notes
- Evaluation prompts and baseline image samples are publicly available at `openai/dalle3-eval-samples`; model weights and training corpus remain closed.
- Blending 5% raw captions is crucial when training on synthetic captions to prevent loss of rare world entities and stylistic variety.

# Critiques / Limitations
- **Weak Spatial Prepositions:** Positional words ("to the left of", "underneath", "behind") remain unreliable because the synthetic captioner itself often mislabels fine spatial relations.
- **Subword Text-Rendering Errors:** Dropped or garbled letters in rendered text persist because **T5-XXL** tokenizes whole words/subwords rather than characters.
- **Captioner Hallucinations & Uniform Style:** The captioner occasionally hallucinates objects, miscounts items, drops fine taxonomic specificity, and injects repetitive phrasing across 95% of training captions.

# Repro / Resources
- Paper (PDF): <https://cdn.openai.com/papers/dall-e-3.pdf>
- Official Eval Samples Repo: <https://github.com/openai/dalle3-eval-samples>

---

# Educational Connections

## Undergraduate-Level Concepts
- **Conditional Probability & Autoregressive Modeling:** Next-token maximum likelihood $\log P_\theta(t_j \mid t_{<j}, F(i))$ for image-to-text caption generation.
- **Train–Test Distribution Shift:** Why training on long descriptive paragraphs requires inference-time prompt upsampling to align with short human inputs.

## Postgraduate-Level Concepts
- **Synthetic Supervision & Data-Centric Generative Modeling:** How noisy, partial conditioning signals (raw web alt-text) force generative models to marginalize out unspecified attributes — and why dense captions tighten the conditional distribution $p(x \mid c)$.

---

# My Notes
- How this connects to my projects: One of the cleanest single-idea papers in modern ML — literally proving that *rewriting the captions* of your dataset transforms generative model controllability.
- Open questions: Why does 95% synthetic recaptioning help generative T2I models massively while pure 100% recaptioning hurts discriminative CLIP ImageNet accuracy (as shown in Recap-DataComp-1B)?
- Possible extensions: Pair DALL-E 3 (generative optimal = ~95% synthetic) directly with Recap-DataComp-1B (discriminative CLIP optimal = 20–60% synthetic) in our data-processing blog post!
