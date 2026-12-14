---
title: "PaLI: A Jointly-Scaled Multilingual Language-Image Model and WebLI (2023)"
aliases:
  - PaLI
  - WebLI
  - PaLI-17B
authors:
  - Xi Chen
  - Xiao Wang
  - Soravit Changpinyo
  - AJ Piergiovanni
  - Piotr Padlewski
  - Daniel Salz
  - Sebastian Goodman
  - Adam Grycner
  - Basil Mustafa
  - Lucas Beyer
  - Alexander Kolesnikov
  - Xiaohua Zhai
  - Neil Houlsby
  - Radu Soricut
  - et al.
year: 2023
venue: "ICLR 2023 (Notable-Top-5%)"
doi: "10.48550/arXiv.2209.06794"
arxiv: "https://arxiv.org/abs/2209.06794"
code: "https://github.com/google-research/big_vision"
citations: 0
dataset:
  - WebLI (10B images, 12B alt-texts, 29B OCR annotations, 109 languages)
  - WebLI Top-10% (~1B curated image-text pairs)
  - CC3M-35L
tags:
  - paper
  - deep-learning
  - multimodal
  - vision-language
  - image-data-curation
  - multilingual
  - ocr
fields:
  - vision
  - nlp
  - multimodal-learning
  - data-centric-ai
related:
  - "[[SigLIP 2 Multilingual Vision-Language Encoders with Improved Semantic Understanding Localization and Dense Features (2025)|SigLIP 2]]"
  - "[[LAION-5B An Open Large-Scale Dataset for Training Next Generation Image-Text Models (2022)|LAION-5B]]"
  - "[[DataComp In Search of the Next Generation of Multimodal Datasets (2023)|DataComp]]"
  - "[[Demystifying CLIP Data MetaCLIP (2024)|MetaCLIP]]"
predecessors:
  - "[[CLIP Learning Transferable Visual Models From Natural Language Supervision (2021)|CLIP]]"
successors:
  - "[[SigLIP 2 Multilingual Vision-Language Encoders with Improved Semantic Understanding Localization and Dense Features (2025)|SigLIP 2]]"
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
**PaLI** (*Pathways Language and Image*) demonstrates the power of jointly scaling both the vision backbone (**ViT-e**, 4B parameters) and the multilingual language backbone (**mT5-XXL**, 13B parameters) into a unified 17B encoder–decoder model. To feed this scale across 100+ languages, Google Research introduces **WebLI** (*Web Language-Image*) — one of the largest and most systematically curated multilingual image-text corpora ever documented: **10 billion images**, **12 billion alt-texts**, and **29 billion OCR image-text pairs** across **109 languages**.

Crucially, PaLI does not train blindly on all 10B noisy web pairs. It scores cross-modal alignment via semi-supervised image/text embeddings, retains only the **top 10% (~1B highest-scoring pairs)**, runs **SafeSearch** safety filtering and **Cloud DLP PII scrubbing**, performs **near-duplicate decontamination against 68 evaluation benchmarks**, and trains across 8 unified sequence-to-sequence tasks (including split-captioning, OCR, multilingual VQA, and text-formatted object detection). WebLI subsequently became the backbone pretraining corpus for Google's **SigLIP**, **SigLIP 2**, and **PaliGemma** model families.

# Key Idea
> Jointly scale vision (4B ViT-e) and multilingual language (13B mT5) on WebLI — harvesting 10B web images with OCR across 109 languages, filtering down to the top 10% (~1B pairs), decontaminating 68 benchmarks, and unifying 8 vision-language tasks in seq2seq form.

# Method
### WebLI Data Collection & Curation Pipeline
1. **Multilingual Web Harvest:** Collects **10 billion public web images** paired with **12 billion alt-texts** (plus host page titles) spanning **109 languages**.
2. **Dense Scene-Text OCR Extraction:** Runs Google Cloud Vision API OCR on every image to harvest **29 billion image-OCR annotations** (text + bounding boxes), supplying rich visually situated text supervision missing from raw alt-text.
3. **Top-10% Cross-Modal Quality Filtering (10B $\to$ ~1B):** Scores image–text pairs via cosine similarity between graph-semi-supervised image embeddings and contrastively trained text embeddings, keeping only the **top 10% (~1B pairs)** for PaLI pretraining.
4. **Safety & PII Scrubbing:** Filters unsafe imagery via Google Cloud Vision **SafeSearch** and removes text PII via Google Cloud **Data Loss Prevention (DLP)** API.
5. **68-Benchmark Near-Duplicate Decontamination:** Runs aggressive near-duplicate image removal against the train, validation, and test splits of **68 vision and VLM benchmarks**.

### Unified Multi-Task Pretraining (8 Seq2Seq Objectives)
- **Span Corruption** (~100M text-only T5-style examples), **Split-Captioning (`SplitCap`)** on WebLI alt-text, **Multilingual Captioning** (`CC3M-35L`), **OCR prediction** (WebLI OCR), **English & Cross-Lingual VQA**, **VQG**, **Object-Aware VQA**, and **Object Detection** formatted natively as text tokens.

# Results
- **Image Captioning (CIDEr, PaLI-17B):** COCO Karpathy test **149.1** (beating BEiT-3 147.6 & CoCa 143.6 without CIDEr optimization); NoCaps **127.0** val / **124.4** test; TextCaps **160.4** test; VizWiz-Cap **123.0–124.7** test.
- **VQA (Open-Vocabulary Generation, PaLI-17B):** **VQAv2 84.3%** (vs. Flamingo 82.1%, CoCa 82.3%); **OK-VQA 64.5%**; **TextVQA 73.1%**; **VizWiz-QA 73.3%**.
- **Multilingual Captioning (XM3600, 35 languages):** **53.60** avg CIDEr (English 98.1, French 75.5, Thai 72.1, Hebrew 46.8, Chinese 36.5, Hindi 31.3).
- **Classification (ImageNet-1K):** ViT-e (4B) reaches **90.9%** fine-tuned Top-1 (85.2% 10-shot, 85.8% 25-shot); PaLI-17B generative zero-shot hits **72.11%**.

# Why it Mattered
- Documented Google's flagship **WebLI** collection and filtering recipe — showing how combining **multilingual alt-text + massive automated OCR + top-10% alignment filtering + 68-benchmark decontamination** creates a universal multimodal foundation dataset.
- Directly underpins Google's later open-weights vision-language ecosystems (**SigLIP**, **SigLIP 2**, **PaliGemma**).

# Architectural Pattern
- **Multilingual harvest + automated OCR enrichment + top-10% alignment cut:** Treat raw web images as a multi-signal container (alt-text + page title + OCR scene text) and convert every vision task into unified sequence-to-sequence text targets.

# Connections
- **Contemporaries:** [[LAION-5B An Open Large-Scale Dataset for Training Next Generation Image-Text Models (2022)|LAION-5B]], CoCa (2022), Flamingo (2022).
- **Influence:** WebLI directly powers [[SigLIP 2 Multilingual Vision-Language Encoders with Improved Semantic Understanding Localization and Dense Features (2025)|SigLIP 2]] (already in this vault) and Google's PaliGemma family.

# Implementation Notes
- Both WebLI and PaLI-17B weights remain proprietary to Google; the surrounding training framework (`big_vision`) and descendant PaliGemma / SigLIP checkpoints are publicly available.
- Split-captioning (`SplitCap`) leverages noisy alt-text cleanly by asking the decoder to continue a prefix conditioned on the image and language tag.

# Critiques / Limitations
- **Proprietary Closed Dataset:** WebLI cannot be audited or reproduced directly by outside labs.
- **Multilingual Forgetting & Low-Resource Skew:** English-only downstream fine-tuning partially erodes multilingual skill, and low-resource languages still suffer from sparse web alt-text volume.
- **Residual Dense-Scene & OCR Limits:** Struggles with exhaustive enumeration of crowded scenes (alt-text brevity) and stylized/blurry scene text; web harvesting retains demographic and geographic biases.

# Repro / Resources
- Paper: <https://arxiv.org/abs/2209.06794>
- Related Google Codebase (`big_vision`): <https://github.com/google-research/big_vision>

---

# Educational Connections

## Undergraduate-Level Concepts
- **Multimodal Alignment:** Cross-modal embedding cosine similarity used as a top-10% quality filter over billions of noisy pairs.
- **Data Hygiene:** Near-duplicate decontamination across 68 benchmarks and automated PII/SafeSearch compliance pipelines.

## Postgraduate-Level Concepts
- **Joint Vision–Language Scaling:** Balancing vision encoder capacity (4B ViT-e) with language model capacity (13B mT5) rather than starving one modality.
- **Multi-Task Seq2Seq Pretraining:** Formulating captioning, OCR, VQA, and bounding-box detection under a single generative objective.

---

# My Notes
- How this connects to my projects: Fills in the exact data story behind `SigLIP 2` in this vault (which lists `WebLI` in its dataset metadata) and shows the value of running OCR across every collected image.
- Open questions: How much of WebLI's multilingual edge comes from native multilingual alt-text vs. translated synthetic caption data (`CC3M-35L`)?
- Possible extensions: Compare WebLI (10B $\to$ 1B top-10% + OCR) against LAION-5B, MetaCLIP, and Recap-DataComp-1B in our upcoming image/video data curation blog post.
