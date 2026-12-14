---
title: "LAION-5B: An Open Large-Scale Dataset for Training Next Generation Image-Text Models (2022)"
aliases:
  - LAION-5B
  - Large-Scale Open Image-Text Dataset
authors:
  - Christoph Schuhmann
  - Richard Vencu
  - Romain Beaumont
  - Robert Kaczmarczyk
  - Clayton Mullis
  - Aarush Katta
  - The LAION team
year: 2022
venue: "NeurIPS (Outstanding Paper Award)"
doi: "10.48550/arXiv.2210.08402"
arxiv: "https://arxiv.org/abs/2210.08402"
code: "https://laion.ai/projects/laion-5b/"
citations: 1000+
dataset:
  - LAION-5B (5.85B image–text pairs)
  - Subsets: LAION-400M, LAION-2B
tags:
  - dataset
  - multimodal
  - vision-language
  - large-scale
  - foundation-models
fields:
  - vision
  - language
  - multimodal
  - datasets
related:
  - "[[CLIP Learning Transferable Visual Models From Natural Language Supervision (2021)|CLIP]]"
  - "[[DataComp In Search of the Next Generation of Multimodal Datasets (2023)|DataComp]]"
  - "[[SemDeDup Data-Efficient Learning at Web-Scale through Semantic Deduplication (2023)|SemDeDup]]"
  - "[[Demystifying CLIP Data MetaCLIP (2024)|MetaCLIP]]"
  - "[[Data Filtering Networks DFN (2024)|DFN]]"
predecessors:
  - "[[Conceptual Captions (2018)]]"
  - "[[YFCC100M (2016)]]"
successors:
  - "[[DataComp In Search of the Next Generation of Multimodal Datasets (2023)|DataComp]]"
  - "[[Data Filtering Networks DFN (2024)|DFN]]"
  - "[[Demystifying CLIP Data MetaCLIP (2024)|MetaCLIP]]"
impact: ⭐⭐⭐⭐⭐
status: "read"

---

# Summary
**LAION-5B** is a **massive open-source dataset** of **5.85 billion image–text pairs**, scraped from the web and filtered using CLIP similarity. It became the **largest publicly available multimodal dataset**, enabling training of next-generation image–text foundation models and democratizing research previously limited to private datasets.

# Key Idea
> Scale up **open multimodal datasets** to billions of pairs using **web scraping + CLIP-based filtering**, making it possible for the broader community to train and replicate large-scale vision–language models.

# Method
- **Data collection (Common Crawl WAT parsing):** Parses HTML `<img>` tags and paired `alt`-text from Common Crawl WAT files (~50B+ raw candidate URLs), discarding malformed URLs, tiny images, extreme aspect ratios, and empty captions, then downloading images at scale with `img2dataset`.
- **Language partitioning:** Routes surviving pairs into three splits — **LAION-2B-en** (2.32B English pairs), **LAION-2B-multi** (2.26B pairs across 100+ other languages), and **LAION-1B-nolang** (1.27B pairs where language cannot be confidently detected, such as product codes or proper names).
- **CLIP cosine-similarity filtering:** Computes image–text cosine similarity using pre-trained OpenAI CLIP **ViT-B/32** (for English) and multilingual **mCLIP** (for non-English), discarding pairs below **$0.28$** (English) or **$0.26$** (multilingual).
- **Deduplication & metadata tagging:** Deduplicates exact URL+text pairs and ships auxiliary classifiers/metadata tags — including **aesthetic quality predictors** (powering LAION-Aesthetics subsets used to fine-tune Stable Diffusion), **watermark probability detectors**, and **NSFW safety classifiers** — while releasing URL/caption Parquet indices rather than raw image bytes.
- **Scaling & open subsets:** 5.85B total pairs, with curated subsets (LAION-400M, LAION-2B, LAION-Aesthetics) plus k-NN search indices (`clip-retrieval`) freely available for research.

# Results
- Provided the **training corpus for Stable Diffusion** and many other models.  
- Enabled widespread reproduction of CLIP-like and DALL·E-like models.  
- Set a benchmark for multimodal dataset scale and openness.  

# Why it Mattered
- Broke the monopoly of private multimodal datasets (e.g., used by OpenAI, Google).  
- Democratized large-scale vision–language research.  
- Accelerated development of open-source generative AI (Stable Diffusion).  

# Architectural Pattern
- Dataset construction pipeline: scrape → filter with CLIP → release subsets.  
- Infrastructure for distributed dataset curation.  

# Connections
- Predecessor to **DataComp (2023)**, which benchmarked dataset quality vs scale.  
- Used by **Stable Diffusion, OpenCLIP**, and many public image–text models.  
- Related to earlier datasets like **Conceptual Captions, YFCC100M**.  

# Implementation Notes
- Requires large-scale compute/storage to process full dataset.  
- Subsets allow smaller-scale training experiments.  
- Dataset hosted on open platforms (LAION, HuggingFace).  

# Critiques / Limitations
- Contains noisy, biased, and potentially harmful content (web-scraped).  
- Ethical/legal concerns regarding copyright and sensitive content.  
- Filtering via CLIP may bias dataset toward CLIP’s representations.  

---

# Educational Connections

## Undergraduate-Level Concepts
- What is a **dataset** in ML and why scale matters.  
- Basics of **image–text pairs** and how they train multimodal models.  
- Why open datasets democratize AI research.  
- Examples of applications: CLIP, Stable Diffusion.  

## Postgraduate-Level Concepts
- CLIP-based filtering as weak supervision.  
- Trade-offs: **scale vs quality** in dataset design.  
- Dataset bias propagation into downstream models.  
- Implications for **AI ethics, copyright, and responsible dataset curation**.  

---

# My Notes
- LAION-5B was the **data engine** behind open-source generative AI.  
- Hugely impactful in shifting balance from private labs → open research.  
- Open question: How to move beyond “scrape + filter” toward **curated, diverse, and safe large-scale datasets**?  
- Possible extension: Use **active data curation** + synthetic augmentation for higher-quality multimodal datasets.  

---
