---
title: "DataComp: In Search of the Next Generation of Multimodal Datasets (2023)"
aliases:
  - DataComp
  - DataComp-1B
  - CommonPool
authors:
  - Samir Yitzhak Gadre
  - Gabriel Ilharco
  - Alex Fang
  - Jonathan Hayase
  - Georgios Smyrnis
  - Thao Nguyen
  - Vaishaal Shankar
  - Ludwig Schmidt
  - et al.
year: 2023
venue: "NeurIPS 2023 (Datasets and Benchmarks Track)"
doi: "10.48550/arXiv.2304.14108"
arxiv: "https://arxiv.org/abs/2304.14108"
code: "https://github.com/mlfoundations/datacomp"
citations: 0
dataset:
  - CommonPool (12.8B image-text pairs)
  - DataComp-1B (1.4B curated pairs)
  - 38-task zero-shot evaluation suite
tags:
  - paper
  - deep-learning
  - multimodal
  - vision-language
  - data-curation
  - benchmark
  - clip
fields:
  - vision
  - multimodal-learning
  - data-centric-ai
related:
  - "[[CLIP Learning Transferable Visual Models From Natural Language Supervision (2021)|CLIP]]"
  - "[[LAION-5B An Open Large-Scale Dataset for Training Next Generation Image-Text Models (2022)|LAION-5B]]"
  - "[[Data Filtering Networks DFN (2024)|DFN]]"
  - "[[Demystifying CLIP Data MetaCLIP (2024)|MetaCLIP]]"
  - "[[DataComp-LM DCLM In Search of the Next Generation of Training Sets for Language Models (2024)|DCLM]]"
predecessors:
  - "[[CLIP Learning Transferable Visual Models From Natural Language Supervision (2021)|CLIP]]"
  - "[[LAION-5B An Open Large-Scale Dataset for Training Next Generation Image-Text Models (2022)|LAION-5B]]"
successors:
  - "[[Data Filtering Networks DFN (2024)|DFN]]"
  - "[[DataComp-LM DCLM In Search of the Next Generation of Training Sets for Language Models (2024)|DCLM]]"
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
While dataset composition drives the capabilities of multimodal foundation models like CLIP and Stable Diffusion, dataset design historically received far less controlled scientific evaluation than model architectures. **DataComp** flips standard ML benchmarking on its head: it holds **model architecture, training code (OpenCLIP), hyperparameters, and compute budget completely fixed**, and lets researchers compete solely on **dataset curation** over a standardized 12.8B-pair Common Crawl candidate pool (**CommonPool**).

Across four compute scales spanning four orders of magnitude and a **38-task zero-shot evaluation suite**, DataComp demonstrates that principled curation dramatically beats raw scale. Its flagship baseline (**DataComp-1B**, 1.4B pairs selected via image-based clustering intersected with CLIP-score filtering) trains a ViT-L/14 model to **79.2% ImageNet zero-shot accuracy** — beating compute-matched OpenAI CLIP ViT-L/14 (75.5%) by +3.7 percentage points and outperforming LAION-2B models with less compute.

# Key Idea
> Freeze the model, training code, and compute budget so dataset curation becomes a controlled, reproducible scientific benchmark — proving that curated subsets (DataComp-1B) vastly outperform raw web scale.

# Method
- **CommonPool (12.8B Candidate Pairs):** Collected from Common Crawl with standardized safety and hygiene preprocessing:
  - CLIP-based NSFW image filtering (trained on LAION-5B NSFW labels),
  - XLM-RoBERTa text toxicity screening,
  - SCRFD face detection and automated face blurring for privacy,
  - Deduplication against evaluation benchmarks and redundant pairs.
- **Four Standardized Compute Scales** (pool size equals fixed number of samples seen during training):
  - **Small:** 12.8M pool / 12.8M seen (ViT-B/32)
  - **Medium:** 128M pool / 128M seen (ViT-B/32)
  - **Large:** 1.28B pool / 1.28B seen (ViT-B/16)
  - **XLarge:** 12.8B pool / 12.8B seen (ViT-L/14)
- **Two Competition Tracks:**
  1. **Filtering Track:** Curate a subset strictly from CommonPool at the chosen scale.
  2. **Bring Your Own Data (BYOD) Track:** Incorporate external/synthetic data subject to evaluation decontamination rules.
- **Key Baseline Filtering Strategies:**
  - *No filtering:* train on the full raw pool.
  - *LAION-2B filtering:* English filter + CLIP ViT-B/32 similarity threshold.
  - *CLIP score filtering:* retain top 30% pairs ranked by OpenAI CLIP ViT-L/14 cosine similarity.
  - *Image-based filtering (clustering):* cluster CLIP ViT-L/14 image embeddings and keep clusters whose centroids are nearest neighbors to ImageNet-1K training images.
  - *Image-based $\cap$ CLIP score (L/14 30%):* intersection of visual clustering and top-30% CLIP alignment, yielding **DataComp-1B** (1.4B pairs out of 12.8B at XLarge).
- **38-Task Evaluation Suite:** Zero-shot classification and retrieval spanning ImageNet-1K, ImageNet distribution shifts (V2, R, A, Sketch, ObjectNet), VTAB, SUN397, and MSCOCO/Flickr30k retrieval.

# Results
- **XLarge Filtering Track (ViT-L/14, 12.8B samples seen):**
  - *No filtering (12.8B):* 72.3% ImageNet ZS, 62.1% 38-task avg.
  - *LAION-2B filtering (1.3B):* 75.5% ImageNet ZS, 63.6% 38-task avg.
  - *CLIP score L/14 30% (3.8B):* 76.4% ImageNet ZS, 65.0% 38-task avg.
  - **Image-based $\cap$ CLIP (`DataComp-1B`, 1.4B):** **79.2%** ImageNet ZS (**66.3%** 38-task avg., 67.9% dist. shifts, 65.2% VTAB, 60.8% retrieval).
- **Comparisons vs. OpenAI CLIP (WIT-400M):**
  - **ViT-B/32:** DataComp-1B **69.2%** vs. OpenAI CLIP 63.3%.
  - **ViT-B/16:** DataComp-1B **73.5%** vs. OpenAI CLIP 68.3%.
  - **ViT-L/14:** DataComp-1B **79.2%** vs. OpenAI CLIP 75.5% (+3.7 pp).
- **Cross-Scale Predictive Power:** Filtering-method rankings exhibit strong rank correlation ($0.71\text{–}0.90$) across Small, Medium, Large, and XLarge, enabling cheap small-scale data iteration.

# Why it Mattered
- Catalyzed **data-centric benchmarking** as a first-class scientific discipline in multimodal ML, directly inspiring **DataComp-LM (DCLM)** for language models and **Data Filtering Networks (DFN)**.
- Demonstrated that throwing away ~89% of a 12.8B raw web crawl (12.8B $\to$ 1.4B) yields a +6.9 pp jump on ImageNet zero-shot at identical training compute.

# Architectural Pattern
- **Fixed-training-recipe data testbed:** Hold architecture, optimizer, and sample budget constant so every delta in benchmark accuracy is causally attributable to data curation.
- **Two-signal multimodal filtering:** Combine cross-modal alignment (`CLIP score`) with visual distribution matching (`embedding clustering`) to prune both mismatched captions and visually low-value web junk.

# Connections
- **Contemporaries:** [[Demystifying CLIP Data MetaCLIP (2024)|MetaCLIP]], [[Data Filtering Networks DFN (2024)|DFN]], [[SemDeDup Data-Efficient Learning at Web-Scale through Semantic Deduplication (2023)|SemDeDup]].
- **Influence:** `DataComp-1B` became a standard open CLIP training dataset, and its 38-task evaluation suite became the default benchmark for evaluating multimodal curation algorithms.

# Implementation Notes
- All training uses standardized **OpenCLIP** scripts; because `samples seen` equals pool size at each scale, aggressive filtering implies training for multiple epochs over the cleaner subset (e.g., ~9 epochs over 1.4B pairs at XLarge).
- Face blurring and NSFW/toxicity filtering run upfront on CommonPool so downstream researchers can focus on quality and diversity filtering.

# Critiques / Limitations
- **ImageNet-Anchored Bias:** Image-based clustering anchored to ImageNet-1K centroids boosts ImageNet and correlated tasks ($r = 0.99$) but can under-sample non-ImageNet concepts (OCR, fine-grained text, compositional scenes).
- **Imperfect Safety & Deduplication:** Automated NSFW/toxicity classifiers and approximate embedding deduplication have both false positives (pruning benign diversity) and false negatives.
- **English/Western Skew:** CommonPool inherits Common Crawl's heavy English and Western web skew.
- **Compute Cost at XLarge:** While Small/Medium prototyping is accessible, full XLarge (12.8B samples seen on ViT-L/14) remains expensive for academic labs.

# Repro / Resources
- Paper: <https://arxiv.org/abs/2304.14108>
- Official Repo: <https://github.com/mlfoundations/datacomp>
- Project & Leaderboard: <https://www.datacomp.ai>

---

# Educational Connections

## Undergraduate-Level Concepts
- **Linear Algebra:** Cosine similarity between normalized image and text embeddings, $k$-means clustering in embedding space.
- **Probability & Statistics:** Rank correlation (Spearman/Kendall) across compute scales, precision/recall tradeoffs in automated filtering.

## Postgraduate-Level Concepts
- **Data-Centric Experimental Design:** Controlled ablation methodology isolating data curation from model/optimizer confounds.
- **Multimodal Representation Learning:** Contrastive alignment quality vs. epoch repetition under fixed compute budgets.

---

# My Notes
- How this connects to my projects: Directly complements `CLIP`, `LAION-5B`, and `SigLIP 2` in this vault by showing the systematic engineering behind turning raw Common Crawl scrapes into high-performing multimodal datasets.
- Open questions: How well do DataComp-1B filtering heuristics transfer to dense-prediction or generative diffusion objectives (not just global zero-shot CLIP classification)?
- Possible extensions: Contrast DataComp's teacher-dependent filtering (`CLIP score` + clustering) directly with MetaCLIP's teacher-free metadata balancing.
