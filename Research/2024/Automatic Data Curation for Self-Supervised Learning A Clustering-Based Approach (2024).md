---
title: "Automatic Data Curation for Self-Supervised Learning: A Clustering-Based Approach (2024)"
aliases:
  - Vo et al. SSL Data Curation
  - Hierarchical k-Means Data Curation
authors:
  - Huy V. Vo
  - Vasil Khalidov
  - Timothée Darcet
  - Théo Moutakanni
  - Nikita Smetanin
  - Marc Szafraniec
  - Hugo Touvron
  - Camille Couprie
  - Maxime Oquab
  - Armand Joulin
  - Hervé Jégou
  - Patrick Labatut
  - Piotr Bojanowski
year: 2024
venue: "TMLR (Transactions on Machine Learning Research, 2024)"
doi: "10.48550/arXiv.2405.15613"
arxiv: "https://arxiv.org/abs/2405.15613"
code: "https://github.com/facebookresearch/ssl-data-curation"
citations: 0
dataset:
  - Web Images (1.2B raw pool)
  - ImageNet-1k
  - CCNet (Text / LLM)
  - Satellite Imagery (Tree Canopy Height)
tags:
  - paper
  - deep-learning
  - computer-vision
  - self-supervised-learning
  - data-curation
  - clustering
  - long-tail-balancing
fields:
  - vision
  - nlp
  - representation-learning
  - data-centric-ai
related:
  - "[[DINOv2 Learning Robust Visual Features without Supervision (2023)|DINOv2]]"
  - "[[SemDeDup Data-Efficient Learning at Web-Scale through Semantic Deduplication (2023)|SemDeDup]]"
  - "[[Demystifying CLIP Data MetaCLIP (2024)|MetaCLIP]]"
  - "[[Beyond Neural Scaling Laws Beating Power Law Scaling via Data Pruning (2022)|Beyond Neural Scaling Laws]]"
predecessors:
  - "[[DINOv2 Learning Robust Visual Features without Supervision (2023)|DINOv2]]"
  - "[[SemDeDup Data-Efficient Learning at Web-Scale through Semantic Deduplication (2023)|SemDeDup]]"
successors: []
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
In **DINOv2**, Meta FAIR achieved state-of-the-art self-supervised visual representations by curating `LVD-142M` via nearest-neighbor retrieval against manually curated seed datasets (ImageNet-22k, ImageNet-1k, Google Landmarks). While effective, retrieval-based curation depends heavily on human-curated reference datasets and implicitly biases features toward those target domains.

**Vo et al. (TMLR 2024)** eliminate that manual retrieval dependency with a fully **automatic, clustering-based data curation algorithm** based on **hierarchical $k$-means with resampling**. By building a multi-level cluster tree bottom-up (4 levels on 1.2B web images) and sampling uniformly top-down from coarse to fine clusters, the method simultaneously enforces **scale, diversity, and concept balance** across heavy-tailed uncurated pools. On web images (DINOv2-reg ViT-g), the automatic `4r` dataset matches retrieval-curated `IN1k-ret` on ImageNet while beating it sharply on out-of-distribution, fine-grained, and instance-retrieval benchmarks (+4.2 pp ObjectNet, +5.3 pp iNat18, +3.1 pp iNat21, +13.8 pp Paris-H), and transfers seamlessly to **LLM text pretraining (CCNet)** and **satellite imagery**.

# Key Idea
> Replace seed-dataset retrieval with multi-level hierarchical $k$-means clustering plus centroid resampling — flattening heavy-tailed concept skew automatically across vision, satellite, and text pools.

# Method
- **Three Desiderata for SSL Data:** Scale, diversity, and concept balance. A controlled ImageNet imbalance study confirms how severely power-law imbalance $\alpha$ hurts SSL: Top-1 accuracy drops from **82.7%** ($\alpha = 0.0$, balanced) to **79.0%** ($\alpha = 0.5$), **74.2%** ($\alpha = 1.0$), and **57.0%** ($\alpha = 2.0$).
- **Why Flat $k$-Means Fails:** Single-level $k$-means over-allocates clusters to dense head modes of heavy-tailed web data while merging rare tail concepts into broad coarse clusters.
- **Hierarchical $k$-Means with Resampling (`4r`, Algorithm 1):**
  1. **Feature Extraction:** Embed the raw uncurated pool (e.g., ~1.2B web images) using a base self-supervised feature extractor.
  2. **Bottom-Up Clustering with Bounded Resampling ($T$ levels):** Starting from the finest level $t = 1$ up to coarsest level $T$:
     - Run $k$-means with $k_t$ centroids on the current repository.
     - From each cluster, keep a bounded subset of $r_t$ points closest to the cluster centroid, forming a balanced, deduplicated input pool for the next coarser level.
     - **Default web-image `4r` hierarchy ($T = 4$):**
       - Level 1 (finest): $\approx 24{,}799{,}866$ clusters
       - Level 2: $\approx 992{,}000$ clusters
       - Level 3: $\approx 99{,}200$ clusters
       - Level 4 (coarsest): $\approx 24{,}800$ clusters
  3. **Top-Down Uniform Hierarchical Sampling:** Sample final pretraining examples by picking uniformly at the coarsest level and recursing uniformly down child sub-clusters to leaf images — guaranteeing balanced representation across both coarse semantic groups and fine-grained tail concepts without labels or seed datasets.

# Results
- **Web Images — ViT-g (DINOv2-reg, Table 5a):**
  - `raw` (uncurated): 85.0% IN1k Val, 65.8% IN-A, 59.9% Sketch, 67.1% ObjectNet, 72.2% iNat18, 79.6% iNat21, 75.6% Paris-H.
  - `IN1k-ret` (manual seed retrieval): **86.1%** IN1k Val, 75.3% IN-A, 62.5% Sketch, 65.1% ObjectNet, 75.3% iNat18, 82.4% iNat21, 24.8% Oxford-H, 65.7% Paris-H.
  - **`4r` (automatic clustering):** 85.7% IN1k Val, **75.4%** IN-A, **64.1%** Sketch, **69.3%** ObjectNet, **80.6%** iNat18, **85.5%** iNat21, 33.2% Oxford-H, **79.5%** Paris-H.
- **Web Images — ViT-L Bootstrapping (`4r` vs. Base Extractor, Table 4):** Upgrades IN1k Val from 83.0% $\to$ **84.7%**, IN-A from 38.8% $\to$ **66.4%**, Sketch from 34.7% $\to$ **60.5%**, iNat18 from 64.1% $\to$ **75.7%**, iNat21 from 71.6% $\to$ **82.3%**, and Oxford-H from 14.9% $\to$ **32.1%**.
- **Text / LLM Pretraining (7B models, 210B tokens on CCNet, Table 6):**
  - `CCNet-1` Raw $\to$ **Curated**: ARC-C 37.6 $\to$ **40.8**, HellaSwag 51.4 $\to$ **52.7**, TriviaQA 53.1 $\to$ **54.1**, PIQA 75.3 $\to$ **76.1**.
  - `CCNet-2` Raw $\to$ **Curated**: ARC-C 35.5 $\to$ **40.1**, HellaSwag 51.9 $\to$ **53.1**, NQ 19.1 $\to$ **22.5**, TriviaQA 41.3 $\to$ **43.7**, PIQA 76.6 $\to$ **78.2**.
- **Satellite Imagery (Tree Canopy Height Prediction, Table 7):** Automatically curated satellite pretraining yields an **average +20% relative $R^2$ improvement** over raw satellite data across NEON, CA Brande, São Paulo, and Aerial NEON benchmarks.

# Why it Mattered
- Proved that **unsupervised geometric balancing in embedding space** can replace manual seed-dataset curation (like DINOv2's `LVD-142M` retrieval) while avoiding benchmark overfitting and improving fine-grained/OOD transfer.
- Demonstrated a genuinely **modality-agnostic curation primitive** — the exact same hierarchical $k$-means algorithm improves web vision, satellite remote sensing, and 7B LLM text pretraining.

# Architectural Pattern
- **Bottom-up hierarchical resampling + top-down uniform tree sampling:** Repeatedly cap cluster populations at finer granularities before clustering at coarser levels so head density cannot distort coarse semantic partitions.

# Connections
- **Contemporaries:** [[Demystifying CLIP Data MetaCLIP (2024)|MetaCLIP]] (achieves head/tail balancing via *text metadata* rather than visual clusters), [[SemDeDup Data-Efficient Learning at Web-Scale through Semantic Deduplication (2023)|SemDeDup]] (removes local semantic duplicates via flat $k$-means).
- **Influence:** Forms the blueprint for fully automated, seed-free SSL foundation model curation pipelines across vision and geospatial domains.

# Implementation Notes
- Distributed $k$-means at ~24.8M fine clusters over 1.2B embeddings requires FAISS-style GPU/distributed clustering infrastructure; official code is open-sourced at `facebookresearch/ssl-data-curation`.
- Because resampling retains points closest to centroids at intermediate levels, it implicitly acts as both a **semantic deduplicator** and a **heavy-tail balancer**.

# Critiques / Limitations
- **No Explicit Per-Sample Quality Modeling:** Optimizes scale, diversity, and balance, but does not directly filter out blurred, corrupted, or low-intrinsic-quality samples.
- **Residual Bootstrap Dependency in Vision:** On web images, the initial base embedding extractor was still pre-trained via SSL on ImageNet-1k (a manually curated dataset); truly zero-manual bootstrapping from raw pixels remains future work.
- **Safety & Privacy Filtering Still External:** Automated clustering does not remove NSFW content, PII, or faces, requiring upstream safety filters (NSFW screening, face blurring).

# Repro / Resources
- Paper: <https://arxiv.org/abs/2405.15613>
- Official Code: <https://github.com/facebookresearch/ssl-data-curation>
- Domains Evaluated: Web images (1.2B), CCNet text (7B LLMs), Satellite imagery

---

# Educational Connections

## Undergraduate-Level Concepts
- **Unsupervised Learning:** $k$-means clustering, Voronoi partitions, cosine/Euclidean distances in high-dimensional feature spaces.
- **Probability & Statistics:** Power-law / Zipfian class imbalance ($\alpha$ exponent) and hierarchical stratified sampling.

## Postgraduate-Level Concepts
- **Self-Supervised Representation Learning:** Why concept balance and diversity in pretraining pools govern downstream linear-probe, OOD, and retrieval quality.
- **Scalable Approximate Nearest Neighbors & Clustering:** Multi-level hierarchical quantization to avoid mode collapse on billion-scale embedding spaces.

---

# My Notes
- How this connects to my projects: Directly connects to `DINOv2` in this vault and gives the cleanest geometric explanation of *how* to turn a messy billion-image web crawl into a balanced SSL dataset without labels.
- Open questions: How does hierarchical $k$-means resampling interact with explicit per-sample quality/aesthetic filters or synthetic recaptioning?
- Possible extensions: Visualize flat $k$-means vs. hierarchical $k$-means with resampling on a skewed 2D Gaussian mixture in our upcoming data-curation blog post!
