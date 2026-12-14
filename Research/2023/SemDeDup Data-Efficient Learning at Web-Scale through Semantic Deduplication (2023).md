---
title: "SemDeDup: Data-Efficient Learning at Web-Scale through Semantic Deduplication (2023)"
aliases:
  - SemDeDup
  - Semantic Deduplication
authors:
  - Amro Abbas
  - Kushal Tirumala
  - Dániel Simig
  - Surya Ganguli
  - Ari S. Morcos
year: 2023
venue: "ICLR 2023 Workshops (MRL Spotlight / ME-FoMo)"
doi: "10.48550/arXiv.2303.09540"
arxiv: "https://arxiv.org/abs/2303.09540"
code: "https://github.com/facebookresearch/SemDeDup"
citations: 0
dataset:
  - LAION-440M
  - LAION-233M
  - C4
tags:
  - paper
  - deep-learning
  - data-curation
  - deduplication
  - multimodal
  - llm
  - data-efficiency
fields:
  - vision
  - nlp
  - multimodal-learning
  - data-centric-ai
related:
  - "[[Deduplicating Training Data Makes Language Models Better (2022)|Lee et al. Deduplication]]"
  - "[[Beyond Neural Scaling Laws Beating Power Law Scaling via Data Pruning (2022)|Beyond Neural Scaling Laws]]"
  - "[[Automatic Data Curation for Self-Supervised Learning A Clustering-Based Approach (2024)|Vo et al. SSL Data Curation]]"
  - "[[LAION-5B An Open Large-Scale Dataset for Training Next Generation Image-Text Models (2022)|LAION-5B]]"
predecessors:
  - "[[Deduplicating Training Data Makes Language Models Better (2022)|Lee et al. Deduplication]]"
  - "[[Beyond Neural Scaling Laws Beating Power Law Scaling via Data Pruning (2022)|Beyond Neural Scaling Laws]]"
successors:
  - "[[Automatic Data Curation for Self-Supervised Learning A Clustering-Based Approach (2024)|Vo et al. SSL Data Curation]]"
impact: ⭐⭐⭐⭐☆
status: "to-read"
---

# Summary
Classical deduplication catches exact byte matches or lexical $n$-gram near-duplicates, yet web-scale datasets remain packed with **semantic duplicates** — images with slightly different crops/lighting or web pages paraphrasing the exact same content. **SemDeDup** uses embeddings from a pre-trained foundation model (CLIP for images, OPT-125M for text) combined with **$k$-means partitioning** to make web-scale semantic deduplication computationally cheap ($<1\%$ of training GPU-hours).

Auditing **LAION-440M**, the authors find that **30%** of the dataset has a semantic duplicate even at a tiny cosine distance $\epsilon = 0.00095$, and **50%** has a semantic duplicate at $\epsilon = 0.03$. Removing **37–50%** of LAION-440M with SemDeDup preserves or slightly improves OpenCLIP ViT-B/16 zero-shot accuracy across 24 tasks while cutting training time by up to **2×** — and even on the already-deduplicated **C4** text corpus, SemDeDup prunes up to **20%** of documents for ~10–15% compute savings.

# Key Idea
> Partition foundation-model embeddings via $k$-means and prune intra-cluster pairs closer than cosine distance $\epsilon$ — cutting web-scale multimodal datasets in half with zero accuracy loss for $<1\%$ compute overhead.

# Method
1. **Embedding Extraction:** Compute unit-normalized embeddings $e_i$ for every example $x_i$ using a pre-trained model (CLIP for LAION image-text pairs; OPT-125M for C4 text documents).
2. **Spherical $k$-Means Partitioning:** Cluster embeddings into $k$ clusters ($k = 50{,}000$ on LAION-440M; $k = 11{,}000$ on C4). This collapses intractable global $O(N^2)$ pairwise comparisons into $k$ tiny intra-cluster comparisons of cost $O((N/k)^2)$ each.
3. **Intra-Cluster Semantic Thresholding:** Within each cluster $C_m$, compute the pairwise cosine similarity matrix $S_{ij} = e_i^\top e_j$. Flag $(i, j)$ as semantic duplicates whenever:

$$
\cos(e_i, e_j) > 1 - \epsilon
\qquad\Longleftrightarrow\qquad
1 - e_i^\top e_j < \epsilon,
$$

   where $\epsilon$ sets the pruning aggressiveness.
4. **Representative Selection:** From each duplicate group, retain one survivor (default: the point **closest to the cluster centroid**). Ablations comparing closest-to-centroid, farthest-from-centroid, and random survivor selection show downstream performance is largely **insensitive** to which duplicate survives — removing the redundancy itself drives the gain.

# Results
- **Semantic Redundancy in LAION-440M:** **30%** duplicate rate at $\epsilon = 0.00095$; **50%** duplicate rate at $\epsilon = 0.03$.
- **OpenCLIP ViT-B/16 on LAION-440M:**
  - *100% Baseline:* **68.79%** ImageNet ZS, **53.25%** 24-task avg (1.0× speed).
  - **SemDeDup (37% pruned, 63% kept):** **68.92%** ImageNet ZS (+0.13 pp), **53.79%** 24-task avg (+0.54 pp), ~1.59× speedup.
  - **SemDeDup (50% pruned, 50% kept):** **68.35%** ImageNet ZS ($-$0.44 pp), **53.42%** 24-task avg (+0.17 pp), **2.0× speedup** (halves training time) plus improved OOD generalization.
- **OpenCLIP on LAION-233M:** Retaining 55% (128M images) via SemDeDup hits **63.61%** ImageNet ZS vs. **61.30%** for 55% random pruning (100% baseline: 64.62%).
- **Text Modeling on C4 (OPT-125M embeddings, $k = 11{,}000$):** Prunes up to **20%** of C4 while maintaining baseline perplexity (~10–15% compute savings), outperforming random pruning and prior lexical dedup.
- **Overhead:** Running SemDeDup on LAION-440M consumes **$<1\%$ of total training GPU-hours** (~0.009 to 0.29 of one training epoch).

# Why it Mattered
- Bridged the gap between **lexical deduplication** (Lee et al., MinHash/suffix arrays) and **geometric data pruning** (Sorscher et al.), showing that web crawls contain massive redundancy invisible to string or pixel hashing.
- Made embedding-space deduplication practical at half-billion-example scale via the simple **$k$-means divide-and-conquer** trick.

# Architectural Pattern
- **Cluster-then-Deduplicate:** `Embed with foundation model -> k-means into k buckets -> compute exact pairwise cosine matrix inside each bucket -> drop pairs with d_cos < epsilon`.

# Connections
- **Contemporaries:** [[DataComp In Search of the Next Generation of Multimodal Datasets (2023)|DataComp]], [[Demystifying CLIP Data MetaCLIP (2024)|MetaCLIP]].
- **Influence:** Extended by Meta/Stanford's **D4** (`arXiv:2308.12284`, combining SemDeDup with prototype pruning for LLMs) and informed semantic clustering pipelines like [[Automatic Data Curation for Self-Supervised Learning A Clustering-Based Approach (2024)|Vo et al. (2024)]].

# Implementation Notes
- Dividing into $k = 50{,}000$ clusters keeps average cluster size around ~8,800 on LAION-440M, so each intra-cluster matrix multiply $E_m E_m^\top$ fits cleanly on a single GPU in seconds.
- Exact boundary pairs split across adjacent Voronoi cells are missed by intra-cluster thresholding, but this has negligible impact at web scale.

# Critiques / Limitations
- **Embedding Model Dependence:** Semantic similarity is only as good as the upstream encoder (CLIP / OPT-125M) and inherits its invariances and blind spots (e.g., collapsing fine-grained visual distinctions or OCR differences).
- **Aggressive $\epsilon$ Risk:** Pushing $\epsilon$ too high merges genuinely distinct rare concepts and harms fine-grained tail accuracy.
- **Smaller Gains on Pre-Cleaned Text:** Because C4 already applied heuristic and lexical deduplication, SemDeDup's relative compute savings on C4 (~10–15%) are much smaller than on raw multimodal LAION (~50%).

# Repro / Resources
- Paper: <https://arxiv.org/abs/2303.09540>
- OpenReview: <https://openreview.net/forum?id=4vlGm9gv6c>
- Official Code: <https://github.com/facebookresearch/SemDeDup>

---

# Educational Connections

## Undergraduate-Level Concepts
- **Linear Algebra:** Unit-normalized vector spaces, Gram matrices $S = E E^\top$, and cosine distance $1 - e_i^\top e_j$.
- **Algorithms & Complexity:** Reducing $O(N^2)$ all-pairs similarity search to $O(N^2 / k)$ via $k$-means spatial partitioning.

## Postgraduate-Level Concepts
- **Semantic vs. Lexical Redundancy:** Why representation-space geometry catches paraphrasing, re-cropping, and compression duplicates invisible to MinHash or perceptual hashing.
- **Data-Efficient Pretraining:** Compute-optimal trade-offs between upfront embedding/clustering overhead ($<1\%$) and training-step reductions ($1.6\times\text{–}2.0\times$).

---

# My Notes
- How this connects to my projects: Cleanly slots between lexical dedup (Lee et al.) and hierarchical balancing (Vo et al.) in a unified deep-learning data processing taxonomy.
- Open questions: How does SemDeDup behave when applied to **caption embeddings vs. image embeddings vs. concatenated multimodal embeddings**?
- Possible extensions: Include the $O(N^2) \to O(N^2/k)$ clustering speedup and the LAION-440M redundancy curve in our upcoming data-curation blog post.
