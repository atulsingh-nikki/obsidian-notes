---
title: "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning (2025)"
aliases:
  - V-JEPA 2
  - V-JEPA 2-AC
  - VideoMix22M
authors:
  - Mahmoud Assran
  - Adrien Bardes
  - David Fan
  - Quentin Garrido
  - Russell Howes
  - Mojtaba Komeili
  - Matthew Muckley
  - Piotr Bojanowski
  - Vasil Khalidov
  - Yann LeCun
  - Michael Rabbat
  - Nicolas Ballas
  - et al.
year: 2025
venue: "arXiv (Meta FAIR Technical Report, 2025)"
doi: "10.48550/arXiv.2506.09985"
arxiv: "https://arxiv.org/abs/2506.09985"
code: "https://github.com/facebookresearch/vjepa2"
citations: 0
dataset:
  - VideoMix22M (22M samples, >1M hours of video + ImageNet)
  - Curated YT-Temporal-1B (316M scenes -> 115M curated scenes)
  - DROID (<62 hours robot interaction video for V-JEPA 2-AC)
tags:
  - paper
  - deep-learning
  - video-understanding
  - self-supervised-learning
  - video-data-curation
  - world-models
  - robotics
fields:
  - vision
  - video-understanding
  - representation-learning
  - robotics
  - data-centric-ai
related:
  - "[[DINOv2 Learning Robust Visual Features without Supervision (2023)|DINOv2]]"
  - "[[Automatic Data Curation for Self-Supervised Learning A Clustering-Based Approach (2024)|Vo et al. SSL Data Curation]]"
  - "[[InternVid A Large-Scale Video-Text Dataset for Multimodal Understanding and Generation (2024)|InternVid]]"
  - "[[Movie Gen A Cast of Media Foundation Models (2024)|Movie Gen]]"
predecessors:
  - "[[DINOv2 Learning Robust Visual Features without Supervision (2023)|DINOv2]]"
  - "[[Automatic Data Curation for Self-Supervised Learning A Clustering-Based Approach (2024)|Vo et al. SSL Data Curation]]"
successors: []
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
**V-JEPA 2** scales **self-supervised Joint-Embedding Predictive Architecture (JEPA)** video pretraining to **1B parameters (ViT-g)** and **>1 million hours** of internet video + images (**VideoMix22M**, 22M samples) — learning physical world representations strictly by predicting masked video regions in latent space without text captions or pixel reconstruction.

A major methodological highlight is how Meta adapts **DINOv2-style retrieval & cluster curation to billion-scene raw internet video (`YT-Temporal-1B`)**: splitting videos via PySceneDetect into **316M scenes** ($\ge 4\text{s}$), clustering DINOv2 middle-frame embeddings into **1.5M clusters**, keeping only the **~210K clusters (115M scenes)** matched to 4 high-motion action target datasets (K710, SSv2, COIN, Epic-Kitchens-100), and rebalancing clusters with explicit dataset weights (+1.4 pt average downstream boost over raw YT1B). Combined with a **progressive 16-frame/256px $\to$ 64-frame/384px cooldown** (an **$8\times$ compute speedup**), V-JEPA 2 sets SOTA on motion-heavy video understanding (**77.3% SSv2**, **90.2% Diving48**, **39.7 Epic-Kitchens-100 recall@5**), aligns cleanly with 8B LLMs for Video QA (**84.0 PerceptionTest**), and post-trains with **<62 hours of unlabeled DROID robot video** into **V-JEPA 2-AC** for zero-shot real-world robotic manipulation.

# Key Idea
> Scale label-free, caption-free video SSL past 1M+ hours (`VideoMix22M`) by curating 316M raw YouTube scenes down to 115M action-balanced scenes via DINOv2 clustering + target-anchored rebalancing and using a progressive resolution/length cooldown ($8\times$ cheaper).

# Method
### VideoMix22M Composition (22M Samples, >1M Hours)
- **YT-Temporal-1B (Curated):** 19M videos (~1.6M hours), sampling weight **0.188**.
- **HowTo100M:** 1.1M videos (~134K hours), sampling weight **0.318**.
- **Kinetics (K400/600/700):** 733K videos (614 hours), sampling weight **0.188**.
- **Something-Something v2 (SSv2):** 168K egocentric videos (168 hours), sampling weight **0.056**.
- **ImageNet:** 1M images (temporally duplicated to 16 identical frames for unified 3D batching), sampling weight **0.250**.

### Cluster-Based Retrieval Curation for Raw Web Video (`YT1B`)
1. **Shot Splitting & Duration Floor:** `PySceneDetect` slices raw YT1B videos at scene cuts and removes clips $< 4\text{s}$, yielding **316M candidate scenes**.
2. **Middle-Frame Embedding:** Encodes each scene's middle frame using a frozen **DINOv2 ViT-L**.
3. **Billion-Scale $k$-Means Clustering:** Partitions all 316M embeddings into **1.5 million clusters**.
4. **Target-Anchored Denoising (86% Pruned):** Assigns middle-frame embeddings from 4 action/interaction seed datasets (**Kinetics-710, SSv2, COIN, Epic-Kitchens-100**) to their nearest YT1B clusters; drops every cluster receiving zero target matches, keeping **~210,000 clusters** (**115M scenes**).
5. **Weighted Cluster Rebalancing:** Samples surviving clusters according to target dataset weights $w_d$:

$$
w_c = \sum_{d=1}^{D} w_d \cdot \frac{N_{d,c}}{N_d},
$$

where $N_{d,c}$ is the count of target dataset $d$ in cluster $c$ and $N_d$ is dataset $d$'s total size.

### Progressive Pretraining & Action-Conditioned Post-Training
- **Progressive Schedule ($8\times$ Compute Speedup):** Warmup (~12K iters) + main constant-LR phase (~228K iters) on **16 frames @ $256 \times 256$**, followed by a short ~12K-iter linear-decay cooldown jumping to **64 frames @ $384 \times 384$**.
- **V-JEPA 2-AC (Robotics World Model):** Freezes the 1B V-JEPA 2 encoder and trains a ~300M action-conditioned predictor on **<62 hours of unlabeled DROID robot video** (no rewards or task labels), enabling Model Predictive Control (CEM) directly in latent space.

# Results
- **Curation Impact:** Cluster-curated YT1B improves average downstream visual understanding by **+1.4 points** over raw uncurated YT1B.
- **Frozen-Backbone Video & Image Understanding (Attentive Probe, ViT-g384):**
  - **Something-Something v2:** **77.3%** Top-1 (ViT-L 73.7%, ViT-g256 75.3%).
  - **Diving48:** **90.2%** Top-1 (ViT-L 89.0%).
  - **Kinetics-400:** **86.6%** Top-1 (ViT-g256).
  - **ImageNet-1K:** **85.1%** Top-1.
  - **Epic-Kitchens-100 Action Anticipation (Mean-Class Recall@5):** **39.7** (SOTA; ViT-L 32.7, ViT-g256 38.0).
- **Video QA (Aligned with 8B LLM):** **PerceptionTest 84.0**, **TempCompass 76.9**, **MVP 44.5**.
- **Zero-Shot Robotics Planning (`V-JEPA 2-AC`, real Franka arms across 2 unseen labs):** Reach **100%**, Grasp Cup **65%** (vs. Octo 15%), Pick-and-Place Cup **80%** (vs. Octo 15%), Pick-and-Place Box **65%** (vs. Octo 10%) — planning in **16 sec/action** on a single RTX 4090 vs. **4 min/action** for latent diffusion world model **Cosmos**.

# Why it Mattered
- Proved that **label-free, caption-free video SSL** scales cleanly to **1M+ hours** and **1B parameters** when paired with DINOv2-anchored cluster curation and progressive resolution/length training — unlocking both SOTA video understanding and real-world zero-shot robotic planning.
- Showed that **middle-frame DINOv2 embeddings + $k$-means** provide an astonishingly cheap, effective curation engine over 316M video scenes without running expensive video captioners.

# Architectural Pattern
- **Image-Encoder-Curated Video SSL:** Use a fast frozen image SSL encoder (DINOv2 on middle frames) to cluster and denoise hundreds of millions of raw video clips (`316M -> 115M`), mix temporally duplicated images (`25%` ImageNet) for spatial sharpness, and defer high-res/long-clip compute (`64f @ 384px`) to the final 5% cooldown phase.

# Connections
- **Contemporaries:** [[Wan Open and Advanced Large-Scale Video Generative Models (2025)|Wan]], [[Koala-36M A Large-Scale Video Dataset Improving Consistency between Fine-Grained Conditions and Video Content (2025)|Koala-36M]], [[Movie Gen A Cast of Media Foundation Models (2024)|Movie Gen]].
- **Influence:** Directly extends Meta FAIR's vision curation lineage (`DINOv2 LVD-142M -> Vo et al. 4r -> V-JEPA 2 VideoMix22M`) from static images into physical video world models.

# Implementation Notes
- All ViT-L/H/g pretrained checkpoints and code are open-sourced at `facebookresearch/vjepa2` and Hugging Face `facebook/vjepa2-*`.
- Treating static ImageNet images as 16-frame static clips lets a single 3D patch-embedding ViT absorb both spatial image diversity and temporal video dynamics in every batch.

# Critiques / Limitations
- **Camera Viewpoint Sensitivity:** Operating on uncalibrated monocular RGB forces V-JEPA 2-AC to infer action frames from camera geometry; novel camera angles outside DROID degrade planning.
- **Short Prediction Horizon (~16s):** Multi-stage manipulation requires human-supplied intermediate visual sub-goals due to autoregressive drift and exponential CEM search growth; authors point to hierarchical world models.
- **Visual-Only Goal Specification:** Planning requires target goal images rather than natural-language instructions, and fine-grained box grasping (25% avg) shows room for denser spatial precision.

# Repro / Resources
- Paper: <https://arxiv.org/abs/2506.09985>
- Official Code: <https://github.com/facebookresearch/vjepa2>
- Checkpoints (Hugging Face): `facebook/vjepa2-vitg-fpc64-384`

---

# Educational Connections

## Undergraduate-Level Concepts
- **Unsupervised Clustering & Importance Weights:** $k$-means over 316M feature vectors and weighted cluster resampling $w_c = \sum_d w_d N_{d,c}/N_d$.
- **Compute-Optimal Curricula:** Training 95% of steps at low resolution/short clips ($16\text{f} \times 256^2$) and 5% cooldown at high resolution ($64\text{f} \times 384^2$) for an $8\times$ FLOP reduction.

## Postgraduate-Level Concepts
- **Joint-Embedding Predictive Architectures (JEPA):** Predicting masked spatiotemporal representations in abstract latent space rather than reconstructing stochastic pixels.
- **Model Predictive Control (CEM) in Latent Space:** Zero-shot robotic action planning by rolling out learned world-model latent transitions.

---

# My Notes
- How this connects to my projects: Directly answers the open question from my earlier `DINOv2` note ("Can DINOv2-style SSL extend to long-form video?") — AND shows a completely different video curation paradigm (action-anchored latent clustering with **zero text captions**) compared to T2V datasets like Panda-70M, Koala-36M, and Movie Gen!
- Open questions: Could combining middle-frame DINOv2 clustering with a lightweight motion-flow score (like RAFT) improve YT1B curation even further by pruning static clips before clustering?
- Possible extensions: Contrast **Caption-Driven Generative Video Curation** (`Panda-70M / Koala-36M / Movie Gen / Wan`) vs. **Caption-Free SSL Video Curation** (`V-JEPA 2`) in our upcoming blog post!
