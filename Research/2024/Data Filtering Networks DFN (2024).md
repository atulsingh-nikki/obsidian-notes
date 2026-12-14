---
title: "Data Filtering Networks (2024)"
aliases:
  - DFN
  - DFN-2B
  - DFN-5B
authors:
  - Alex Fang
  - Albin Madappally Jose
  - Amit Jain
  - Ludwig Schmidt
  - Alexander Toshev
  - Vaishaal Shankar
year: 2024
venue: "ICLR 2024"
doi: "10.48550/arXiv.2309.17425"
arxiv: "https://arxiv.org/abs/2309.17425"
code: "https://github.com/apple/axlearn"
citations: 0
dataset:
  - HQITP-350M
  - CC12M
  - CommonPool-12.8B
  - DFN-2B
  - DFN-5B
tags:
  - paper
  - deep-learning
  - multimodal
  - vision-language
  - data-curation
  - data-filtering
  - clip
fields:
  - vision
  - multimodal-learning
  - data-centric-ai
related:
  - "[[DataComp In Search of the Next Generation of Multimodal Datasets (2023)|DataComp]]"
  - "[[Demystifying CLIP Data MetaCLIP (2024)|MetaCLIP]]"
  - "[[CLIP Learning Transferable Visual Models From Natural Language Supervision (2021)|CLIP]]"
  - "[[LAION-5B An Open Large-Scale Dataset for Training Next Generation Image-Text Models (2022)|LAION-5B]]"
predecessors:
  - "[[DataComp In Search of the Next Generation of Multimodal Datasets (2023)|DataComp]]"
  - "[[CLIP Learning Transferable Visual Models From Natural Language Supervision (2021)|CLIP]]"
successors: []
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
**Data Filtering Networks (DFN)** formalizes and studies the practice of using neural networks specifically trained to score and filter massive uncurated web pools of image-text pairs. Its most striking scientific discovery is that **a model's quality as a data filter is decoupled from its downstream benchmark accuracy**: a smaller model trained exclusively on clean, high-quality data (such as CC12M or HQITP-350M) can curate far stronger datasets than a higher-ImageNet-accuracy model trained on noisy web data.

Using purpose-built DFNs (trained on Apple's high-quality `HQITP-350M` seed set and fine-tuned on clean caption/classification sets with weight ensembling), the authors curate **DFN-2B** (from 12.8B pairs) and **DFN-5B** (from ~43B uncurated web pairs). Models trained on DFN datasets set new state-of-the-art zero-shot benchmarks — including **81.4%** ImageNet zero-shot for ViT-L/14 on DFN-2B and **84.4%** (**71.0%** 38-task DataComp average) for ViT-H/14-378 on DFN-5B.

# Key Idea
> Train dedicated Data Filtering Networks strictly on clean, high-quality data — because a model's ability to filter web noise is decoupled from its own downstream ImageNet accuracy.

# Method
- **Formalizing a DFN:** A DFN is a contrastive vision-language model (CLIP-style dual encoder) trained purely to score candidate $(x_{\text{img}}, x_{\text{txt}})$ pairs from a massive uncurated pool and retain the top-scoring subset.
- **Filter Quality $\ne$ Downstream Accuracy:**
  - Controlled experiments on DataComp show that adding noisy uncurated web data to a DFN's training set can *increase* the DFN's own ImageNet zero-shot accuracy while *degrading* the quality of the datasets it filters.
  - Conversely, small models trained solely on clean public data (**CC12M**, **CC3M**, **Shutterstock 15M**) act as surprisingly strong data filters.
- **Flagship DFN Construction:**
  - Trains a **ViT-B/32** CLIP network on **HQITP-350M** (~357M high-quality image-text pairs with human-verified captions).
  - Applies targeted fine-tuning on high-quality downstream sets (MS COCO, Flickr30k, ImageNet-1K) combined with **weight ensembling** (WiSE-FT style) to sharpen alignment without collapsing out-of-distribution coverage.
- **Curating DFN-2B and DFN-5B:**
  - **DFN-2B:** Filters **CommonPool-12.8B** down to **2B** high-scoring pairs.
  - **DFN-5B:** Filters an expanded **~42.6B–43B** uncurated web pool down to **5B** pairs using the flagship HQITP-350M DFN.

# Results
Evaluated on **ImageNet-1K zero-shot top-1** and the **DataComp 38-task average**:
- **ViT-B/16 on DFN-2B (224px):** **76.24%** ImageNet ZS, **60.92%** 38-task avg (IN-V2 68.20%, IN-R 83.10%, ObjectNet 63.19%).
- **ViT-L/14 on DFN-2B (224px):** **81.40%** ImageNet ZS, **66.86%** 38-task avg — surpassing both DataComp-1B ViT-L/14 (79.2% IN / 66.3% avg) and OpenAI CLIP ViT-L/14 (75.5% IN).
- **ViT-H/14 on DFN-5B (224px):** **83.44%** ImageNet ZS, **69.83%** 38-task avg.
- **ViT-H/14-378 on DFN-5B (378px):** **84.4%** ImageNet ZS (paper peak; 84.22% on HF card), **71.0%** 38-task avg (IN-V2 78.37%, IN-R 93.76%, IN-A 79.92%, ObjectNet 79.69%).

# Why it Mattered
- Overturned the intuitive assumption that "your strongest pretrained model is your best data filter," establishing **clean seed-data purity** as the key property of model-based curators.
- Proved that **scaling the raw candidate pool** (12.8B $\to$ 43B) and applying a strong learned filter unlocks massive gains even with standard CLIP architectures and losses.

# Architectural Pattern
- **Small clean filter $\to$ giant noisy pool $\to$ large target model:** Use a fast, lightweight ViT-B/32 model trained exclusively on curated seed data to score tens of billions of raw web pairs cheaply, then train ViT-L/H models on the filtered output.
- **Weight-ensembled filter tuning:** Blend pretrained and fine-tuned filter weights to improve signal precision without overfitting the filter to narrow benchmarks.

# Connections
- **Contemporaries:** [[DataComp In Search of the Next Generation of Multimodal Datasets (2023)|DataComp]], [[Demystifying CLIP Data MetaCLIP (2024)|MetaCLIP]], [[The FineWeb Datasets Decanting the Web for the Finest Text Data at Scale (2024)|FineWeb]] (which uses a parallel "small classifier trained on clean educational annotations" idea for text).
- **Influence:** Released DFN-2B and DFN-5B OpenCLIP checkpoints quickly became go-to open vision-language backbones across VLM and diffusion pipelines.

# Implementation Notes
- Because scoring 43B pairs requires one forward pass per pair, keeping the DFN lightweight (**ViT-B/32**) is essential for inference throughput.
- Public DFN models are available through Hugging Face (`apple/DFN-public`) and natively supported in OpenCLIP.

# Critiques / Limitations
- **Proprietary Seed Dependency:** While public-data DFNs (CC12M) validate the theory, the flagship DFN-5B results depend on Apple's private **HQITP-350M** dataset, limiting full end-to-end open reproduction.
- **Filter Blind Spots & Feedback Loops:** Learned neural filters impose their own inductive biases on the induced dataset, potentially discarding long-tail, abstract, OCR-heavy, or underrepresented cultural concepts.
- **Cleanliness vs. Diversity Trade-off:** High-threshold neural filtering improves standard benchmark averages but can narrow stylistic and semantic breadth compared to balanced metadata sampling (cf. MetaCLIP).

# Repro / Resources
- Paper: <https://arxiv.org/abs/2309.17425>
- Codebase (AXLearn): <https://github.com/apple/axlearn>
- Models (Hugging Face): `apple/DFN2B-CLIP-ViT-L-14`, `apple/DFN5B-CLIP-ViT-H-14-378` (also integrated in OpenCLIP)

---

# Educational Connections

## Undergraduate-Level Concepts
- **Linear Algebra:** Dual-encoder inner products / cosine similarity scoring across billions of $(x_{\text{img}}, x_{\text{txt}})$ pairs.
- **Probability & Statistics:** Selection bias, distribution shift induced by thresholding a classifier score, and precision–coverage tradeoffs.

## Postgraduate-Level Concepts
- **Model-Based Data Curation:** Decoupling discriminative performance (classification accuracy) from density/alignment estimation (filter quality).
- **Weight Ensembling (WiSE-FT):** Linear interpolation in weight space to preserve out-of-distribution generalization when adapting a filter model.

---

# My Notes
- How this connects to my projects: Highlights a crucial lesson for *any* model-based curation pipeline (vision or LLM): training your quality classifier on clean, pure seed data beats grabbing the highest-benchmark model trained on noisy data.
- Open questions: Does iterating DFN filtering across multiple generations (using a DFN-trained model as the next DFN) converge, improve, or cause mode collapse?
- Possible extensions: Compare DFN's model-based curation directly against MetaCLIP's model-free metadata balancing and FineWeb-Edu's LLM-annotated text classifier.
