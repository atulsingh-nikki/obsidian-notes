---
title: "Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset (2025)"
aliases:
  - Nemotron-CC
  - Nemotron-CC-HQ
authors:
  - Dan Su
  - Kezhi Kong
  - Ying Lin
  - Joseph Jennings
  - Brandon Norick
  - Markus Kliegl
  - Mostofa Patwary
  - Mohammad Shoeybi
  - Bryan Catanzaro
year: 2025
venue: "ACL 2025"
doi: "10.48550/arXiv.2412.02595"
arxiv: "https://arxiv.org/abs/2412.02595"
code: "https://github.com/NVIDIA/NeMo-Curator"
citations: 0
dataset:
  - Common Crawl (99 snapshots, 2013-2024)
  - Nemotron-CC (6.3T tokens)
  - Nemotron-CC-HQ (1.1T tokens)
tags:
  - paper
  - deep-learning
  - llm
  - data-curation
  - pretraining-data
  - synthetic-data
  - deduplication
fields:
  - nlp
  - data-centric-ai
  - foundation-models
related:
  - "[[The FineWeb Datasets Decanting the Web for the Finest Text Data at Scale (2024)|FineWeb]]"
  - "[[DataComp-LM DCLM In Search of the Next Generation of Training Sets for Language Models (2024)|DCLM]]"
  - "[[Dolma An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research (2024)|Dolma]]"
predecessors:
  - "[[The FineWeb Datasets Decanting the Web for the Finest Text Data at Scale (2024)|FineWeb]]"
  - "[[DataComp-LM DCLM In Search of the Next Generation of Training Sets for Language Models (2024)|DCLM]]"
successors: []
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
**Nemotron-CC** addresses the fundamental **quality-versus-quantity dilemma** in long-horizon LLM pretraining (15T+ tokens). Prior open web pipelines such as FineWeb-Edu and DCLM rely on aggressive single-model filtering that discards roughly 90% of Common Crawl, leaving too few unique real tokens for multi-trillion-token training runs without heavy epoch repetition.

Processing **99 Common Crawl snapshots** (`CC-MAIN-2013-20` through `CC-MAIN-2024-30`) via NVIDIA NeMo Curator, the authors scale back brittle heuristic filters, score every document using an **ensemble of complementary model-based quality classifiers**, bin documents into **20 fine-grained quality buckets** (grouped into 5 tiers), and apply **synthetic data rephrasing** (`Mistral-NeMo-12B-Instruct`) both to repair noisy low-quality pages and to diversify top-tier passages. The resulting **6.3 trillion token** English corpus (4.4T globally deduplicated real tokens + 1.9T synthetic tokens) matches DCLM's accuracy with **4× more unique real tokens**, and its 1.1T high-quality subset (`Nemotron-CC-HQ`) beats DCLM by +5.6 MMLU on 1T-token 8B runs.

# Key Idea
> Replace aggressive single-classifier pruning with classifier ensembling, 20-level quality bucketing, and targeted LLM synthetic rephrasing to preserve 4× more unique web tokens without sacrificing pretraining quality.

# Method
- **Reduced Heuristic Pruning:** Scales back strict hand-crafted heuristic rules (which often discard valid technical, code-adjacent, or non-standard prose) and defers most filtering decisions to learned models after extraction and global fuzzy deduplication.
- **Classifier Ensembling:** Combines three complementary model-based quality scorers:
  1. A **DCLM-style FastText quality classifier**,
  2. The **NeMo Curator FineWeb Mixtral Edu classifier**, and
  3. The **FineWeb Nemotron-4 Edu classifier** (trained on `Nemotron-4-340B-Instruct` annotations on a 0–5 educational quality scale).
- **Fine-Grained Bucketing & Tiering:** Maps continuous classifier scores via percentile thresholds into **20 discrete quality buckets** (`0` = lowest to `19` = highest), combines them across the ensemble, and groups them into **5 quality tiers** so data mixtures can be tuned cleanly for short-horizon (1T) or long-horizon (15T) budgets.
- **Targeted Synthetic Data Rephrasing (SDG):** Runs `Mistral-NeMo-12B-Instruct` (via TensorRT-LLM) on both ends of the quality distribution:
  - *Low-quality buckets:* rephrased to strip boilerplate and fix syntax, recovering otherwise discarded web text.
  - *High-quality buckets (e.g., buckets 18–19):* expanded into multiple distinct views across **5 prompt templates**:
    1. **Wikipedia:** clean encyclopedic prose rewrite,
    2. **Diverse Q&A:** open-ended, yes/no, and multiple-choice question–answer pairs,
    3. **Distill:** concise factual summaries,
    4. **Extract Knowledge:** removing filler to isolate core factual statements,
    5. **Knowledge List:** structured bulleted takeaways.
- **Corpus Composition:** **6.3T total tokens** = **4.4T** globally deduplicated real tokens + **1.9T** synthetic tokens (including >1.5T high-quality synthetic tokens); `Nemotron-CC-HQ` comprises **1.1T tokens** (~0.6T unique after global fuzzy dedup).

# Results
- **Unique Token Retention:** Full 6.3T Nemotron-CC matches DCLM's MMLU performance while supplying **4× more unique real tokens**.
- **Short Horizon (8B model, 1T tokens):** `Nemotron-CC-HQ` outperforms an 8B model trained on DCLM by **+5.6 MMLU**.
- **Long Horizon (8B model, 15T tokens total, 7.2T from Nemotron-CC):** Outperforms **Llama 3.1 8B** by **+5.0 MMLU**, **+3.1 ARC-Challenge**, and **+0.5 average** across 10 diverse downstream benchmarks.

# Why it Mattered
- Proved that extreme single-classifier filtering creates a **data wall** for 15T+ token pretraining runs, and showed how to break through it cleanly via **soft quality bucketing** plus **LLM-driven synthetic rephrasing**.
- Established an open, reproducible blueprint for combining real Common Crawl tokens with structured synthetic views (Q&A, distillation, encyclopedic rewrites) at multi-trillion-token scale.

# Architectural Pattern
- **Multi-stage data funnel:** `WARC extraction -> light heuristics -> global fuzzy dedup -> multi-classifier ensemble scoring -> 20-bucket stratification -> targeted LLM synthetic rephrasing -> curriculum/horizon-aware mixture`.
- **Two-ended synthetic augmentation:** using a mid-sized instruct LLM (12B) both to *rescue* noisy low-tier web text and to *multiply* unique views of top-tier educational documents.

# Connections
- **Contemporaries:** [[The FineWeb Datasets Decanting the Web for the Finest Text Data at Scale (2024)|FineWeb]], [[DataComp-LM DCLM In Search of the Next Generation of Training Sets for Language Models (2024)|DCLM]], [[Dolma An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research (2024)|Dolma]].
- **Influence:** Directly shapes long-horizon pretraining data pipelines (10T–30T+ tokens) where unique web text is scarce and synthetic rephrasing replaces naive multi-epoch repetition.

# Implementation Notes
- Built on NVIDIA's GPU-accelerated **NeMo Curator** pipeline and **TensorRT-LLM** inference for generating 1.9T synthetic tokens cost-effectively.
- Global fuzzy deduplication across 99 Common Crawl snapshots is critical before scoring and rephrasing so synthetic compute is not wasted rewriting duplicate pages.
- Percentile-based bucketing (20 buckets) makes it straightforward to anneal toward higher-quality tiers in the final cooldown phase of pretraining.

# Critiques / Limitations
- **Single Ensembling Design:** Compute constraints prevented exhaustive ablations over classifier combinations, aggregation rules, and top-bucket thresholds.
- **Unverified Factual Fidelity of Synthetic Text:** Synthetic rephrasings were not systematically audited for subtle hallucinations, factual drift, or stylistic homogenization.
- **Medium-Quality Buckets Untested for SDG:** Rephrasing targeted only low- and high-quality tiers, leaving mid-tier synthetic gains unexplored.
- **English-Only:** All classifiers, prompts, and benchmarks are strictly English-only.

# Repro / Resources
- Paper: <https://arxiv.org/abs/2412.02595>
- Curation Pipeline: <https://github.com/NVIDIA/NeMo-Curator>
- Dataset (Common Crawl): <https://data.commoncrawl.org/contrib/Nemotron/Nemotron-CC/>
- Hugging Face (NVIDIA): <https://huggingface.co/datasets/nvidia/Nemotron-CC-v2.1>

---

# Educational Connections

## Undergraduate-Level Concepts
- **Probability & Statistics:** Percentile binning, ensemble score aggregation, and variance reduction across heterogeneous classifiers.
- **Data Structures & Algorithms:** Distributed fuzzy deduplication (MinHash/LSH) across terabytes of web snapshots.
- **Optimization Basics:** Data-constrained scaling trade-offs between unique tokens and repeated epochs.

## Postgraduate-Level Concepts
- **Data-Centric AI:** Quality-vs-quantity Pareto frontiers in web-scale corpus curation.
- **Synthetic Data Generation:** Using instruction-tuned LLMs as nonlinear semantic data augmentors (distillation, Q&A reformulation, style normalization).
- **Research Methodology:** Short-horizon (1T) vs. long-horizon (15T) controlled pretraining evaluations.

---

# My Notes
- How this connects to my projects: Directly illustrates how modern foundation model teams handle the transition from raw web crawls to multi-trillion-token curated + synthetic mixtures.
- Open questions: How much synthetic rephrasing can be mixed before model-collapse / stylistic homogenization effects appear across iterative model generations?
- Possible extensions: Compare Nemotron-CC's bucketing + rephrasing recipe directly against FineWeb-Edu and DCLM in a unified "Modern DL Data Pipeline" blog post.
