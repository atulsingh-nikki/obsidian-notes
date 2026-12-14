---
title: "DataComp-LM (DCLM): In Search of the Next Generation of Training Sets for Language Models (2024)"
aliases:
  - DCLM
  - DataComp-LM
  - DCLM-Baseline
authors:
  - Jeffrey Li
  - Alex Fang
  - Georgios Smyrnis
  - Maor Ivgi
  - Matt Jordan
  - Samir Yitzhak Gadre
  - Ludwig Schmidt
  - et al.
year: 2024
venue: "NeurIPS 2024 (Datasets and Benchmarks Track)"
doi: "10.48550/arXiv.2406.11794"
arxiv: "https://arxiv.org/abs/2406.11794"
code: "https://github.com/mlfoundations/dclm"
citations: 0
dataset:
  - DCLM-Pool (240T tokens, 200B docs)
  - DCLM-Baseline (3.8T tokens, 3B docs)
  - 53-task evaluation suite (22 CORE tasks + MMLU)
tags:
  - paper
  - deep-learning
  - llm
  - data-curation
  - benchmark
  - deduplication
  - pretraining-data
fields:
  - nlp
  - data-centric-ai
  - foundation-models
related:
  - "[[DataComp In Search of the Next Generation of Multimodal Datasets (2023)|DataComp]]"
  - "[[The FineWeb Datasets Decanting the Web for the Finest Text Data at Scale (2024)|FineWeb]]"
  - "[[Dolma An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research (2024)|Dolma]]"
  - "[[Nemotron-CC Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset (2025)|Nemotron-CC]]"
predecessors:
  - "[[DataComp In Search of the Next Generation of Multimodal Datasets (2023)|DataComp]]"
  - "[[Dolma An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research (2024)|Dolma]]"
successors:
  - "[[Nemotron-CC Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset (2025)|Nemotron-CC]]"
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
**DataComp-LM (DCLM)** brings the controlled data-centric benchmarking paradigm of multimodal **DataComp** to Large Language Models. Holding the model architecture and training code (`open_lm`) fixed across standardized Chinchilla-relative scales (from **411M-1x** up to **7B-2x** and flagship **7B @ 2.6T tokens**), DCLM provides a massive **240-trillion-token** raw Common Crawl pool (**DCLM-Pool**) and a **53-task evaluation suite** (including **22 low-variance CORE tasks** and 5-shot MMLU) so researchers can rigorously ablate extraction, heuristic filtering, deduplication, and model-based filtering.

Its main curated release, **DCLM-Baseline** (**3.8T tokens**, ~1.4% retention of DCLM-Pool), proves that **model-based filtering with a simple fastText classifier** trained on high-quality conversational/explanatory positives (`OpenHermes 2.5` + `Reddit ELI5`) is the single largest lever in web curation. A 7B model trained on 2.5T–2.6T tokens of DCLM-Baseline (+ code/math) reaches **63.7% 5-shot MMLU** — beating prior open-data SOTA (`MAP-Neo-7B`, 57.1%) by **+6.6 pp** with ~40% less compute, surpassing `Mistral-7B-v0.3` (62.7%), and approaching `Llama-3-8B` (66.2%) trained on 6× more tokens.

# Key Idea
> Fix the LLM training stack and run controlled ablations over a 240T-token raw pool — demonstrating that fast HTML extraction (`Resiliparse`), 13-gram Bloom-filter dedup (`BFF`), and top-10% `fastText` model-based filtering outperform prior open corpora by +6.6 MMLU.

# Method
- **Standardized Compute Scales (`open_lm`):** `411M-1x` (~8.2B tokens), `1B-1x` (1.4B params, ~28B tokens), `3B-1x` (~60B tokens), `7B-1x` (~140B tokens), `7B-2x` (~280B tokens), plus flagship 7B runs at 2.5T–2.6T tokens.
- **Four-Stage `DCLM-Baseline` Data Funnel (GPT-NeoX tokens):**
  1. **HTML Extraction (`DCLM-Pool` $\to$ 240T tokens, ~200B docs, ~370 TB):** Uses **`Resiliparse`** over 96 pre-2023 Common Crawl dumps — ~8× faster than Trafilatura while delivering competitive downstream quality.
  2. **Heuristic Filtering ($\to$ ~47.8T tokens, 19.9%):** Applies fastText English language ID plus RefinedWeb-style length, repetition, stop-word, and punctuation heuristics.
  3. **Bloom Filter-Based Fuzzy Deduplication (`BFF` $\to$ ~32.9T tokens, 13.7%):** Sharded paragraph & document fuzzy dedup using **`13`-gram** token windows (dropping documents with $>80\%$ matching 13-grams; 5-grams hurt MMLU). Matches MinHash + Suffix Array accuracy within ~0.2 pp at dramatically higher throughput and lower RAM.
  4. **Model-Based Quality Filtering ($\to$ 3.8T tokens, ~3B docs, ~1.4% retention):** Trains a lightweight binary **fastText** classifier using positive examples from **OpenHermes 2.5** + high-scoring **Reddit `r/ExplainLikeImFive` (ELI5)** against random RefinedWeb negatives, retaining the **top 10%** highest-scoring documents.
- **Evaluation Metrics:** **CORE** (centered accuracy across 22 low-variance core benchmarks where random = 0 and perfect = 1), **Extended** (53 tasks), and **5-shot MMLU**.

# Results
- **Flagship 7B Model (`DCLM-7B`, 2.5T–2.6T tokens of DCLM-Baseline + StarCoder + ProofPile2):**
  - **DCLM-7B:** **63.7%** MMLU (5-shot), **56.1 / 56.0** CORE (v1/v2), **43.6 / 44.3** Extended.
  - **MAP-Neo-7B** (prior open-data SOTA, 4.5T tokens): 57.1% MMLU, 50.2 CORE (**DCLM-7B wins by +6.6 pp MMLU with ~40% less compute**).
  - **OLMo-1.7-7B** (open data, 2.1T tokens): 54.0% MMLU, 47.0 CORE.
  - **Mistral-7B-v0.3** (closed data): 62.7% MMLU, 57.0 CORE.
  - **Llama-3-8B** (closed data, 15T tokens): 66.2% MMLU, 57.6 CORE.
- **Controlled `7B-1x` Scale (140B tokens):** **DCLM-Baseline** hits **~48.9 CORE / ~50.8 MMLU**, dramatically outperforming **Dolma v1** (35.0 CORE / 18.4 MMLU) and **C4** (34.2 CORE).
- **Controlled `411M-1x` Leaderboard:** `FineWeb-Edu` (`0.1829` CORE) and `DCLM-Baseline` (`0.1804` CORE) lead the field far ahead of `RedPajama` (`0.1539`), `RefinedWeb` (`0.1512`), `Dolma v1` (`0.1360`), and `C4` (`0.1311`).

# Why it Mattered
- Proved scientifically — under identical training recipes — that **model-based quality filtering** (even with a CPU-fast `fastText` linear bag-of-ngrams classifier!) accounts for a massive fraction of the gap between open datasets and closed frontier models.
- Introduced **BFF (Bloom Filter Fuzzy dedup)** and **Resiliparse** as ultra-fast engineering alternatives to slow HTML parsers and RAM-heavy MinHash/suffix-array jobs.

# Architectural Pattern
- **Extreme-selectivity funnel (~1.4% retention):** `240T raw HTML -> Resiliparse -> light heuristics (20%) -> 13-gram BFF dedup (13.7%) -> top-10% fastText quality filter (1.4% = 3.8T)`.
- **Instruction/Explanatory positive sets for pretraining filters:** Using clean Q&A/explanatory text (`OH-2.5` + `ELI5`) rather than encyclopedic-only text (Wikipedia) yields stronger reasoning and general-knowledge pretraining distributions.

# Connections
- **Contemporaries:** [[The FineWeb Datasets Decanting the Web for the Finest Text Data at Scale (2024)|FineWeb]], [[Dolma An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research (2024)|Dolma]], [[DataComp In Search of the Next Generation of Multimodal Datasets (2023)|DataComp]].
- **Influence:** `DCLM-Baseline` and its fastText quality filter directly became one of the core classifiers inside [[Nemotron-CC Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset (2025)|Nemotron-CC]]'s ensemble.

# Implementation Notes
- **`BFF` 13-gram window choice matters:** DCLM's ablation showed aggressive 5-gram fuzzy dedup actually *degraded* MMLU compared to 13-gram fuzzy dedup.
- FastText scoring runs orders of magnitude faster than transformer classifiers (`arctic-embed-m`), enabling cheap experimentation over 30T+ token pools.

# Critiques / Limitations
- **Token Exhaustion at 1.4% Retention:** Discarding 98.6% of the 240T raw pool leaves 3.8T tokens — great for 2–3T training runs, but insufficient without repetition or synthetic expansion for 15T+ long-horizon training (directly motivating Nemotron-CC).
- **Scale & Seed Ceiling:** Systematic ablations stopped at 7B models with limited multi-seed variance sweeps due to compute costs.
- **English-Only & Web-Centric:** Strictly English; code and mathematical proof corpora were mixed in externally for the flagship 7B run rather than ablated inside the core pipeline.
- **Filter Bias:** Top-10% filtering toward `OH-2.5` + `ELI5` may discard creative, technical, or niche prose under-represented in the 53-task benchmark.

# Repro / Resources
- Paper: <https://arxiv.org/abs/2406.11794>
- Official Repo: <https://github.com/mlfoundations/dclm>
- Hugging Face Org & Datasets: <https://huggingface.co/mlfoundations>

---

# Educational Connections

## Undergraduate-Level Concepts
- **Probabilistic Data Structures:** Bloom filters, false-positive rate sizing, and $n$-gram shingling (`13`-grams vs. `5`-grams).
- **Linear Classifiers:** Bag-of-subword-ngrams binary classification (`fastText`) and precision/recall cutoff thresholds (top 10%).

## Postgraduate-Level Concepts
- **Data-Centric Scaling Laws:** Controlling Chinchilla compute multipliers (`1x`, `2x`, `5x`) while varying only dataset quality.
- **Evaluation Methodology:** Constructing low-variance centered benchmark aggregates (**CORE**) that correlate reliably across model scales.

---

# My Notes
- How this connects to my projects: Shows the complete engineering tradeoff matrix between throughput (`Resiliparse`, `BFF`, `fastText`) and accuracy across 240T raw tokens.
- Open questions: How sensitive is DCLM's fastText filter to the exact choice of positive examples (`OH-2.5` + `ELI5` vs. synthetic rubrics like FineWeb-Edu)?
- Possible extensions: Pair DCLM's 240T $\to$ 3.8T funnel diagram with FineWeb's 36T $\to$ 15T $\to$ 1.3T funnel in our blog post.
