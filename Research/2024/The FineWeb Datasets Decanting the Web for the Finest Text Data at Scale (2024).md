---
title: "The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale (2024)"
aliases:
  - FineWeb
  - FineWeb-Edu
authors:
  - Guilherme Penedo
  - Hynek Kydlíček
  - Loubna Ben Allal
  - Anton Lozhkov
  - Margaret Mitchell
  - Colin Raffel
  - Leandro Von Werra
  - Thomas Wolf
year: 2024
venue: "NeurIPS 2024 (Datasets and Benchmarks Track)"
doi: "10.48550/arXiv.2406.17557"
arxiv: "https://arxiv.org/abs/2406.17557"
code: "https://github.com/huggingface/datatrove"
citations: 0
dataset:
  - Common Crawl (96 snapshots, 2013-2024)
  - FineWeb (15T tokens)
  - FineWeb-Edu (1.3T tokens)
tags:
  - paper
  - deep-learning
  - llm
  - data-curation
  - pretraining-data
  - deduplication
  - common-crawl
fields:
  - nlp
  - data-centric-ai
  - foundation-models
related:
  - "[[DataComp-LM DCLM In Search of the Next Generation of Training Sets for Language Models (2024)|DCLM]]"
  - "[[Dolma An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research (2024)|Dolma]]"
  - "[[Nemotron-CC Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset (2025)|Nemotron-CC]]"
  - "[[Deduplicating Training Data Makes Language Models Better (2022)|Lee et al. Deduplication]]"
predecessors:
  - "[[Deduplicating Training Data Makes Language Models Better (2022)|Lee et al. Deduplication]]"
  - "[[Dolma An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research (2024)|Dolma]]"
successors:
  - "[[Nemotron-CC Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset (2025)|Nemotron-CC]]"
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
**FineWeb** is Hugging Face's open, rigorously ablated blueprint for turning raw web crawls into high-performing LLM pretraining data. Starting from **96 Common Crawl snapshots** (2013–2024, ~36T initial extracted tokens), the authors systematically test every engineering decision — HTML extraction (`Trafilatura` on raw WARC vs. WET), URL/language filtering, per-dump vs. global MinHash deduplication, custom line-level heuristics, and PII anonymization — using 1.82B-parameter ablation models trained on 28B–350B tokens to produce the **15 trillion token** (**~44 TB**) FineWeb dataset.

Building on FineWeb, the authors introduce **FineWeb-Edu** (**1.3T tokens**): they prompt `Llama-3-70B-Instruct` to annotate ~500k documents on a 0–5 educational quality scale, distill those labels into a lightweight `Snowflake-arctic-embed-m` regression classifier (82% F1 at threshold $\ge 3$), and filter all 15T tokens. FineWeb-Edu delivers massive gains on knowledge and reasoning benchmarks (+~4 pp MMLU, +~11 pp ARC), reaching C4/Dolma MMLU baselines in roughly **10× fewer tokens**.

# Key Idea
> Systematically ablate every stage of Common Crawl processing — from WARC extraction and per-dump MinHash dedup to distilled LLM educational scoring — to turn raw web scrapes into 15T high-signal tokens (FineWeb) and 1.3T educational tokens (FineWeb-Edu).

# Method
1. **WARC Text Extraction (`Trafilatura` via `DataTrove`):** Processes raw HTML **WARC** files with Trafilatura instead of Common Crawl's pre-extracted **WET** text files, eliminating massive amounts of navigation menus, headers, and boilerplate (~36T initial GPT-2 tokens).
2. **Base & Language Filtering:** Removes spam/adult domains via URL blocklists and keeps English documents scoring $\ge 0.65$ on **fastText** language ID.
3. **Quality & Repetition Heuristics:** Applies adapted **Gopher** repetition/quality filters and selective **C4** filters (intentionally omitting C4's document-level terminal-punctuation rule, which pruned ~30% of data too aggressively).
4. **Per-Dump MinHash LSH Deduplication:**
   - Word **5-grams**, **112 hash functions** split into **14 bands of 8 hashes** (approximating Jaccard threshold $s \ge 0.75$).
   - **Key empirical surprise:** **Per-snapshot (per-dump) deduplication** outperformed chronological global deduplication across all 96 dumps, because global dedup over-pruned valid recurring content and temporal diversity.
5. **Three Custom FineWeb Line-Level Heuristics:**
   - Drop docs where fraction of lines ending in punctuation is $\le 0.12$ (~10.14% tokens removed).
   - Drop docs where fraction of characters in duplicated lines is $\ge 0.10$ (stricter than MassiveText's $0.20$).
   - Drop docs where fraction of lines shorter than 30 characters is $\ge 0.67$ (~3.73% tokens removed).
6. **PII Anonymization & Conservative Toxicity Policy:** Regex-anonymizes emails and public IP addresses; deliberately avoids heavy toxicity or Wikipedia-only classifiers to preserve linguistic and cultural diversity. Final size: **15T GPT-2 tokens (~44 TB)**.
7. **FineWeb-Edu (Synthetic Teacher $\to$ Compact Classifier):**
   - `Llama-3-70B-Instruct` scores ~460k–500k documents on a 0–5 additive educational scale.
   - A linear head on frozen **`Snowflake-arctic-embed-m`** (~0.1B params) is trained on those annotations (82% F1 at score $\ge 3$) and run across all 15T tokens, yielding **FineWeb-Edu** ($\ge 3$, **1.3T tokens**, ~8% retention) and **FineWeb-Edu-score-2** ($\ge 2$, **5.4T tokens**).

# Results
- **Ablation Models (1.71B non-embedding / 1.82B total params, 350B tokens, `lighteval`):**
  - **Base FineWeb (15T)** matches or beats **RefinedWeb, Dolma, C4, SlimPajama, RedPajama-v2, and The Pile** on the aggregate zero-shot suite (CommonSenseQA, HellaSwag, OpenBookQA, PIQA, SIQA, WinoGrande, ARC, MMLU).
  - **FineWeb-Edu vs. FineWeb:**
    - **Aggregate average:** **+~2 percentage points** over base FineWeb.
    - **MMLU:** **~33% $\to$ ~37%** (~12% relative gain), matching C4/Dolma MMLU with roughly **10× fewer tokens**.
    - **ARC:** **~46% $\to$ ~57%** (~24% relative gain).
  - **Threshold Sensitivity:** Raising the cutoff to score $\ge 4$ further improves academic knowledge tasks but begins degrading commonsense completion benchmarks like **HellaSwag**, confirming $\ge 3$ as the sweet spot.

# Why it Mattered
- Demystified the dark art of Common Crawl curation with **full end-to-end ablations** and open-source production code (`DataTrove`), making 15T-token web curation reproducible.
- Popularized the **LLM-as-annotator $\to$ lightweight embedding-classifier** pattern (`Llama-3-70B` $\to$ `arctic-embed-m`) now ubiquitous in LLM data filtering.

# Architectural Pattern
- **Two-tier web curation pipeline:** (1) Broad, diversity-preserving heuristic + per-dump MinHash cleanup (`FineWeb`, 15T) $\to$ (2) Distilled LLM-rubric quality classifier (`FineWeb-Edu`, 1.3T) for sample-efficient knowledge pretraining and cooldown phases.

# Connections
- **Contemporaries:** [[DataComp-LM DCLM In Search of the Next Generation of Training Sets for Language Models (2024)|DCLM]], [[Dolma An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research (2024)|Dolma]], [[Data Filtering Networks DFN (2024)|DFN]].
- **Influence:** `FineWeb` and `FineWeb-Edu` immediately became the default open English pretraining corpora for academic and open-weight LLMs and directly informed [[Nemotron-CC Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset (2025)|Nemotron-CC]]'s classifier ensemble.

# Implementation Notes
- All pipeline stages ship in Hugging Face's open-source **`DataTrove`** Python/Spark-style processing library (`fineweb.py`).
- Using WARC + Trafilatura is significantly more compute-intensive than reading pre-extracted WET files, but pays off immediately in downstream accuracy.

# Critiques / Limitations
- **Scarcity of Code & Specialized Formats:** Uniform Trafilatura extraction and web heuristics under-represent programming code and structured STEM repositories; must be mixed with dedicated code/math corpora.
- **Residual Web Toxicity & Bias:** Minimal toxicity filtering preserves dialect diversity at the cost of retaining internet stereotypes, misinformation, and toxic language.
- **Teacher Rubric Bias:** FineWeb-Edu inherits the educational preferences and blind spots of `Llama-3-70B-Instruct` and removes ~92% of tokens, creating a token bottleneck for >10T runs.
- **English-Only:** Multilingual curation was deferred to follow-up work (FineWeb-2).

# Repro / Resources
- Paper: <https://arxiv.org/abs/2406.17557>
- Code (`DataTrove`): <https://github.com/huggingface/datatrove>
- Datasets: <https://huggingface.co/datasets/HuggingFaceFW/fineweb> and <https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu>

---

# Educational Connections

## Undergraduate-Level Concepts
- **Hashing & Probabilistic Data Structures:** MinHash LSH with 14 bands × 8 hashes ($1 - (1 - s^8)^{14}$) approximating Jaccard similarity $0.75$.
- **Text Processing & Heuristics:** HTML DOM boilerplate removal, regex PII redaction, and statistical line-length/punctuation distributions.

## Postgraduate-Level Concepts
- **Knowledge Distillation for Data Curation:** Compressing a 70B LLM's rubric judgments into a 100M-parameter embedding classifier to label 15 trillion tokens cheaply.
- **Controlled Ablation Methodology:** Designing fast, low-variance proxy training suites (1.82B @ 28B tokens) to make statistically reliable data engineering decisions.

---

# My Notes
- How this connects to my projects: Arguably the single clearest "textbook" paper on every practical stage of collecting and cleaning web data for deep learning.
- Open questions: Why did per-dump MinHash dedup beat global dedup across 96 dumps — is it temporal freshness, implicit upsampling of enduring high-quality pages, or cluster-graph chaining artifacts?
- Possible extensions: Great anchor paper for our upcoming deep-dive blog post comparing LLM and Vision data pipelines side by side.
