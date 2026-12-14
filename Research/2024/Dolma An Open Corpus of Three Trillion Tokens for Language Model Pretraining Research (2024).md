---
title: "Dolma: An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research (2024)"
aliases:
  - Dolma
  - Dolma Toolkit
authors:
  - Luca Soldaini
  - Rodney Kinney
  - Akshita Bhagia
  - Dustin Schwenk
  - David Atkinson
  - Russell Authur
  - Dirk Groeneveld
  - Jesse Dodge
  - Kyle Lo
  - et al.
year: 2024
venue: "ACL 2024 (Best Resource Paper Award)"
doi: "10.48550/arXiv.2402.00159"
arxiv: "https://arxiv.org/abs/2402.00159"
code: "https://github.com/allenai/dolma"
citations: 0
dataset:
  - Dolma v1 (3.06T tokens, 4.37B docs)
  - Common Crawl
  - The Stack (GitHub)
  - peS2o (Semantic Scholar)
  - Reddit (Pushshift)
  - Project Gutenberg & Wikipedia
tags:
  - paper
  - deep-learning
  - llm
  - data-curation
  - pretraining-data
  - deduplication
  - open-science
fields:
  - nlp
  - data-centric-ai
  - foundation-models
related:
  - "[[The FineWeb Datasets Decanting the Web for the Finest Text Data at Scale (2024)|FineWeb]]"
  - "[[DataComp-LM DCLM In Search of the Next Generation of Training Sets for Language Models (2024)|DCLM]]"
  - "[[DoReMi Optimizing Data Mixtures Speeds Up Language Model Pretraining (2023)|DoReMi]]"
  - "[[Deduplicating Training Data Makes Language Models Better (2022)|Lee et al. Deduplication]]"
predecessors:
  - "[[Deduplicating Training Data Makes Language Models Better (2022)|Lee et al. Deduplication]]"
successors:
  - "[[The FineWeb Datasets Decanting the Web for the Finest Text Data at Scale (2024)|FineWeb]]"
  - "[[DataComp-LM DCLM In Search of the Next Generation of Training Sets for Language Models (2024)|DCLM]]"
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
**Dolma** (ACL 2024 Best Resource Paper) is AllenAI's fully open **3-trillion-token** English pretraining corpus and high-performance Rust curation toolkit (**Dolma Toolkit**), created to power open-science LLM pretraining research (starting with **OLMo**). Unlike purely web-scraped datasets, Dolma blends six heterogeneous sources — **Common Crawl** (2,479B tokens), **The Stack / GitHub** (411B), **Reddit** (89B), **Semantic Scholar `peS2o`** (70B), **Project Gutenberg** (6.0B), and **Wikipedia/Wikibooks** (4.3B) — totaling **3,059B LLaMA tokens** (~11.5 TB UTF-8 across 4.37B documents) under an open ODC-BY license.

Beyond releasing the data itself, Dolma documents and open-sources a complete, auditable curation pipeline — language ID, Gopher + C4 quality heuristics, Jigsaw-trained hate/NSFW fastText filters, regex PII redaction, and **3-level Rust Bloom-filter exact deduplication** (URL, document, and paragraph) — and runs controlled 1.2B-parameter ablations on 150B tokens showing that multi-source curation matches The Pile's domain breadth at **10× the scale**.

# Key Idea
> Open-source both a 3-trillion-token multi-domain pretraining corpus and its fast Rust curation toolkit — proving that combining web data with code, scientific papers, books, and social text outperforms web-only corpora in cross-domain coverage.

# Method
- **Multi-Source Corpus Assembly (Dolma v1, 3,059B LLaMA tokens / 11.5 TB):**
  - **Common Crawl (2020–2023, incl. C4-style web partition):** 2,479B tokens (3,734M docs)
  - **GitHub (`The Stack`):** 411B tokens (210M docs)
  - **Reddit (`Pushshift`):** 89B tokens (377M docs)
  - **Semantic Scholar (`peS2o`):** 70B tokens (38.8M docs)
  - **Project Gutenberg:** 6.0B tokens (56k docs)
  - **Wikipedia & Wikibooks:** 4.3B tokens (6.2M docs)
- **Six-Stage Rust `Dolma Toolkit` Curation Pipeline:**
  1. **Language ID:** `fastText` English language filtering.
  2. **Quality & Repetition Heuristics:** Combines **Gopher** rules (word/line length, symbol-to-word ratios, stop-word frequency, ellipsis counts) with **C4** rules (including C4's `NoPunc` paragraph filter).
  3. **Toxicity & NSFW Filtering:** Two separate binary `fastText` classifiers trained on the **Jigsaw Toxic Comments** dataset (a hate detector and an NSFW detector) applied at conservative high-probability thresholds to remove blatant toxicity without massive false-positive loss.
  4. **Regex PII Masking:** High-precision regex matching over **3 categories** (emails, IP addresses, phone numbers) chosen over heavier NLP NER tools (e.g., Presidio) for multi-TB throughput. Documents with $\le 5$ spans are masked with placeholder tokens (`|||EMAIL_ADDRESS|||`); documents with $> 5$ spans are dropped outright.
  5. **3-Granularity Exact Deduplication (Rust Bloom Filters):** Exact deduplication at **URL**, **document**, and **paragraph** levels (plus benchmark decontamination) using memory-efficient Rust Bloom filters with a default **$0.01$ (1%) false-positive rate**.
  6. **Configurable Domain Mixing:** Flexible streaming mixer enabling arbitrary per-source reweighting across OLMo training runs (and later v1.6/v1.7 additions like arXiv, StackExchange, and Flan).

# Results
- **Controlled 1.2B-Parameter Ablations (150B tokens per corpus, Paloma multi-domain perplexity + HellaSwag):**
  - **Multi-Domain Coverage:** **Dolma** and **The Pile** deliver substantially lower average perplexity across diverse Paloma domains than web-only datasets (**C4**, **mC4**, **Falcon RefinedWeb**), which degrade sharply on specialized domains like programming code and academic papers.
  - **10× Scale Parity with The Pile:** Matches The Pile's domain breadth while providing **~3.06T tokens** (~10× larger).
  - **Heuristic Filter Ablations:** Combining Gopher repetition/quality filters with C4's `NoPunc` paragraph filter measurably improves Paloma perplexity and HellaSwag accuracy over unfiltered web scrapes.
  - *(Note: Later cross-corpus benchmarks in DCLM showed that Dolma v1's lack of model-based web quality filtering leaves a gap on reasoning benchmarks like MMLU compared to FineWeb-Edu and DCLM-Baseline — directly motivating Dolma v1.7+ and OLMo 2 data improvements.)*

# Why it Mattered
- Set the **gold standard for transparency, documentation, and open-source data tooling** in LLM research (winning ACL 2024 Best Resource Paper) and enabled fully open end-to-end LLM reproduction (**OLMo**).
- Provided a reusable, blazing-fast Rust toolkit (`allenai/dolma`) adopted widely across academic and industry data teams for tagging, filtering, PII scrubbing, deduplicating, and mixing terabyte corpora.

# Architectural Pattern
- **Tag-then-Mix Architecture:** Rather than destructively rewriting terabytes of JSONL on every experiment, the Dolma Toolkit computes lightweight sidecar **attribute tags** (language, quality scores, PII spans, duplicate flags) per document and applies filters/weights on the fly during the final **mixing** pass.

# Connections
- **Contemporaries:** [[The FineWeb Datasets Decanting the Web for the Finest Text Data at Scale (2024)|FineWeb]], [[DataComp-LM DCLM In Search of the Next Generation of Training Sets for Language Models (2024)|DCLM]], [[DoReMi Optimizing Data Mixtures Speeds Up Language Model Pretraining (2023)|DoReMi]].
- **Influence:** Pioneered the decoupled **sidecar-attribute + streaming-mixer** data architecture and demonstrated why multi-source corpora remain indispensable alongside refined Common Crawl subsets.

# Implementation Notes
- Exact Bloom-filter deduplication in Rust runs in bounded memory with a 1% false-positive rate, avoiding the massive distributed shuffle required by exact hash tables or full-corpus MinHash graphs.
- Sidecar attribute JSONs allow rapid iteration on filter thresholds without re-running expensive text-extraction or classifier passes.

# Critiques / Limitations
- **No Fuzzy Dedup or Model-Based Quality Filtering in v1:** Relying strictly on exact Bloom filters and Gopher/C4 heuristics leaves near-duplicate web pages and lower-educational-value web text intact (causing Dolma v1 to trail FineWeb-Edu and DCLM on MMLU/CORE).
- **Heuristic Bluntness:** Hand-crafted Gopher/C4 rules can disproportionately discard non-standard English dialects and creative writing while missing subtle spam.
- **Residual Privacy & Bias Risks:** Regex PII scrubbing over 4.37B documents cannot guarantee zero leakage, and the ~81% web share inherits internet societal biases.
- **Static & English-Only:** Fixed English snapshot (up to 2023).

# Repro / Resources
- Paper: <https://arxiv.org/abs/2402.00159>
- Official Toolkit (Rust + Python): <https://github.com/allenai/dolma>
- Dataset (Hugging Face): <https://huggingface.co/datasets/allenai/dolma>

---

# Educational Connections

## Undergraduate-Level Concepts
- **Probabilistic Data Structures:** Bloom filters — hash count $k$, bit-array size $m$, and false-positive rate $p \approx (1 - e^{-kn/m})^k$ — applied to billion-document deduplication.
- **Systems Engineering:** Parallel Rust streaming pipelines, decoupled metadata tagging vs. destructive ETL rewrites, and regex performance tradeoffs.

## Postgraduate-Level Concepts
- **Multi-Domain Language Modeling:** Why web-only corpora underperform on specialized domains (code, scientific text) and how domain diversity shapes cross-domain perplexity (Paloma).
- **Open Science & Data Governance:** Dataset provenance, ODC-BY licensing, PII redaction policies, and benchmark decontamination at multi-trillion-token scale.

---

# My Notes
- How this connects to my projects: Dolma's **sidecar-attribute + mixer** pattern is a clean software architecture lesson for any large-scale ML data pipeline — separate *scoring/tagging* from *filtering/sampling* so you never have to reprocess raw data when tweaking thresholds.
- Open questions: How cleanly does Dolma's multi-source mixture combine with FineWeb-Edu / DCLM-style learned quality filters on the Common Crawl slice?
- Possible extensions: Highlight the `Dolma v1 -> FineWeb -> DCLM -> Nemotron-CC` evolution as the core narrative arc of modern LLM data engineering.
