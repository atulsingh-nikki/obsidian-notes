---
title: "Deduplicating Training Data Makes Language Models Better (2022)"
aliases:
  - Lee et al. Deduplication
  - ExactSubstr
  - NearDup
authors:
  - Katherine Lee
  - Daphne Ippolito
  - Andrew Nystrom
  - Chiyuan Zhang
  - Douglas Eck
  - Chris Callison-Burch
  - Nicholas Carlini
year: 2022
venue: "ACL 2022"
doi: "10.48550/arXiv.2107.06499"
arxiv: "https://arxiv.org/abs/2107.06499"
code: "https://github.com/google-research/deduplicate-text-datasets"
citations: 0
dataset:
  - C4
  - RealNews
  - LM1B
  - Wiki-40B
tags:
  - paper
  - deep-learning
  - llm
  - deduplication
  - data-curation
  - memorization
  - pretraining-data
fields:
  - nlp
  - data-centric-ai
  - privacy-security
related:
  - "[[SemDeDup Data-Efficient Learning at Web-Scale through Semantic Deduplication (2023)|SemDeDup]]"
  - "[[The FineWeb Datasets Decanting the Web for the Finest Text Data at Scale (2024)|FineWeb]]"
  - "[[Dolma An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research (2024)|Dolma]]"
predecessors: []
successors:
  - "[[SemDeDup Data-Efficient Learning at Web-Scale through Semantic Deduplication (2023)|SemDeDup]]"
  - "[[The FineWeb Datasets Decanting the Web for the Finest Text Data at Scale (2024)|FineWeb]]"
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
This landmark paper audited four widely used English NLP pretraining corpora (**C4**, **RealNews**, **LM1B**, and **Wiki-40B**) and uncovered pervasive duplication — including a single 61-word English sentence repeated **61,036 times** in C4 and over **4%** train–test overlap inflating standard evaluations.

The authors introduced two scalable deduplication algorithms — **exact substring deduplication via suffix arrays (`ExactSubstr`)** and **document-level near-duplicate detection via MinHash + LSH (`NearDup`)** — and trained 1.5B-parameter Transformer language models on raw vs. deduplicated corpora. Deduplication cuts verbatim memorization emissions by roughly **10×**, requires fewer training steps, cleans up train–test contamination, and matches or improves validation perplexity without ever hurting model quality.

# Key Idea
> Web-scale text corpora are riddled with exact and near duplicates; removing them with suffix arrays and MinHash LSH cuts verbatim memorization by ~10× while improving training efficiency and evaluation hygiene.

# Method
The paper introduces two complementary deduplication stages targeting distinct redundancy patterns:

1. **`ExactSubstr` (Exact Substring Deduplication via Suffix Arrays):**
   - Concatenates the entire tokenized corpus into a single sequence and builds a **suffix array** (implemented in high-performance Rust) so all identical substrings sit contiguously in lexicographic order.
   - Detects and strips any exact repeated substring of length **$\ge 50$ BPE tokens** — catching repeated headers, boilerplate footers, legal disclaimers, and copied paragraphs embedded inside otherwise unique documents.

2. **`NearDup` (Document-Level Near-Duplicate Clustering via MinHash + LSH):**
   - Represents each space-tokenized document as its set of word **5-grams** (shingles).
   - Computes **$k = 9{,}000$ MinHash** signatures per document to estimate the Jaccard similarity $s = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert}$.
   - Uses **Locality-Sensitive Hashing (LSH)** with **$r = 450$ bands** of **$b = 20$ hashes** each ($b \cdot r = 9{,}000$). Two documents become a candidate pair if any band matches identically, with collision probability:

$$
P(\text{match} \mid s) = 1 - \left(1 - s^b\right)^r.
$$

   - With $b = 20, r = 450$, pairs with $s \ge 0.8$ collide with $>99\%$ probability. Candidate pairs are verified at a **$0.8$ edit/Jaccard similarity threshold**, grouped into connected components, and reduced to one representative document per cluster.

# Results
- **Duplication Prevalence Across Corpora:**
  - `NearDup` (% training documents flagged as near-duplicates): **RealNews 13.63%**, **LM1B 4.86%**, **C4 3.04%**, **Wiki-40B 0.39%**.
  - `ExactSubstr` (% tokens in duplicate $\ge 50$-token substrings): **RealNews 19.4%**, **Wiki-40B 2.76%**, **LM1B 0.76%**.
  - **Train–Test Contamination:** Over **4%** of validation/test data in standard datasets overlapped with training splits before deduplication.
- **Downstream LM Impact (1.5B-parameter Transformers):**
  - **~10× less memorization:** Models on raw data emitted verbatim training passages in $>1\%$ of unprompted generations; deduplication reduced verbatim emissions by roughly an order of magnitude.
  - **Equal or better perplexity with less compute:** Deduplication never degraded validation perplexity and achieved up to **~10% perplexity improvement** (e.g., nearly 3 perplexity points better on Wiki-40B XL with `ExactSubstr`) while training on fewer total tokens.

# Why it Mattered
- Turned deduplication from an optional ad-hoc cleanup step into a **mandatory foundational stage** of every modern LLM pretraining pipeline (RefinedWeb, Dolma, FineWeb, DCLM, Nemotron-CC).
- Connected data hygiene directly to **privacy/memorization**, **compute efficiency**, and **benchmark contamination**.

# Architectural Pattern
- **Two-level lexical deduplication:** Pair document-level fuzzy matching (**MinHash LSH** on $n$-grams) with sub-document exact matching (**suffix arrays** over token streams) to catch both whole-page mirrors and embedded boilerplate.

# Connections
- **Contemporaries:** C4 (Raffel et al., 2020), The Pile (Gao et al., 2020), Carlini et al. memorization audits.
- **Influence:** Every major open web dataset since 2022 builds directly on MinHash LSH and/or suffix-array deduplication, later extended to semantic embeddings by [[SemDeDup Data-Efficient Learning at Web-Scale through Semantic Deduplication (2023)|SemDeDup]].

# Implementation Notes
- The released Rust suffix-array implementation (`deduplicate-text-datasets`) scales to hundreds of gigabytes via parallel sorting and memory-mapped I/O, though RAM and disk footprints remain significant.
- Removing exact substrings inside a document can occasionally leave grammatical seams; document-level MinHash avoids mid-sentence cuts but misses partial copy-paste boilerplate.

# Critiques / Limitations
- **Memory & Compute Cost:** Running 9,000-hash MinHash LSH and full-corpus suffix arrays over multi-terabyte crawls requires heavy distributed memory infrastructure.
- **Misses Semantic & Template Duplicates:** Paraphrased text or machine-generated template spam (identical structure with swapped names, dates, or cities) can slip past exact substrings and fixed $0.8$ Jaccard thresholds.
- **Heuristic Threshold Sensitivity:** Hard thresholds (50 tokens, $s = 0.8$) depend on language, tokenizer, and domain; over-aggressive settings can discard valid quotations or structured code patterns.

# Repro / Resources
- Paper: <https://arxiv.org/abs/2107.06499>
- Official Code (Rust + Python): <https://github.com/google-research/deduplicate-text-datasets>
- Audited Datasets: C4, RealNews, LM1B, Wiki-40B

---

# Educational Connections

## Undergraduate-Level Concepts
- **Data Structures & Algorithms:** Suffix arrays, longest common prefix (LCP) arrays, graph connected components (Union-Find), and $n$-gram shingling.
- **Probability & Statistics:** MinHash unbiased estimation of Jaccard similarity and the LSH S-curve $1 - (1 - s^b)^r$.
- **Hashing:** Universal hash families and banding tradeoffs between false positives and false negatives.

## Postgraduate-Level Concepts
- **LLM Memorization & Privacy:** Relationship between example multiplicity in training data and verbatim extraction risk.
- **Evaluation Methodology:** Train–test leakage, contamination auditing, and separating genuine generalization from lookup.

---

# My Notes
- How this connects to my projects: Forms the algorithmic foundation for understanding why "more scraped tokens" does not equal more information.
- Open questions: How do lexical deduplication (Lee et al.) and embedding-based semantic deduplication (SemDeDup) interact when stacked in sequence?
- Possible extensions: Include an interactive LSH S-curve $(b, r)$ visualizer when turning the data-curation papers into a blog post.
