---
title: "DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining (2023)"
aliases:
  - DoReMi
  - Domain Reweighting with Minimax Optimization
authors:
  - Sang Michael Xie
  - Hieu Pham
  - Xuanyi Dong
  - Nan Du
  - Hanxiao Liu
  - Yifeng Lu
  - Percy Liang
  - Quoc V. Le
  - Tengyu Ma
  - Adams Wei Yu
year: 2023
venue: "NeurIPS 2023"
doi: "10.48550/arXiv.2305.10429"
arxiv: "https://arxiv.org/abs/2305.10429"
code: "https://github.com/sangmichaelxie/doremi"
citations: 0
dataset:
  - The Pile (22 domains)
  - GLaM Dataset
tags:
  - paper
  - deep-learning
  - llm
  - data-mixing
  - data-curation
  - group-dro
  - pretraining-data
fields:
  - nlp
  - optimization
  - data-centric-ai
related:
  - "[[Beyond Neural Scaling Laws Beating Power Law Scaling via Data Pruning (2022)|Beyond Neural Scaling Laws]]"
  - "[[Dolma An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research (2024)|Dolma]]"
  - "[[DataComp-LM DCLM In Search of the Next Generation of Training Sets for Language Models (2024)|DCLM]]"
predecessors: []
successors:
  - "[[DataComp-LM DCLM In Search of the Next Generation of Training Sets for Language Models (2024)|DCLM]]"
impact: ⭐⭐⭐⭐⭐
status: "to-read"
---

# Summary
Choosing how much weight to give each pretraining data domain (web text, code, Wikipedia, books, scientific papers) has a massive effect on LLM capabilities, yet teams typically rely on intuition or expensive trial-and-error sweeps tuned on downstream benchmarks.

**DoReMi** (*Domain Reweighting with Minimax Optimization*) automates domain-weight selection **without downstream task supervision**. It trains a tiny reference model and a tiny proxy model (e.g., **280M parameters**) using **Group Distributionally Robust Optimization (Group DRO)** over *excess loss* relative to the reference model, then transfers the resulting static domain weights to a **30× larger target LLM (8B parameters)**. On The Pile (22 domains), DoReMi adds only **~8% extra FLOPs** while accelerating 8B pretraining by **2.6×**, boosting average few-shot downstream accuracy by **+6.5 percentage points**, and lowering validation perplexity across **all 22 domains** — even domains it downweighted.

# Key Idea
> Use Group DRO on a small 280M proxy model to maximize excess loss over a reference model, yielding task-agnostic domain weights that speed up 8B pretraining by 2.6×.

# Method
Given $k$ predefined domains and mixture weights $\alpha \in \Delta_k$ on the probability simplex, DoReMi runs in three stages:

1. **Train Reference Model ($\theta_{\text{ref}}$):** Train a small reference LM (e.g., 280M parameters) under a baseline mixture (uniform or default corpus proportions). This establishes each domain's baseline irreducible entropy.
2. **Group DRO Proxy Optimization:** Train a same-sized proxy model $\theta$ to minimize worst-case **excess loss** (rather than raw cross-entropy, which would blindly overweight high-entropy noisy domains):

$$
\min_{\theta} \max_{\alpha \in \Delta_k} \sum_{i=1}^{k} \alpha_i \left[\ell_{\text{train}, i}(\theta) - \ell_{\text{train}, i}(\theta_{\text{ref}})\right].
$$

   - At each step $t$, compute clipped per-domain excess loss $\lambda_t[j] = \max(\ell_{\theta_{t-1}, j}(x) - \ell_{\text{ref}, j}(x),\, 0)$ so negative values do not destabilize updates.
   - Update domain weights via exponentiated gradient ascent with uniform smoothing $u = \frac{1}{k}\mathbf{1}$ (step size $\eta = 1$, smoothing $c = 10^{-4}$):

$$
\alpha'_t = \alpha_{t-1} \exp(\eta\, \lambda_t),
\qquad
\alpha_t = (1 - c)\frac{\alpha'_t}{\sum_{i=1}^{k} \alpha'_t[i]} + c\, u.
$$

   - Average weights over all proxy training steps to obtain the final mixture $\bar\alpha = \frac{1}{T}\sum_{t=1}^{T} \alpha_t$.
3. **Target LLM Pretraining:** Train the large target model (e.g., 8B parameters) using the fixed weights $\bar\alpha$.

# Results
- **Compute Overhead:** Running both the 280M reference and proxy models costs only **~8% extra FLOPs** relative to the 8B target run.
- **The Pile (22 domains, 280M proxy $\to$ 8B target):**
  - **2.6× speedup:** Matches the baseline mixture's 8B downstream accuracy in **2.6× fewer training steps**.
  - **+6.5 percentage points** higher average few-shot downstream accuracy (TriviaQA, Natural Questions, WebQuestions, LAMBADA, etc.).
  - **Universal perplexity gains:** Improves held-out validation perplexity on **every single one of the 22 domains**, including domains whose weights DoReMi reduced.
- **GLaM Dataset:** Task-agnostic DoReMi weights match weights tuned directly on downstream evaluations and deliver up to **4× average speedup** over the baseline mixture.
- **Proxy Scale Transfer:** Tested 70M, 150M, 280M, and 1B proxies; 280M–1B proxy weights transfer reliably to 8B targets.

# Why it Mattered
- Showed that **data mixture optimization is a principled optimization problem**, not just heuristic engineering — and that optimal domain proportions transfer across an order-of-magnitude jump in model scale (280M $\to$ 8B).
- Highlighted why **excess loss** (learnable headroom above a reference model) beats raw loss (which conflates learnability with irreducible noise).

# Architectural Pattern
- **Small-proxy-to-large-target data optimization:** Solve a minimax/DRO problem cheaply at proxy scale ($<10\%$ of total FLOPs) to pick data hyperparameters before committing to the full pretraining run.
- **Reference-model baseline subtraction:** Separate *learnable signal* from *irreducible domain entropy* using $\ell(\theta) - \ell(\theta_{\text{ref}})$.

# Connections
- **Contemporaries:** Chinchilla / data-constrained scaling laws (Hoffmann et al., 2022; Muennighoff et al., 2023), [[Beyond Neural Scaling Laws Beating Power Law Scaling via Data Pruning (2022)|Beyond Neural Scaling Laws]].
- **Influence:** Spawned follow-ups in automated data mixing (RegMix, Data Mixing Laws, online dynamic reweighting) and informed mixture design in open corpora like Dolma and DCLM.

# Implementation Notes
- Clipping excess loss at $0$ and mixing in a small uniform floor ($c = 10^{-4}$ or $10^{-3}$) are essential to prevent any single domain weight from collapsing to zero during training.
- Reference and proxy models must share the same tokenizer and architecture family so per-token excess losses are directly comparable.

# Critiques / Limitations
- **Requires Predefined Domain Partitions:** Performance depends on how the corpus is carved into discrete domains ($1 \dots k$); unstructured web crawls require an upstream topic/domain classifier first.
- **Reference-Model Sensitivity:** Because excess loss is defined relative to $\theta_{\text{ref}}$, changes to the initial reference mixture or training recipe shift the resulting $\bar\alpha$.
- **Static Final Mixture:** Step 3 freezes the time-averaged weights $\bar\alpha$ rather than adapting domain proportions dynamically across long-horizon pretraining phases.
- **Very Large Scale Gaps:** Transfer beyond ~30× parameter scaling or across extreme over-training horizons remains less certain.

# Repro / Resources
- Paper: <https://arxiv.org/abs/2305.10429>
- Official Code: <https://github.com/sangmichaelxie/doremi>
- Datasets Evaluated: The Pile (22 domains), GLaM corpus

---

# Educational Connections

## Undergraduate-Level Concepts
- **Probability & Statistics:** Probability simplex $\Delta_k$, cross-entropy loss, and entropy decomposition (irreducible noise vs. excess risk).
- **Optimization Basics:** Saddle-point / minimax optimization and exponentiated gradient ascent (multiplicative weights / mirror ascent on the simplex).

## Postgraduate-Level Concepts
- **Robust Optimization:** Group Distributionally Robust Optimization (Group DRO) for worst-group risk minimization.
- **Scaling Laws & Transfer:** Proxy-to-target invariance of optimal data mixtures across model scales.

---

# My Notes
- How this connects to my projects: Captures the "mixing / weighting" stage of the deep learning data pipeline — after data is collected, cleaned, and deduplicated, deciding *how much* of each source to sample is just as impactful as filtering.
- Open questions: How does DoReMi compare to simpler regression-based mixture predictors (like RegMix) when domains are fine-grained topic clusters on Common Crawl?
- Possible extensions: Map DoReMi alongside FineWeb and DCLM to show the full sequence from raw scrape $\to$ clean pool $\to$ optimal mixture.
