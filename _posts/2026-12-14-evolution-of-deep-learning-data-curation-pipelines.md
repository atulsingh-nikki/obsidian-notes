---
layout: post
title: "From Boltzmann Machines to Video Factories: How Deep Learning Data Curation Evolved into Models Training Models"
description: "A 41-year history of data curation pipelines across Text, Image, Audio, Multimodal, and Video deep learning (1985–2026) — tracing the leap from hand-crafted lab datasets (Boltzmann Machines, RBMs, MNIST) to 2026's agentic, generative, and physics-simulated data factories."
tags: [deep-learning, data-curation, computer-vision, llm, video-generation, audio, multimodal, interactive]
---

For the first three decades of neural network research, **data curation was a manual clerical prelude to the "real" science of architectures and optimizers**. If you wanted to train a Boltzmann Machine in 1985 or a Restricted Boltzmann Machine (RBM) in 2006, you wrote a synthetic bit-vector generator or downloaded 60,000 hand-centered $28\times 28$ digits from MNIST. The dataset was static, tiny, and completely human-made.

Fast-forward to **2026**. To pretrain a frontier language model, speech synthesizer, vision-language agent, or video world model, researchers now run **orchestrated multi-model and agentic data factories** — pipelines where **10+ specialized neural networks** (neural HTML extractors, dedicated filtering networks, quality-suitability scorers, optical-flow estimators, speaker diarizers, OCR detectors, rubric LLMs, autonomous curation agents, generative rephrasers, and physics simulators) are trained and orchestrated **for one sole purpose: manufacturing the training set for the target model**.

This post traces that four-decade evolution (1985–2026) strictly through the lens of **data curation** across **Text, Image, Audio, Multimodal, and Video** — showing how pipelines grew from zero models to autonomous fleets of purpose-built curator models.

## Interactive timeline: 41 years of data curation (1985–2026)

Filter by **modality** or **era**, and click any milestone bubble to inspect its raw-to-curated funnel, which **curator models** ran inside its pipeline, and the paradigm shift it introduced. Bubble size scales roughly with raw-pool log magnitude; vertical height tracks the number and sophistication of specialist models embedded inside the data pipeline itself.

<link rel="stylesheet" href="{{ '/assets/css/data-evolution-lab.css' | relative_url }}">
<div id="evo-lab" class="evo-lab">
  <div class="evo-lab__filters">
    <div class="evo-lab__group" role="group" aria-label="Filter by modality">
      <span class="evo-lab__group-label">Modality:</span>
      <button type="button" class="evo-lab__pill" data-evo-modality="All" aria-pressed="true">All</button>
      <button type="button" class="evo-lab__pill" data-evo-modality="Text" aria-pressed="false"><span class="evo-lab__dot" style="background:#2c7be5"></span>Text</button>
      <button type="button" class="evo-lab__pill" data-evo-modality="Image" aria-pressed="false"><span class="evo-lab__dot" style="background:#0b8a8f"></span>Image</button>
      <button type="button" class="evo-lab__pill" data-evo-modality="Audio" aria-pressed="false"><span class="evo-lab__dot" style="background:#7b68ee"></span>Audio</button>
      <button type="button" class="evo-lab__pill" data-evo-modality="Multimodal" aria-pressed="false"><span class="evo-lab__dot" style="background:#e07a2f"></span>Multimodal</button>
      <button type="button" class="evo-lab__pill" data-evo-modality="Video" aria-pressed="false"><span class="evo-lab__dot" style="background:#d94b7a"></span>Video</button>
    </div>
    <div class="evo-lab__group" role="group" aria-label="Filter by era">
      <span class="evo-lab__group-label">Era:</span>
      <button type="button" class="evo-lab__pill" data-evo-era="0" aria-pressed="true">All</button>
      <button type="button" class="evo-lab__pill" data-evo-era="1" aria-pressed="false">Era 1</button>
      <button type="button" class="evo-lab__pill" data-evo-era="2" aria-pressed="false">Era 2</button>
      <button type="button" class="evo-lab__pill" data-evo-era="3" aria-pressed="false">Era 3</button>
      <button type="button" class="evo-lab__pill" data-evo-era="4" aria-pressed="false">Era 4</button>
      <button type="button" class="evo-lab__pill" data-evo-era="5" aria-pressed="false">Era 5</button>
      <button type="button" class="evo-lab__pill" data-evo-era="6" aria-pressed="false">Era 6</button>
    </div>
  </div>

  <div class="evo-lab__canvas-wrap">
    <canvas class="evo-lab__canvas" width="660" height="330" aria-label="Timeline chart showing specialist models in data curation pipelines from 1985 to 2026"></canvas>
    <p class="evo-lab__hint">
      <span>Click any bubble to inspect its pipeline</span>
      <span>Time axis expands after 2018 to show the modern curation boom</span>
    </p>
  </div>

  <div class="evo-lab__card" aria-live="polite">
    <div class="evo-lab__card-head">
      <h3 class="evo-lab__card-title">Loading milestone...</h3>
      <div class="evo-lab__badges"></div>
    </div>
    <dl class="evo-lab__readout">
      <dt>Raw → Curated Funnel</dt>
      <dd></dd>
      <dt>Models Used Solely for Curation</dt>
      <dd></dd>
      <dt>Curation Paradigm Shift</dt>
      <dd></dd>
    </dl>
  </div>
  <noscript>JavaScript is required for the interactive timeline explorer. The full era-by-era history and comparison tables remain available below.</noscript>
</div>
<script type="module" src="{{ '/assets/js/data-evolution-lab.js' | relative_url }}"></script>

## The six eras of deep learning data curation

Across every modality — text, images, audio, and video — data curation evolved through six distinct architectural regimes:

```mermaid
flowchart LR
    E1["Era 1 (1985–2008)<br/>Manual Lab Worlds<br/>0 curator models<br/>Boltzmann · MNIST · TIMIT"] --> E2["Era 2 (2009–2018)<br/>Crowdsourced Ontologies<br/>0–1 aligners<br/>ImageNet · LibriSpeech · Kinetics"]
    E2 --> E3["Era 3 (2019–2022)<br/>Web Heuristics & Early Filters<br/>1–3 off-the-shelf models<br/>C4 · Lee Dedup · LAION-5B · Whisper"]
    E3 --> E4["Era 4 (2023–2024)<br/>Dedicated Curator Models<br/>Purpose-trained filters & proxies<br/>DFN · DoReMi · FineWeb · SAM · Emilia"]
    E4 --> E5["Era 5 (2024–2025)<br/>Multi-Model Data Factories<br/>6–10 chained & generative models<br/>Recap-1B · Nemotron-CC · Koala · Wan2.1"]
    E5 --> E6["Era 6 (Late 2025–2026)<br/>Agentic, Neural-Extract & Physics<br/>10+ autonomous & simulated engines<br/>GC-Cascade · FineWeb2 · VidUEU · EchoWM"]
```

Notice the inversion that happens between Era 3 and Era 4: early web pipelines borrowed whatever existing model happened to be lying around (like off-the-shelf CLIP in LAION-5B). Modern pipelines **train dedicated models whose sole downstream job is scoring, balancing, pruning, or rewriting training examples**.

---

## Era 1 (1985–2008): Hand-crafted toy worlds & studio scans

In the earliest era of neural networks, researchers eliminated data noise **before the dataset even existed**, by constructing tiny, controlled laboratory worlds:

- **Synthetic logic & constraint worlds (Boltzmann Machines, 1985):** In Ackley, Hinton, and Sejnowski's foundational Boltzmann Machine paper (*Cognitive Science*, 1985), "training data" consisted of tiny synthetic binary probability distributions — the 4-2-4 encoder problem and the 3-bit shifter task. There was no raw pool, no scraping, and no filtering; researchers hand-wrote the exact bit vectors in code.
- **Controlled studio capture (TIMIT, 1993):** Early speech neural networks trained on **TIMIT** — 630 speakers recorded in quiet acoustic booths reading 10 scripted sentences (~5.4 hours total), with human phoneticians hand-marking every phoneme boundary. Instead of cleaning noisy audio later, noise was physically kept outside the studio door.
- **Expert linguistic annotation (Penn Treebank, 1993):** Early statistical and neural language models relied on ~1 million Wall Street Journal words painstakingly hand-tagged and parsed by trained linguists.
- **Centered lab digits & tiny images (MNIST 1998, RBMs 2006, CIFAR-10 2009):** When Hinton, Osindero, and Teh sparked the 2006 Deep Belief Network / RBM resurgence, their flagship vision benchmark was **MNIST** — 60,000 training digits extracted from NIST census forms, size-normalized into a $20\times 20$ box, and centered by center-of-mass inside a $28\times 28$ grayscale canvas. Three years later, Krizhevsky built **CIFAR-10/100** by paying students to manually filter and label 60,000 tiny $32\times 32$ photographs out of the 80 Million Tiny Images scrape.

**Curation recipe of Era 1:** `Human creation or studio capture -> deterministic normalization -> fixed benchmark tensor`. Zero models touched the data.

---

## Era 2 (2009–2018): Crowdsourced ontologies, social proxies & the first model aligners

As GPUs arrived, 60,000-example lab datasets became too small to prevent deep networks from memorizing them. Researchers turned to the open internet — but still relied overwhelmingly on **human crowdsourcing** to turn noisy web scrapes into clean labels:

- **Vision — Ontology + Crowdsourcing (ImageNet 2009, MS COCO 2014):** Deng et al. (CVPR 2009) transformed computer vision by marrying a linguistic taxonomy (**WordNet** synsets) with web image search and **Amazon Mechanical Turk (AMT)** human consensus verification, scaling labeled vision from $6\times 10^4$ to **14.2 million images across 21,841 classes**. MS COCO (2014) pushed human curation further with multi-stage crowdsourced category spotting, instance polygons, and 5 human-written captions per image.
- **Video & Environmental Audio — YouTube + Human Verification (AudioSet & Kinetics, 2017):** Google and DeepMind ported ImageNet's ontology-plus-crowdsourcing blueprint to time-series media: querying YouTube by action/sound keywords, slicing 10-second segments, and paying human raters to verify **2 million AudioSet clips** (632 audio classes) and **300K–650K Kinetics action clips**.
- **Audio — The First Quiet Arrival of Model-Assisted Curation (LibriSpeech, 2015):** Panayotov et al. (ICASSP 2015) built **LibriSpeech** (1,000 hours of read English from public-domain LibriVox audiobooks) using a crucial early trick: an existing **Kaldi HMM-GMM acoustic model** ran **forced alignment** to match multi-hour audiobook recordings to book text, automatically slice utterances, and sort speakers into `clean` vs. `other` splits by word-error rate! Long before LLMs or CLIP, speech researchers were already using one model to curate training data for the next.
- **Text — Free Human Curation via Social Proxies (WebText, 2019):** For GPT-2, OpenAI realized nobody could crowdsource-label 40 GB of prose. Instead, **WebText** scraped every outbound URL posted on Reddit that received **$\ge 3$ karma** — repurposing millions of Reddit users' upvotes as a free, crowd-sourced quality filter.

**Curation recipe of Era 2:** `Search queries or social proxies -> bulk download -> human crowdsourcing (or early forced alignment)`. Scale jumped from $10^4$ to $10^7$, but human labor remained the bottleneck.

---

## Era 3 (2019–2022): Heuristic web plumbing, lexical deduplication & off-the-shelf neural filters

Once foundation models needed **billions of images, hundreds of billions of tokens, and hundreds of thousands of hours of audio**, human crowdsourcing collapsed completely. Between 2019 and 2022, researchers built massive automated **web-plumbing pipelines** — and began plugging pre-trained neural networks into the data funnel as semantic gatekeepers:

- **Text — Deterministic Rules & Deduplication Science (C4 2020, The Pile 2020, Lee et al. 2022):**
  - Raffel et al. (T5) turned raw Common Crawl into **C4** (750 GB) using purely deterministic rules: keep English (`langdetect`), drop lines without terminal punctuation, strip JavaScript/cookie warnings, remove pages with bad words, and deduplicate 3-sentence spans.
  - Gao et al. (**The Pile**, 2020) shifted focus from cleaning one web crawl to hand-mixing **22 diverse domains** (PubMed, arXiv, GitHub, Books3, StackExchange, Common Crawl).
  - **Lee et al. (ACL 2022)** audited C4, RealNews, LM1B, and Wiki-40B and uncovered massive duplication (including one 61-word sentence repeated **61,036 times** in C4 and $>4\%$ train–test contamination). Introducing Rust suffix arrays (**`ExactSubstr`**, $\ge 50$ tokens) and 9,000-hash **MinHash LSH (`NearDup`)**, they proved deduplication cuts verbatim memorization **~10×** and accelerates training — turning lexical deduplication into a permanent fixture of every LLM pipeline.
- **Multimodal — The First Billion-Scale Neural Filter (LAION-5B, 2022):**
  - Schuhmann et al. parsed 50B+ Common Crawl WAT image–alt-text pairs and used **pre-trained OpenAI CLIP ViT-B/32** (cosine $\ge 0.28$ for English) and **mCLIP** ($\ge 0.26$ multilingual) to carve out **5.85B aligned pairs** — layering auxiliary neural **aesthetic predictors**, **watermark detectors**, and **NSFW classifiers** on top. For the first time, an open billion-scale dataset was filtered primarily by *another deep neural network*.
- **Audio — Iterative Self-Filtering at Web Scale (Whisper, 2022):**
  - Radford et al. scaled web audio to **680,000 hours** by combining anti-machine-ASR heuristics (dropping all-caps or unpunctuated transcripts), an **audio-vs.-text language-ID cross-checker**, and **iterative self-filtering**: training an initial Whisper checkpoint, ranking data sources by high word-error rate (WER), and purging broken or misaligned sources before training the final model.
- **Video — Early Weak-Supervision Web Pools (HowTo100M 2019, WebVid-10M 2021):**
  - Video lagged text and images: **HowTo100M** paired 136M narrated clips with noisy YouTube ASR transcripts, while **WebVid-10M** scraped watermarked stock-footage previews with brief alt-text.

**Curation recipe of Era 3:** `Web crawl -> deterministic heuristics -> lexical dedup -> off-the-shelf model filter (CLIP / langid / early Whisper)`.

---

## Era 4 (2023–2024): The turning point — models trained *solely* to curate data

Between 2022 and 2024, two discoveries transformed data curation from ad-hoc plumbing into a first-class machine learning discipline:

1. **Theoretical justification:** **Sorscher et al. (NeurIPS 2022 Outstanding Paper)** proved via statistical mechanics that replacing i.i.d. random sampling with a strong pruning metric bends test error from slow **power-law decay** down to **exponential decay** — keeping easy examples when data is scarce, and hard non-prototypical examples when raw data is abundant.
2. **Controlled data testbeds:** **DataComp (NeurIPS 2023)** for vision-language (`CommonPool-12.8B`) and **DataComp-LM / DCLM (NeurIPS 2024)** for LLMs (`240T` pool) froze model architecture, optimizer, and compute budgets so researchers competed *exclusively* on data curation — proving that smart curation beats 10× raw scale.

Once curation became an explicit ML optimization problem, researchers realized off-the-shelf filters were suboptimal — and started **training dedicated neural networks whose only job is data curation**:

### 1. Purpose-Built Filtering Networks (DFN, FineWeb-Edu, DCLM)
- **Data Filtering Networks — DFN (Fang et al., ICLR 2024):** Formally studied neural networks trained *specifically* to filter raw web pools — and uncovered a striking law: **a model's quality as a data filter is decoupled from its downstream benchmark accuracy**. Adding noisy web data to a filter can raise its own ImageNet accuracy while *degrading* the dataset it curates. A lightweight **ViT-B/32 DFN** trained strictly on clean seed data (`HQITP-350M`, weight-ensembled with COCO/Flickr/ImageNet) filtered 43B raw pairs down to **DFN-5B**, propelling ViT-H/14-378 to **84.4%** ImageNet zero-shot.
- **FineWeb-Edu (Penedo et al., NeurIPS 2024):** After carefully ablating 96 Common Crawl snapshots (WARC `Trafilatura` extraction, per-dump MinHash dedup, custom line heuristics $\to$ 15T tokens), Hugging Face prompted **`Llama-3-70B-Instruct`** to grade ~500K pages on a 0–5 educational rubric, then distilled those judgments into a dedicated 100M **`Snowflake-arctic-embed-m` regression classifier** trained solely to filter all 15T tokens down to **1.3T educational tokens** — reaching C4/Dolma MMLU baselines in **~10× fewer tokens**.
- **DCLM-Baseline (Li et al., NeurIPS 2024):** Starting from 240T raw tokens (`Resiliparse` + 13-gram Bloom-filter fuzzy dedup `BFF`), DCLM trained a dedicated binary **`fastText` quality filter** on positive examples from `OpenHermes 2.5` + `Reddit ELI5`, retaining just the **top 1.4% (3.8T tokens)** — beating prior open-data SOTA by **+6.6 MMLU** with ~40% less compute.

### 2. Dedicated Proxy Models Trained Solely to Optimize Data Mixtures (DoReMi)
- **DoReMi (Xie et al., NeurIPS 2023):** Rather than guessing domain proportions across The Pile's 22 domains, DoReMi trains **two small 280M language models** (a reference LM and a Group-DRO proxy LM maximizing excess loss $\ell(\theta) - \ell(\theta_{\mathrm{ref}})$) *solely* to output static domain weights $\bar\alpha$ for a 30× larger **8B target LLM**. Spending ~8% extra FLOPs on the proxy curators yields a **2.6× training speedup** and **+6.5 pp** downstream accuracy across all 22 domains.

### 3. Embedding-Space Dedup & Geometric Concept Balancing
- **SemDeDup (Abbas et al., 2023):** Used pre-trained CLIP / OPT-125M embeddings + $k$-means partitioning ($O(N^2) \to O(N^2/k)$) to catch *semantic* duplicates invisible to string/pixel hashes — pruning **50% of LAION-440M** for a **2× training speedup** at $<1\%$ overhead.
- **DINOv2 (`LVD-142M`, 2023) & Vo et al. (TMLR 2024):** Meta FAIR cleaned 1.2B raw web images with dedicated **SSCD copy-detection models** (scrubbing benchmark leakage) and balanced visual concepts first via 25-seed retrieval (`LVD-142M`) and then fully automatically via **4-level hierarchical $k$-means with centroid resampling (`4r`)** across vision, satellite imagery, and LLM text.
- **MetaCLIP (Xu et al., ICLR 2024):** Showed the complementary teacher-free path: balancing raw web captions against a 500k WordNet/Wikipedia vocabulary via frequency caps ($t = 20\text{k} / 170\text{k}$) beats OpenAI's WIT-400M without any neural filter.

### 4. Model-in-the-Loop Data Engines (SAM & SAM 2)
- **SAM (`SA-1B`, 2023) & SAM 2 (`SA-V`, 2024):** Instead of curating data *before* training, Meta co-trained the model and dataset in a closed loop: human annotators corrected SAM's live masks, SAM retrained 6 times, and in Stage 3 SAM autonomously labeled **1.1B masks** across 11M images. In **SAM 2**, putting the video mask propagator inside the annotation loop cut human effort from 37.8 s/frame to **4.5 s/frame (8.4× faster)**, producing **50.9K videos and 35.5M masks**.

### 5. Multi-Model Audio Curation Factories (`Emilia-Pipe`, 2024)
- **Emilia (He et al., 2024):** Studio speech datasets were too small and uniform for expressive speech generation, while raw internet podcasts contain background music, overlapping speakers, and mic noise. **Emilia-Pipe** chained **five specialist neural models** — audio standardization, **source separation** (stripping music/noise), **speaker diarization** (splitting overlapping speakers), **Voice Activity Detection (VAD)**, **DNSMOS** (a neural network trained specifically to predict perceptual speech quality!), and **WhisperX ASR** — transforming noisy in-the-wild recordings into **101,000+ hours** of clean, 6-language speech-generation data.

---

## Era 5 (2024–2025): Multi-model data factories & generative data rewriting

In the latest era, curator models have crossed two final boundaries:
1. **Models no longer merely accept or reject raw data — they actively rewrite, enrich, and synthesize the dataset itself.**
2. **Video pretraining pipelines orchestrate 8–10+ distinct specialist models in concert, tightening selectivity dynamically across multi-stage curricula.**

### Generative data rewriting (Images & Text)
- **DALL-E 3 (OpenAI, 2023) & Recap-DataComp-1B (Li et al., ICML 2025):** Diagnosed that sparse web alt-text (~10 words) sabotages text-to-image alignment. OpenAI trained a bespoke descriptive captioner and replaced **95%** of raw captions with dense synthetic paragraphs (+ GPT-4 inference prompt upsampling). **Recap-DataComp-1B** open-sourced this recipe at billion scale — fine-tuning **`LLaVA-1.5-LLaMA-3-8B`** to recaption **1.3B images** (expanding average length 4.8× from 10.2 to 49.4 words) and proving that generative DiTs thrive at 90–100% synthetic captions while discriminative CLIP models need a hybrid mix with original entity-rich alt-text.
- **Nemotron-CC (Su et al., ACL 2025):** Aggressive single-classifier filtering (`FineWeb-Edu`, `DCLM`) throws away ~90–98% of Common Crawl, hitting a unique-token wall on 15T-token runs. NVIDIA replaced single-model cutoffs with an **ensemble of 3 complementary quality classifiers** (FastText + Mixtral Edu + Nemotron-4 Edu), stratified documents into **20 quality buckets**, and ran **`Mistral-NeMo-12B-Instruct`** to synthetically rephrase both noisy low-quality pages and top-tier educational passages across 5 prompt styles (Wikipedia, Diverse Q&A, Distill, Extract Knowledge, Knowledge List) — producing **6.3T tokens** (4.4T globally deduped real + **1.9T synthetic**), with **4× more unique real tokens** than DCLM and **+5.0 MMLU** over Llama 3.1 8B at 15T scale.

### Orchestrated video data factories (2024–2025)
Video is the ultimate stress test of data curation because every clip must be simultaneously clean in **pixels, temporal boundaries, motion dynamics, identity coherence, and dense multi-sentence captions**. Look at the sheer proliferation of dedicated curator models across recent video papers:

- **InternVid (ICLR 2024) $\to$ Panda-70M (CVPR 2024):** InternVid paired `BLIP-2` + `Tag2Text` + `Vicuna` synthesis with `UMT-SIM` alignment filtering (proving 10M curated clips beat 200M raw clips by +5% K400!). Panda-70M escalated to **8 cross-modality teacher captioners**, a **human-trained UMT hard-negative selector** (100K preferences), a distilled **Vicuna-7B student captioner**, and `ImageBind` boundary stitching across 70.8M clips.
- **MiraData (NeurIPS 2024) & OpenVid-1M (ICLR 2025):** MiraData combined **4-model consensus clip stitching** (`Qwen-VL` + `LLaVA` + `ImageBind` + `DINOv2`) with multi-quantile **RAFT** optical flow and 318-word `GPT-4V` structured captions (72.1s avg uncut takes). OpenVid-1M intersected top-20% LAION aesthetics, mid-band CLIP temporal similarity, mid-band **UniMatch** flow, **DOVER-Technical** clarity, and **LLaVA-34B** dense recaptions.
- **Koala-36M (CVPR 2025):** Starting from Panda-70M's *exact same raw videos*, Kling AI replaced PySceneDetect with a trained **Color-Struct SVM** (77.4% vs. 45.7% accuracy), trained a **multi-branch Training Suitability Assessment (`TSA` / `VTSS`) neural network** (`3D Swin` + `ConvNeXt` + sub-metrics) *solely* to score video training suitability, generated 202-word structured vLLM captions, and injected Clarity/Aesthetic/Motion scores into the DiT via AdaLN — jumping VBench total score from `0.6493` to **`0.7460`**.
- **Movie Gen (Meta, 2024) & Wan / Wan2.1 (Alibaba, 2025):** Full industrial video factories orchestrating ~10 specialist models: perceptual/copy-detection deduplication, video OCR, border/watermark/blur/VFX classifiers, **100-cluster human-trained expert visual scorers** (Wan) or **$k$-means $1/\sqrt{N}$ concept balancers** (Movie Gen), **6-tier RAFT optical-flow stratification** (Wan: down-sampling `T3 Static` & `T4 Camera-only` while banning `T5–T6`), **16-class camera-motion classifiers** (Movie Gen), **tool-grounded dense MLLM captioners** fed OCR + Grounding DINO counts (Wan), progressive 256p $\to$ 480p $\to$ 720p/1080p curricula, and **SigLIP** first-frame/segment temporal-coherence filters for I2V post-training! (See our deep dive in [Inside Wan (2025)'s Video Data Curation Pipeline]({{ site.baseurl }}{% link _posts/2026-12-14-wan-2025-video-data-curation-pipeline.md %}).)
- **V-JEPA 2 (Meta FAIR, 2025):** Proved caption-free video SSL needs a model-driven data factory too — running frozen **DINOv2** over **316M PySceneDetect YouTube scenes**, clustering into **1.5M clusters**, keeping **~210K clusters (115M scenes)** anchored to 4 action benchmarks, and training on >1M hours (`VideoMix22M`) with an $8\times$-cheaper progressive resolution/length cooldown.

---

## Era 6 (Late 2025–2026): Neural HTML extraction, agentic curation & physics-simulated world data

If 2024–2025 turned data pipelines into multi-model factories, **2026 pushed four remaining heuristic bastions fully into learned, agentic, and simulation-driven curation**:

### 1. Even HTML extraction & per-document cleaning become learned models (LLMs)
- **Generative Curation / `GC-Cascade` ([arXiv:2612.02061](https://arxiv.org/abs/2612.02061), Dec 2026):** For six years (C4 $\to$ RefinedWeb $\to$ FineWeb $\to$ DCLM), teams still relied on deterministic HTML parsers (`Trafilatura`, `Resiliparse`) and hand-written heuristic rules to strip raw web pages. `GC-LLM` / `GC-Cascade` replaces heuristic extraction directly with an **LLM-specified raw-HTML-to-clean-text curator** distilled into a fast multi-stage model cascade — producing the **17.1T-token `Atlantic-CC`** corpus at higher density than rule-based pipelines.
- **Structured Synthesis & Per-Example Orchestration (`FinePhrase` [arXiv:2604.13977](https://arxiv.org/abs/2604.13977), `Synthetic Megadocs` [arXiv:2603.18534](https://arxiv.org/abs/2603.18534), `DataOrchestra`, 2026):** Rather than applying one uniform rewrite prompt to an entire crawl, 2026 pipelines systematically structure web documents into high-density tables, math problems, and FAQs (`FinePhrase`, **486B tokens**, COLM 2026), stitch synthetic rephrases with reasoning rationales into long-context **megadocs**, and route each individual document through adaptive per-example cleaning/rewriting recipes (`DataOrchestra`).

### 2. Breaking the English & static-mixture ceilings (Multilingual & Mid-Training)
- **FineWeb2 ([arXiv:2506.20920](https://arxiv.org/abs/2506.20920)):** Extended FineWeb's principled curation past English to **1,000+ languages** (~20 TB / 5B documents from ~100 Common Crawl snapshots) using **`GlotLID`** script/language identification, language-adaptive filter thresholds calibrated against localized Wikipedia baselines, and **deduplication rehydration** (re-weighting documents by duplicate multiplicity + quality rather than throwing away frequency signals).
- **OLMo 2 / OLMo 3 & Dolma 3 / Dolmino / Longmino ([arXiv:2501.00656](https://arxiv.org/abs/2501.00656), [arXiv:2512.13961](https://arxiv.org/abs/2512.13961)):** Elevated **mid-training and annealing data curation** to a first-class pipeline stage — scaling Dolma 3 past 9T tokens with systematic per-source feedback loops and dedicated `Dolmino` / `Longmino` mixes tailored for long-context reasoning, coding, and tool/function calling.
- **FineVision ([arXiv:2510.17269](https://arxiv.org/abs/2510.17269)):** Unified **200+ disparate public VLM sources** into **24M samples (17M images, 89M conversational turns)** — explicitly incorporating **agentic and GUI execution trajectories**, automated schema harmonization, human-in-the-loop auditing, and strict **decontamination against 66 public benchmarks**.

### 3. Autonomous agentic curation & audio-visual scoring (Video & Audio)
- **Agentic Video Curation (`VidUEU-Agent`, `Ditto-1M` CVPR 2026):** Instead of fixed hand-wired DAGs, 2026 video-understanding and video-editing pipelines deploy **multi-stage autonomous VLM/LLM agents** that perform global scene perception, mine keyframes, route metadata, generate synthetic instruction-based video edits (**1M samples in `Ditto-1M`**), and iteratively rebalance dataset distributions.
- **Audio-Visual & Open Mega-Video Curation (`LAION-BVD`, `AVVA`, 2026):** Open multimodal pretraining scaled to tens of millions of raw video hours combining synchronized video, audio, and synthetic captioning (`LAION-BVD`), while `AVVA` extended LLM-based quality curation directly to **joint audio-visual alignment**.

### 4. Physics-simulated synthetic video for world models
- **V-JEPA 2.1 ([arXiv:2603.14482](https://arxiv.org/abs/2603.14482), Mar 2026) & `EchoWM` Unreal Engine Pipeline ([arXiv:2609.03557](https://arxiv.org/abs/2609.03557), Sep 2026):** Even the cleanest filtered YouTube video lacks exact ground-truth actions, multi-view camera poses, and guaranteed physical causality. While **V-JEPA 2.1** scaled unified dense image–video SSL to 2B parameters (ViT-G), **EchoWM** built a two-stage **Unreal Engine synthetic video production pipeline** — simulating physically valid interactive trajectories in real time and rendering thousands of hours of temporally aligned, multi-view 1080p/720p action-conditioned video via Movie Render Queue. In 2026, **3D game engines officially joined neural networks as pretraining data factories**.

---

## Seven archetypes of models trained *solely* to curate data

Zooming out across Text, Image, Audio, Multimodal, and Video, modern curator systems fall into **seven recurring archetypes**:

| Curator Archetype | Sole Job in the Pipeline | Concrete Examples Across Modalities |
| --- | --- | --- |
| **1. Dedicated Quality / Alignment Filter** | Score raw web items and keep only high-signal subsets | **DFN** ViT-B/32 (Images), **FineWeb-Edu** `arctic-embed-m` & **DCLM** `fastText` (Text), **DNSMOS** (Audio), **AVVA** (Audio-Visual), **Koala VTSS** `3D Swin+ConvNeXt` & **Wan** 100-cluster expert scorer (Video) |
| **2. Structural & Physical Signal Extractor** | Slice boundaries, strip artifacts, measure motion/clarity/speakers | **Color-Struct SVM** & **RAFT / UniMatch** flow & **DOVER** & **16-class Camera Classifier** (Video), **Video/Cloud OCR** & **Grounding DINO** (Image/Video), **Diarization + VAD + Source Separation** in `Emilia-Pipe` (Audio), **`GlotLID`** (1,000+ languages) |
| **3. Embedding Dedup & Geometry Balancer** | Remove near/semantic duplicates and flatten Zipfian head dominance | **SSCD** copy-detector (`DINOv2`, `Movie Gen`), **SemDeDup** CLIP/OPT embeddings, **Vo et al.** 4-level hierarchical $k$-means, **V-JEPA 2 / 2.1** DINOv2 1.5M-cluster curation |
| **4. Proxy Mixture Optimizer** | Solve optimal domain sampling weights before large-scale runs | **DoReMi** 280M reference + Group-DRO proxy LMs, **OLMo 3** per-source mid-training feedback loops (Text) |
| **5. Model-in-the-Loop Annotator** | Co-evolve with humans to label masks or select winning annotations | **SAM** (`SA-1B`, 1.1B masks) & **SAM 2** (`SA-V`, 8.4× video speedup), **Panda-70M** human-trained UMT selector, **FineVision** HITL GUI/VLM auditing |
| **6. Generative Data Transformer & Neural Extractor** | Extract raw HTML, rewrite, recaption, or structure data into denser views | **`GC-Cascade`** neural HTML extraction (17.1T `Atlantic-CC`), **`FinePhrase`** (486B structured text), **Nemotron-CC** `Mistral-NeMo-12B` (1.9T synthetic), **DALL-E 3** & **Recap-DataComp-1B** (Images), **LLaMa3-Video** & **Wan** MLLM (Video) |
| **7. Autonomous Curation Agents & Physics Simulators** | Dynamically route per-example curation or render action-aligned 3D video | **`DataOrchestra`** (Text), **`VidUEU-Agent`** & **`Ditto-1M`** (Agentic Video), **`EchoWM`** Unreal Engine physics-rendered multi-view video (World Models) |

---

## What converged across every modality — and what remains hard

Despite wildly different raw formats (HTML WARC archives, JPEG alt-text, noisy podcasts, 30-FPS YouTube streams, and Unreal Engine scenes), frontier data pipelines in **2026** converged on the **same six architectural laws**:

1. **Funnel compute from cheap to expensive:** Run deterministic rules, copy-detection dedup, and lightweight artifact/OCR/duration checks first (~50% drop) before invoking optical flow, neural quality scorers, or 8B–70B VLM captioners.
2. **Quality filtering is not downstream accuracy:** As DFN proved for vision and FineWeb-Edu/DCLM proved for text, small specialized classifiers trained on *clean seed rubrics* make far better curators than noisy-data giant models.
3. **Never filter globally without protecting the long tail:** Single global cutoffs erase rare concepts and visual styles — hence MetaCLIP's frequency caps, Vo et al.'s hierarchical $k$-means, Movie Gen's $1/\sqrt{N}$ cluster reweighting, and Wan's 100-cluster visual quotas.
4. **Stratify & condition instead of binary-dropping everything:** Throwing away 98% of raw data creates a token/clip wall (Nemotron-CC) or destroys crisp visual priors (Wan's `T3 Static` down-sampling, Koala-36M's AdaLN metric conditioning).
5. **Ground synthetic generators to curb hallucination:** Pure synthetic rewriting scales unique tokens and caption richness dramatically, but needs raw-data mixing (5% raw in DALL-E 3; 40–80% raw for discriminative Recap-CLIP) and external CV tool grounding (OCR + Grounding DINO in Wan) to stay factual.
6. **Tighten curation progressively across training stages:** Broad, diverse pools at low resolution/early pretraining $\to$ elite top-tier subsets + task-specific filters (like Wan's SigLIP I2V coherence) in high-resolution cooldown and SFT.

The open frontier heading beyond 2026 sits right where Era 6 points: **preventing multi-generation synthetic model collapse**, **closing the sim-to-real gap for physics-rendered world-model video**, **unifying provenance and benchmark decontamination across agentic trajectories**, and **moving data curation fully online inside the training loop** so a model continuously requests the exact examples it needs next.

Forty-one years ago, researchers hand-typed bit patterns for Boltzmann Machines and centered 60,000 digits for RBMs. In 2026, training a foundation model really means **building an entire ecosystem of specialist models, autonomous agents, and physics simulators whose sole purpose is teaching the next generation what to see, hear, read, act on, and ignore**.

## Further reading

- Deep dive on a flagship video factory: [Inside Wan (2025)'s Video Data Curation Pipeline]({{ site.baseurl }}{% link _posts/2026-12-14-wan-2025-video-data-curation-pipeline.md %}).
- **2025–2026 Frontier Curation Papers:** [*FineWeb2*](https://arxiv.org/abs/2506.20920) (1,000+ languages), [*FineVision*](https://arxiv.org/abs/2510.17269) (24M VLM & GUI curation), [*OLMo 2 / OLMo 3*](https://arxiv.org/abs/2512.13961) (`Dolma 3` / `Dolmino`), [*V-JEPA 2.1*](https://arxiv.org/abs/2603.14482) (dense 2B video SSL), [*Synthetic Megadocs*](https://arxiv.org/abs/2603.18534), [*FinePhrase*](https://arxiv.org/abs/2604.13977) (486B structured synthesis), [*EchoWM Unreal Engine World-Model Pipeline*](https://arxiv.org/abs/2609.03557), and [*Generative Curation / GC-Cascade*](https://arxiv.org/abs/2612.02061) (`Atlantic-CC` 17.1T).
- **Text & Mixing Research Notes in this vault:** [Lee et al. Deduplication (2022)]({{ site.baseurl }}/Research/2022/Deduplicating%20Training%20Data%20Makes%20Language%20Models%20Better%20(2022).html), [Beyond Neural Scaling Laws (2022)]({{ site.baseurl }}/Research/2022/Beyond%20Neural%20Scaling%20Laws%20Beating%20Power%20Law%20Scaling%20via%20Data%20Pruning%20(2022).html), [DoReMi (2023)]({{ site.baseurl }}/Research/2023/DoReMi%20Optimizing%20Data%20Mixtures%20Speeds%20Up%20Language%20Model%20Pretraining%20(2023).html), [Dolma (2024)]({{ site.baseurl }}/Research/2024/Dolma%20An%20Open%20Corpus%20of%20Three%20Trillion%20Tokens%20for%20Language%20Model%20Pretraining%20Research%20(2024).html), [FineWeb (2024)]({{ site.baseurl }}/Research/2024/The%20FineWeb%20Datasets%20Decanting%20the%20Web%20for%20the%20Finest%20Text%20Data%20at%20Scale%20(2024).html), [DCLM (2024)]({{ site.baseurl }}/Research/2024/DataComp-LM%20DCLM%20In%20Search%20of%20the%20Next%20Generation%20of%20Training%20Sets%20for%20Language%20Models%20(2024).html), [Nemotron-CC (2025)]({{ site.baseurl }}/Research/2025/Nemotron-CC%20Transforming%20Common%20Crawl%20into%20a%20Refined%20Long-Horizon%20Pretraining%20Dataset%20(2025).html).
- **Image & Multimodal Curation Notes:** [LAION-5B (2022)]({{ site.baseurl }}/Research/2022/LAION-5B%20An%20Open%20Large-Scale%20Dataset%20for%20Training%20Next%20Generation%20Image-Text%20Models%20(2022).html), [PaLI & WebLI (2023)]({{ site.baseurl }}/Research/2023/PaLI%20A%20Jointly-Scaled%20Multilingual%20Language-Image%20Model%20and%20WebLI%20(2023).html), [DINOv2 (2023)]({{ site.baseurl }}/Research/2023/DINOv2%20Learning%20Robust%20Visual%20Features%20without%20Supervision%20(2023).html), [SAM (2023)]({{ site.baseurl }}/Research/2023/Segment%20Anything%20(SAM,%202023).html), [SemDeDup (2023)]({{ site.baseurl }}/Research/2023/SemDeDup%20Data-Efficient%20Learning%20at%20Web-Scale%20through%20Semantic%20Deduplication%20(2023).html), [DataComp (2023)]({{ site.baseurl }}/Research/2023/DataComp%20In%20Search%20of%20the%20Next%20Generation%20of%20Multimodal%20Datasets%20(2023).html), [DALL-E 3 (2023)]({{ site.baseurl }}/Research/2023/Improving%20Image%20Generation%20with%20Better%20Captions%20DALL-E%203%20(2023).html), [DFN (2024)]({{ site.baseurl }}/Research/2024/Data%20Filtering%20Networks%20DFN%20(2024).html), [MetaCLIP (2024)]({{ site.baseurl }}/Research/2024/Demystifying%20CLIP%20Data%20MetaCLIP%20(2024).html), [Vo et al. SSL Curation (2024)]({{ site.baseurl }}/Research/2024/Automatic%20Data%20Curation%20for%20Self-Supervised%20Learning%20A%20Clustering-Based%20Approach%20(2024).html), [Recap-DataComp-1B (2025)]({{ site.baseurl }}/Research/2025/What%20If%20We%20Recaption%20Billions%20of%20Web%20Images%20with%20LLaMA-3%20Recap-DataComp-1B%20(2025).html).
- **Video Curation Notes:** [InternVid (2024)]({{ site.baseurl }}/Research/2024/InternVid%20A%20Large-Scale%20Video-Text%20Dataset%20for%20Multimodal%20Understanding%20and%20Generation%20(2024).html), [Panda-70M (2024)]({{ site.baseurl }}/Research/2024/Panda-70M%20Captioning%2070M%20Videos%20with%20Multiple%20Cross-Modality%20Teachers%20(2024).html), [MiraData (2024)]({{ site.baseurl }}/Research/2024/MiraData%20A%20Large-Scale%20Video%20Dataset%20with%20Long%20Durations%20and%20Structured%20Captions%20(2024).html), [SAM 2 (2024)]({{ site.baseurl }}/Research/2024/SAM%202%20Segment%20Anything%20in%20Images%20and%20Videos%20(2024).html), [Movie Gen (2024)]({{ site.baseurl }}/Research/2024/Movie%20Gen%20A%20Cast%20of%20Media%20Foundation%20Models%20(2024).html), [OpenVid-1M (2025)]({{ site.baseurl }}/Research/2025/OpenVid-1M%20A%20Large-Scale%20High-Quality%20Dataset%20for%20Text-to-Video%20Generation%20(2025).html), [Koala-36M (2025)]({{ site.baseurl }}/Research/2025/Koala-36M%20A%20Large-Scale%20Video%20Dataset%20Improving%20Consistency%20between%20Fine-Grained%20Conditions%20and%20Video%20Content%20(2025).html), [Wan (2025)]({{ site.baseurl }}/Research/2025/Wan%20Open%20and%20Advanced%20Large-Scale%20Video%20Generative%20Models%20(2025).html), [V-JEPA 2 (2025)]({{ site.baseurl }}/Research/2025/V-JEPA%202%20Self-Supervised%20Video%20Models%20Enable%20Understanding%20Prediction%20and%20Planning%20(2025).html).
- **Audio Curation Primary Papers:** Panayotov et al., *LibriSpeech* (ICASSP 2015); Gemmeke et al., *AudioSet* (ICASSP 2017); Radford et al., [*Whisper*](https://arxiv.org/abs/2212.04356) (2022); He et al., [*Emilia & Emilia-Pipe*](https://arxiv.org/abs/2407.05361) (2024).
