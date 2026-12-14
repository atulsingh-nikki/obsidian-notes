---
layout: post
title: "Inside Wan (2025)'s Video Data Curation Pipeline: From Billions of Raw Clips to Frontier Diffusion Pretraining"
description: "A deep, interactive breakdown of Alibaba's Wan2.1 (arXiv:2503.20314) image-and-video data curation engine: fundamental artifact cleanup, 100-cluster expert visual balancing, 6-tier RAFT motion stratification, tool-grounded dense captioning, and SigLIP post-training filters."
tags: [computer-vision, deep-learning, video-generation, data-curation, diffusion, multimodal, interactive]
---

When Alibaba released [**Wan (Wan2.1)**](https://arxiv.org/abs/2503.20314) in March 2025, the headline numbers turned heads across both industry and academia: an open-weight 14B Flow-Matching Video Diffusion Transformer scoring **86.22%** on VBench (ahead of OpenAI Sora's 84.28% and HunyuanVideo's 83.24%), alongside a consumer-friendly **1.3B** sibling hitting **83.96%** in just ~8.2 GB of VRAM.

Architectures like `Wan-VAE` (3D causal spatio-temporal compression) and `umT5-XXL` (bilingual text conditioning) deserve part of the credit. Yet reading Section 3 of the technical report makes something unmistakable: **Wan's decisive edge is its data curation and progressive curriculum engine**.

Raw internet video is hostile to generative pretraining. Roughly half of scraped clips suffer from watermarks, black letterboxing, heavy OCR clutter, motion blur, or split-screen grids; naive aesthetic cutoffs silently wipe out rare visual styles; binary motion filters either flood batches with static talking heads or erase crisp portrait priors; and raw web alt-text tells a video model almost nothing about camera trajectories or temporal evolution.

Wan tackles all four failure modes with a **4-step pretraining curation pipeline**, a **tool-grounded dense captioning MLLM**, a **4-stage progressive resolution curriculum**, and **SigLIP temporal-coherence filtering** for post-training. Below, you can simulate how each stage reshapes a noisy web video pool before we dissect every mechanism in detail.

## Interactive Wan data curation simulator

Each dot below represents a candidate web video clip drawn from six visual clusters (representing a slice of Wan's **100 visual clusters**), plotted by **RAFT optical-flow motion magnitude** (horizontal) against **expert visual quality score** (vertical). Long-tail clusters (*Animation & 3D* and *Bilingual Text & Signs*) carry a dark outline; surviving dot area reflects **effective batch sampling weight**.

Try clicking **Naive Global Cutoff** versus **Wan Pre-Training (Cluster + 6-Tier)** to watch how Wan preserves long-tail visual diversity, down-samples static clips without deleting them, and strips occluded/shaky motion — or click any dot to inspect why it survived or was dropped.

<link rel="stylesheet" href="{{ '/assets/css/wan-curation-lab.css' | relative_url }}">
<div id="wan-lab" class="wan-lab">
  <fieldset class="wan-lab__presets">
    <legend>Pipeline stage preset</legend>
    <button type="button" class="wan-lab__preset" data-wan-preset="raw" aria-pressed="false">Raw Web Pool</button>
    <button type="button" class="wan-lab__preset" data-wan-preset="step1" aria-pressed="false">Step 1: Fundamental</button>
    <button type="button" class="wan-lab__preset" data-wan-preset="globalNaive" aria-pressed="false">Naive Global Cutoff</button>
    <button type="button" class="wan-lab__preset" data-wan-preset="wanPretrain" aria-pressed="true">Wan Pre-Training (Cluster + 6-Tier)</button>
    <button type="button" class="wan-lab__preset" data-wan-preset="wanPosttrain" aria-pressed="false">Post-Training SFT + I2V SigLIP</button>
  </fieldset>

  <div class="wan-lab__stage">
    <canvas class="wan-lab__scatter-canvas" width="640" height="332" aria-label="Interactive scatter plot of candidate video clips across RAFT optical flow and expert visual quality"></canvas>
    <div class="wan-lab__legend" aria-label="Visual cluster color key"></div>
  </div>

  <div class="wan-lab__charts">
    <div class="wan-lab__card">
      <div class="wan-lab__card-title">
        <span>Stage retention funnel</span>
        <span class="wan-lab__card-sub">% of raw pool surviving each stage</span>
      </div>
      <canvas class="wan-lab__funnel-canvas" width="320" height="126" aria-label="Bar chart of clip survival percentages across Wan pipeline stages"></canvas>
    </div>
    <div class="wan-lab__card">
      <div class="wan-lab__card-title">
        <span>Per-cluster survival</span>
        <span class="wan-lab__card-sub">Long-tail protection check</span>
      </div>
      <canvas class="wan-lab__cluster-canvas" width="260" height="126" aria-label="Per-cluster retention percentages showing long-tail preservation"></canvas>
    </div>
  </div>

  <div class="wan-lab__controls">
    <fieldset>
      <legend>Visual quality &amp; coherence</legend>
      <label class="wan-lab__slider-label" for="wan-visual">Visual selectivity (1–5) <output id="wan-visual-value">3.65</output></label>
      <input id="wan-visual" type="range" min="1.0" max="4.5" step="0.05" value="3.65">
      <label class="wan-lab__slider-label" for="wan-siglip">I2V SigLIP temporal coherence min <output id="wan-siglip-value">0.00</output></label>
      <input id="wan-siglip" type="range" min="0.0" max="0.90" step="0.02" value="0.0">
    </fieldset>

    <fieldset>
      <legend>Active Wan filters &amp; motion policy</legend>
      <div class="wan-lab__toggles">
        <label class="wan-lab__toggle"><input id="wan-fundamental" type="checkbox" checked> Step 1: Fundamental cleanup (~45–50% raw junk drop)</label>
        <label class="wan-lab__toggle"><input id="wan-cluster-balanced" type="checkbox" checked> Step 2: Cluster-balanced visual quotas (vs. global cutoff)</label>
        <label class="wan-lab__toggle"><input id="wan-drop-bad-motion" type="checkbox" checked> Step 3: Exclude Tier 5–6 (occluded / shaky handheld)</label>
        <label class="wan-lab__toggle"><input id="wan-keep-static" type="checkbox" checked> Step 3: Retain Tier 3 Static (down-sampled 0.20×)</label>
        <label class="wan-lab__toggle"><input id="wan-keep-camera" type="checkbox" checked> Step 3: Retain Tier 4 Camera-only (down-sampled 0.35×)</label>
      </div>
    </fieldset>
  </div>

  <dl class="wan-lab__readout" aria-label="Wan curation simulator live metrics"></dl>
  <noscript>JavaScript is required for the interactive Wan curation simulator. The full architectural breakdown and tables below remain available.</noscript>
</div>
<script type="module" src="{{ '/assets/js/wan-curation-lab.js' | relative_url }}"></script>

### Reading the simulator: Naive Global Cutoff, 6-Tier Motion, and T3 Static

- **Naive Global Cutoff vs. Cluster-Balanced Quotas:** A *naive global cutoff* draws one flat horizontal threshold (the dashed red line when that preset is active) across every domain — dropping every clip with visual score below `3.65`. Because aesthetic scorers naturally rate live-action cinema higher than stylized animation or street signage, that single cutoff silently wipes out long-tail clusters (dropping *Animation & 3D* and *Bilingual Text & Signs* from `61.5%` after Step 1 down to just `9.6%`). **Wan Pre-Training** replaces the global bar with per-cluster quotas across ~100 visual domains, keeping each style's top representatives even when a cluster's mean aesthetic score sits below the global cutoff.
- **What "6-Tier" means (the vertical shaded bands):** Instead of a binary "keep vs. drop" motion filter, Wan uses RAFT optical flow to sort every clip into **six motion tiers** (`T1` through `T6`), each with its own sampling policy:
  - **`T1–T2` (Optimal & Medium Motion):** Clean, natural subject movement — prioritized in training batches (`1.25×` / `1.0×` weight).
  - **`T3 Static` (Clean Low-Motion Clips):** High-resolution shots with minimal movement — think studio interviews, crisp portraits, or architectural establishing shots. **Why doesn't Wan just delete them?** Because static footage often carries the sharpest lighting, skin texture, and fine visual anatomy in the corpus. Instead of banning `T3 Static`, Wan **keeps them but heavily down-samples them** (shown as smaller, translucent purple dots at `0.20×` weight), preserving crisp visual priors without letting generated videos freeze into slideshows. (In high-motion post-training SFT, `T3 Static` is then excluded.)
  - **`T4 Cam` (Camera-Only Motion):** Smooth pans, zooms, or drone sweeps over largely static scenes — down-weighted (`0.35×`) so global camera drift doesn't masquerade as rich subject action.
  - **`T5 Low-Q` & `T6 Shaky`:** Overcrowded/occluded scenes (`T5`) and jittery handheld blur (`T6`) — **strictly excluded** so chaotic motion artifacts never leak into generated video.

## The end-to-end Wan data engine

Before examining each stage individually, here is the full architecture connecting Wan's billion-scale raw candidate pool to its 4-stage progressive pretraining and specialized post-training pipelines:

```mermaid
flowchart TD
    RAW["Billions of Raw Images & Videos<br/>(Internal Copyrighted + Open Web)"] --> DEDUP["Pre-Filter: Perceptual & Embedding<br/>Copy-Detection Deduplication"]
    DEDUP --> S1["Step 1: Fundamental Dimensions (~50% dropped)<br/>OCR area · LAION aesthetic · NSFW · Watermark/Border<br/>Overexposure · Grid/Split-screen · Blur · Res/FPS/Duration"]
    S1 --> S2["Step 2: Visual Quality Assessment<br/>~100 Visual Clusters + Human-Scored (1–5) Expert Scorer<br/>Per-Cluster Quotas Preserve Long-Tail Styles"]
    S2 --> S3["Step 3: 6-Tier Motion Stratification (RAFT Flow)<br/>T1 Optimal · T2 Medium · T3 Static (down-sampled)<br/>T4 Camera-only (low weight) · T5–T6 Excluded"]
    S1 --> VTEXT["Step 4: Bilingual Visual-Text Branch<br/>Synthetic EN/ZH Glyphs + OCR-Mined Real Clips"]
    S3 --> CAP["Dense Captioning MLLM (ViT + Qwen)<br/>Grounded with OCR + Grounding DINO Counts + IDs + Camera"]
    VTEXT --> CAP
    CAP --> PRE["Progressive Pre-Training Curriculum<br/>T2I Warmup → 256p Joint → 480p (5s, 81f) → 720p (κ=10)"]
    PRE --> POST["Post-Training SFT & Task Filters<br/>Top-20% Expert Images · 12-Category High-Motion Videos<br/>SigLIP First-Frame/Segment Coherence (I2V & Continuation)"]
```

Notice the engineering order of operations: **cheapest filters run first, heaviest GPU models run last**. You never run a 7B+ dense captioning MLLM or dense RAFT optical flow on clips that are blurry, watermarked, or duplicated.

## 1. Pre-filtering & Step 1: Fundamental dimensions (~50% attrition)

Wan begins with **"billions of images and videos"** sourced from internal copyrighted libraries and open web repositories. Before scoring semantics or motion, the team runs two fast, high-throughput hygiene passes:

1. **Perceptual & embedding copy-detection deduplication:** Eliminates exact and near-duplicate images and video clips upfront so training batches do not overfit to viral reposts or stock-footage mirrors (the same lesson established in DINOv2 and SemDeDup).
2. **Step 1 — Fundamental Dimensions:** A battery of lightweight, intrinsic attribute checks that **discards roughly 50% of the raw candidate pool** cheaply:
   - **Text/OCR occupancy:** A fast OCR detector measures the fraction of frame area covered by overlaid text, removing banner-heavy ads, meme templates, and burned-in subtitle clutter.
   - **Baseline aesthetics & safety:** LAION-5B aesthetic classifiers establish a coarse floor while internal NSFW scoring models remove unsafe imagery.
   - **Spatial artifact detectors:** Dedicated lightweight detectors catch **watermarks and logos** (cropped out or discarded), **black letterboxing/pillarboxing borders** (heuristically detected and cropped), **overexposure or abnormal color tone**, **grid/collage/split-screen layouts**, **synthetic generation artifacts**, and **motion or focus blur**.
   - **Structural metadata floors:** Enforces minimum resolution, valid aspect ratios, frame rate, and clip duration constraints.

Why run all of these in Step 1? Because in video pretraining, a single bad structural artifact — like uncropped black bars or split-screen collages — gets memorized immediately by a Diffusion Transformer and leaks into generated outputs across prompts.

## 2. Step 2: 100-cluster expert visual quality (protecting the long tail)

Suppose you take the surviving 50% of videos and simply apply a **single global quality cutoff** (say, keeping only clips with aesthetic score $\ge 3.65$). What happens?

Every global aesthetic predictor has strong implicit preferences: cinematic live-action photography and glossy nature shots score high (`4.0–4.8`), while stylized 2D animation, clean 3D renders, whiteboard diagrams, and urban street signage systematically score lower (`2.6–3.4`). A naive global threshold quietly **destroys stylistic diversity**.

In the interactive simulator above, compare **Naive Global Cutoff** against **Wan Pre-Training** at the exact same visual selectivity (`3.65`):

| Simulated Policy (240 Candidate Clips) | Surviving Clips | Long-Tail Survival (Anim + Text) | Mean Visual Score | Optimal + Medium Motion Share |
| --- | :---: | :---: | :---: | :---: |
| Raw Web Pool | 240 (`100%`) | 52 / 52 (`100%`) | `3.56` | `67.9%` |
| Step 1: Fundamental Cleanup | 135 (`56.3%`) | 32 / 52 (`61.5%`) | `3.53` | `68.9%` |
| Naive Global Cutoff (`vis >= 3.65`) | 61 (`25.4%`) | **5 / 52 (`9.6%`)** | `4.17` | `93.1%` |
| **Wan Cluster-Balanced Pre-Training** | 47 (`19.6%`) | **11 / 52 (`21.2%`)** | **`4.15`** | **`94.4%`** |
| Post-Training SFT + I2V SigLIP | 17 (`7.1%`) | 4 / 52 (`7.7%`) | `4.23` | `100.0%` |

Wan's solution in Step 2 is elegant and practical:
1. **Cluster the corpus into ~100 visual domains** using visual feature embeddings so distinct visual styles and content categories sit in their own local neighborhoods.
2. **Train a custom expert visual quality scorer:** Sample representative clips from across clusters and collect **human 1–5 visual quality annotations** to train a dedicated expert assessment model (far better aligned with generative fidelity than off-the-shelf LAION aesthetics).
3. **Apply cluster-balanced quotas:** Rank clips *within* each of the ~100 clusters using the expert scorer so every visual style retains its highest-quality exemplars instead of being erased by cinematic live-action head clusters.

This mirrors a broader convergence across modern data curation: **MetaCLIP** balances head vs. tail via text metadata thresholds, **Vo et al. (2024)** balances SSL images via hierarchical $k$-means trees, **Movie Gen** reweights clusters by $1/\sqrt{N_c}$, and **Wan** enforces balanced expert-quality quotas across ~100 visual clusters.

## 3. Step 3: 6-tier RAFT motion stratification

Filtering video motion is trickier than filtering image aesthetics because **motion quality is neither monotonic nor binary**.
- Too little motion produces boring slideshows and frozen subjects.
- Too much motion often means erratic handheld camera shake, heavy motion blur, or chaotic unreadable crowds.
- Yet **deleting every static video outright is also a mistake**: studio interviews, crisp portraits, and architectural establishing shots often carry the cleanest lighting, facial anatomy, and fine textures in the entire corpus!

Wan measures dense optical flow across consecutive frames using **RAFT** (*Recurrent All-Pairs Field Transforms*) and stratifies every candidate clip into **six explicit behavioral motion tiers**:

| Motion Tier | Physical & Visual Characteristics | Wan Sampling Policy |
| --- | --- | --- |
| **Tier 1 — Optimal Motion** | Significant, smooth, clean subject movement with clear perspective and natural amplitude | **Prioritized** (highest sampling weight) |
| **Tier 2 — Medium-Quality Motion** | Noticeable motion with minor imperfections (partial occlusions or multiple moving subjects) | **Retained** in pretraining for spatio-temporal diversity |
| **Tier 3 — Static Videos** | High visual quality with minimal movement (e.g., interviews, calm portraits) | **Not discarded — heavily down-sampled** |
| **Tier 4 — Camera-Driven Motion** | Panning, zooming, or drone tracking over largely static scenes | **Substantially down-weighted** |
| **Tier 5 — Low-Quality Motion** | Ambiguous subjects, overcrowded chaotic scenes, severe occlusions | **Excluded** |
| **Tier 6 — Shaky Camera Footage** | Amateur handheld shake, severe motion blur, poor figure-ground separation | **Strictly excluded** |

Look closely at the distinction between **Tier 1 (subject motion)**, **Tier 3 (static)**, and **Tier 4 (camera-only motion)**. Many naive optical-flow filters treat a smooth drone pan over an empty field identically to a dancer moving across a stage because both produce high average optical flow! By separating camera-driven motion (Tier 4) and clean static footage (Tier 3) into down-weighted strata rather than lumping them with optimal subject motion (Tier 1) or banning them outright, Wan teaches the DiT crisp human/scene appearance while keeping generated outputs dynamically alive.

## 4. Step 4: Bilingual visual-text data & tool-grounded dense captioning

Wan2.1 stands out among open video models for rendering crisp **English and Chinese visual text** inside generated videos while tightly obeying complex multi-object prompts. That capability comes straight from two dedicated data pipelines in Section 3:

### A dedicated bilingual visual-text branch
In Step 1, Wan's general pipeline *drops* clips cluttered with random overlaid text. If you stopped there, the model would never learn to render readable signs, storefronts, book covers, or neon calligraphy cleanly.

Wan solves this with a **parallel visual-text branch** combining:
- **Synthetically rendered images** of English and Chinese characters across diverse fonts, styles, and layouts; and
- **Real-world text-containing images and videos** mined via multiple OCR detectors and annotated with multimodal models (such as **Qwen2-VL**), tightly aligning rendered spatial glyphs with bilingual prompts encoded by **umT5-XXL** (up to 512 tokens).

### Tool-grounded dense video captioning
Raw web alt-text is far too sparse for video DiTs (averaging ~10 words), while naive ungrounded VLM captioners routinely miscount objects, miss on-screen text, or hallucinate actions.

Wan trains an **internal dense captioning MLLM** (LLaVA-style ViT vision encoder + Qwen LLM backbone) that produces chronologically structured descriptions — **explicitly conditioned on upstream computer-vision tool outputs**:
- **OCR priors:** Off-the-shelf OCR extracts visible English/Chinese text and feeds it into the captioner as context so on-screen text is transcribed accurately rather than guessed.
- **Object counts & spatial relations:** **Grounding DINO** detections and relational priors anchor exact counts and spatial layouts.
- **Identity & world knowledge:** Retrieval/LLM pipelines inject recognized landmarks, characters, and entities.
- **Action & camera tags:** Dedicated action recognition and camera-angle annotations explicitly separate what the subject is doing from how the camera moves.

## 5. Progressive pretraining curricula & SigLIP post-training filters

A subtle but crucial insight in Wan (shared with Meta's Movie Gen and V-JEPA 2) is that **data curation is not static — it tightens dynamically across training phases**.

### Four-stage progressive pretraining
Training a 14B Video DiT at native 720p from step zero wastes massive compute learning basic object semantics at high token counts. Wan stages both **resolution** and **data selectivity** together:

1. **Phase 1 — Low-res T2I image bootstrapping:** Establishes broad semantic, compositional, and bilingual text priors cheaply on curated images.
2. **Phase 2 (Stage I) — Low-res joint image + video (~192p–256p, 16 fps):** Introduces temporal dynamics over short clips (e.g., $320 \times 192$) alongside images.
3. **Phase 3 (Stage II) — Mid-res 480p joint image + 5s video (81 frames @ 16 fps):** Scales temporal length and spatial resolution while tightening visual and motion acceptance cutoffs.
4. **Phase 4 (Stage III) — High-res 720p scaling:** Sharpens fine textures and dynamics while increasing the Flow-Matching timestep shift parameter (up to $\kappa = 10$) to match the higher signal-to-noise ratio of high-resolution latents.

### Post-training SFT & SigLIP temporal-coherence filtering
During post-training, Wan shifts from broad billion-scale coverage to surgical elite subsets:
- **Images:** Retains only the **top 20%** by expert visual score, augmented with manually curated photography/art.
- **Videos:** Curates clean, complex-motion videos balanced across **12 major semantic categories** (animals, vehicles, technology, etc.) — and for specialized personalized video tasks, filters ~100M candidate clips via face detection and landmark consistency down to ~10M clean clips.
- **SigLIP semantic-coherence filtering for I2V & continuation:**
  - For **Image-to-Video (I2V)** training, Wan extracts **SigLIP** visual embeddings for every frame and computes the cosine similarity between the **first frame** $\mathbf e_0$ and the **mean embedding of subsequent frames** $\bar{\mathbf e}_{1:T}$:

$$
s_{\mathrm{I2V}} = \frac{\mathbf e_0 \cdot \bar{\mathbf e}_{1:T}}{\lVert \mathbf e_0 \rVert \, \lVert \bar{\mathbf e}_{1:T} \rVert}.
$$

  - Clips with low $s_{\mathrm{I2V}}$ (caused by missed scene cuts, drastic camera whips, or subject disappearances) are dropped so the I2V model learns rock-solid identity preservation from frame 0.
  - For **video continuation and transition tasks**, the same SigLIP similarity check compares the **first 1.5 seconds** against the **last 3.5 seconds** to mine temporally coherent continuation sequences cleanly.

## 6. How Wan compares with other 2024–2025 video data pipelines

Placing Wan alongside the other landmark video curation papers we summarized in `Research/` shows how fast video data engineering matured in just 18 months:

| Pipeline / Paper | Primary Focus | Shot / Artifact Cleanup | Quality & Balancing Strategy | Motion Policy | Captioning Strategy |
| --- | --- | --- | --- | --- | --- |
| **InternVid (ICLR '24)** | 234M clips (understanding + gen) | PySceneDetect (`th=27`) | `DIV` video diversity + top-30% `UMT-SIM`; LAION aesthetic for gen | Basic stillness / slideshow drop | BLIP-2 mid-frame + Tag2Text $\to$ Vicuna (17.6w) |
| **Panda-70M (CVPR '24)** | 70.8M clips (general pool) | PySceneDetect + 5s chunks + ImageBind stitching | ImageBind semantic drift filter (no aesthetic/blur filter) | None explicit | 8 cross-modal teachers $\to$ UMT selector $\to$ Vicuna-7B (13.2w) |
| **OpenVid-1M (ICLR '25)** | 1M clips / 433K 1080p (T2V) | SVD Cascaded Cut Detector | LAION top-20% $\cap$ DOVER-Technical clarity | Mid-band CLIP temporal sim $\cap$ mid-band UniMatch flow | Dense LLaVA-v1.6-34B (~126.5w) |
| **MiraData (NeurIPS '24)** | 330K $\to$ 9K long clips (72.1s avg) | PySceneDetect + 4-model consensus stitching | Progressive hard RAFT + LAION + brightness tiers | Multi-quantile RAFT (avg, max30%, min30%) | GPT-4V on $2\times 4$ frame grid, 6 fields (318w) |
| **Koala-36M (CVPR '25)** | 36M 720p clips (T2V) | Color-Struct SVM (`77.4%` acc) | Learned multi-branch **VTSS** network + **AdaLN metric conditioning** | 3D Swin + explicit motion score conditioning | GPT-4V seed $\to$ open vLLM, 6 fields (202w) |
| **Movie Gen (Meta '24)** | $\mathcal{O}(100\text{M})$ videos + $\mathcal{O}(1\text{B})$ imgs | FFmpeg cuts + OCR + borders + start-trim | Copy dedup + $k$-means $1/\sqrt{N}$ balancing + 600 human verbs | Static detector + VMAF motion + PySceneDetect jitter | LLaMa3-Video (70% 8B / 30% 70B) + 16-class camera prefix (~100w) |
| **V-JEPA 2 (Meta '25)** | 22M / >1M hrs (caption-free SSL) | PySceneDetect ($\ge 4\text{s}$, 316M $\to$ 115M) | DINOv2 mid-frame $k$-means (1.5M clusters) + 4-dataset action rebalancing | Implicit via action seed sets (K710, SSv2, COIN, Epic-Kitchens) | **None** (pure latent-space SSL) |
| **Wan / Wan2.1 (Alibaba '25)** | Billions raw $\to$ progressive 256p–720p | Perceptual dedup + ~50% Step-1 OCR/watermark/border/blur/grid drop | **~100 visual clusters** + human-trained expert scorer quotas + 12-cat SFT | **6-tier RAFT stratification** (down-sample static/cam; ban occluded/shaky) | Tool-grounded ViT+Qwen MLLM (OCR + Grounding DINO + IDs) + bilingual visual-text branch |

## 7. Experiments worth trying in the simulator

1. **Spot the long-tail collapse:** Click **Naive Global Cutoff**, look at the **Per-cluster survival** bar chart on the right, and note how *Animation & 3D* and *Bilingual Text & Signs* nearly vanish (`9.6%` combined). Now click **Wan Pre-Training (Cluster + 6-Tier)**: mean visual quality barely moves (`4.17` $\to$ `4.15`), yet long-tail survival jumps to **`21.2%`**!
2. **See why Step 3 down-samples rather than bans Static clips:** In **Wan Pre-Training**, inspect the purple *Interviews (Static)* cluster on the left of the scatter plot — their dots are smaller (`0.20×` weight, only `4.8%` of sampled batches) instead of disappearing completely. Uncheck **Retain Tier 3 Static** to see what happens when static portrait priors are dropped entirely (as in high-motion SFT).
3. **Simulate I2V SigLIP coherence filtering:** Drag **I2V SigLIP temporal coherence min** smoothly from `0.00` up to `0.78`. Watch high-motion, unstable clips on the right side drop out as temporal identity consistency tightens — illustrating why Wan reserves SigLIP coherence filtering specifically for Image-to-Video and continuation post-training rather than broad pretraining!
4. **Inspect individual failure reasons:** Click faint grey dots across different regions of the scatter plot to see which stage caught each clip — Step 1 (`watermark/logo`, `letterbox border`, `blur/artifact`, `OCR clutter`), Step 2 (`cluster quota`), Step 3 (`T5 Occluded` / `T6 Shaky`), or I2V (`SigLIP drop`).

## 8. Limitations and what comes next

Even with one of the cleanest public video data engines documented to date, the Wan report candidly notes several remaining limits:
- **Audio & human speech isolation:** Isolating speech-heavy clips in audio-integrated training splits leaves realistic human vocalizations (speech, laughter, crying) comparatively weak.
- **Extreme motion & complex physics:** Very fast camera whips and chaotic multi-object collisions still trigger temporal or anatomical breakdown — where optical-flow magnitude alone cannot verify Newtonian physical plausibility.
- **Scale gap & evaluation blind spots:** The 1.3B model trails 14B sharply on intricate multi-object semantics, and automated VBench metrics still reward frame aesthetics and smoothness far more than causal physical reasoning.

Taken together, Wan's pipeline crystallizes the modern rulebook of multimodal data engineering: **deduplicate early, strip structural artifacts cheaply, protect long-tail styles via clustered expert quotas, stratify motion instead of blindly deleting static shots, ground dense captioners with real CV tools (OCR + object detectors), and progressively tighten quality — including SigLIP temporal coherence — as resolution scales up.**

## Further reading

- Team Wan (Alibaba Group), [*Wan: Open and Advanced Large-Scale Video Generative Models*](https://arxiv.org/abs/2503.20314) (2025) and [Official Wan2.1 Repository](https://github.com/Wan-Video/Wan2.1).
- [Wan (2025) Research Note]({{ site.baseurl }}/Research/2025/Wan%20Open%20and%20Advanced%20Large-Scale%20Video%20Generative%20Models%20(2025).html) — structured paper summary in this vault's Research index.
- Related video & multimodal curation notes in this vault: [Movie Gen (2024)]({{ site.baseurl }}/Research/2024/Movie%20Gen%20A%20Cast%20of%20Media%20Foundation%20Models%20(2024).html), [Koala-36M (2025)]({{ site.baseurl }}/Research/2025/Koala-36M%20A%20Large-Scale%20Video%20Dataset%20Improving%20Consistency%20between%20Fine-Grained%20Conditions%20and%20Video%20Content%20(2025).html), [OpenVid-1M (2025)]({{ site.baseurl }}/Research/2025/OpenVid-1M%20A%20Large-Scale%20High-Quality%20Dataset%20for%20Text-to-Video%20Generation%20(2025).html), [V-JEPA 2 (2025)]({{ site.baseurl }}/Research/2025/V-JEPA%202%20Self-Supervised%20Video%20Models%20Enable%20Understanding%20Prediction%20and%20Planning%20(2025).html), and [Automatic Data Curation for SSL — Vo et al. (2024)]({{ site.baseurl }}/Research/2024/Automatic%20Data%20Curation%20for%20Self-Supervised%20Learning%20A%20Clustering-Based%20Approach%20(2024).html).
- Related blog posts: [Image-Based Lighting: From a Single Point Light to Real-Time PBR Environments]({{ site.baseurl }}{% link _posts/2026-12-14-image-based-lighting-from-environment-maps-to-split-sum-pbr.md %}) and [SigLIP 2 Research Note]({{ site.baseurl }}/Research/2025/SigLIP%202%20Multilingual%20Vision-Language%20Encoders%20with%20Improved%20Semantic%20Understanding%20Localization%20and%20Dense%20Features%20(2025).html).
