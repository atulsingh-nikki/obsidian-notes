const root = document.getElementById('evo-lab');

const MODALITY_META = {
  Text: { color: '#2c7be5' },
  Image: { color: '#0b8a8f' },
  Audio: { color: '#7b68ee' },
  Multimodal: { color: '#e07a2f' },
  Video: { color: '#d94b7a' }
};

const ERAS = [
  { id: 1, label: 'Era 1 (1985–2008)', short: 'Era 1: Manual Lab', x0: 1984, x1: 2008.5 },
  { id: 2, label: 'Era 2 (2009–2018)', short: 'Era 2: Crowdsourced', x0: 2008.5, x1: 2018.8 },
  { id: 3, label: 'Era 3 (2019–2022)', short: 'Era 3: Web Heuristics', x0: 2018.8, x1: 2022.6 },
  { id: 4, label: 'Era 4 (2023–2024)', short: 'Era 4: Dedicated Curators', x0: 2022.6, x1: 2024.35 },
  { id: 5, label: 'Era 5 (2024–2025)', short: 'Era 5: Multi-Model Factories', x0: 2024.35, x1: 2025.6 },
  { id: 6, label: 'Era 6 (2025–2026)', short: 'Era 6: Agentic & Generative', x0: 2025.6, x1: 2026.9 }
];

// Strictly source-verified milestones spanning 1985–2026 across all 5 modalities.
const MILESTONES = [
  {
    id: 'boltzmann',
    year: 1985,
    xPos: 1985.5,
    era: 1,
    modality: 'Text',
    name: 'Boltzmann Machines (Ackley, Hinton & Sejnowski)',
    short: 'Boltzmann',
    labelPos: 'above',
    curatorModels: 0,
    scaleLog: 2,
    funnel: 'Hand-coded binary bit patterns (e.g., 4-2-4 encoder, shifter task; dozens to hundreds of synthetic vectors)',
    curators: 'None (0 models) — researchers wrote synthetic probability distributions directly in code.',
    paradigm: 'Algorithm-first era: tiny, noise-free synthetic worlds designed to verify learning dynamics.'
  },
  {
    id: 'timit',
    year: 1993,
    xPos: 1993,
    era: 1,
    modality: 'Audio',
    name: 'TIMIT Acoustic-Phonetic Speech Corpus',
    short: 'TIMIT',
    labelPos: 'above',
    curatorModels: 0,
    scaleLog: 3.8,
    funnel: '630 studio speakers × 10 scripted sentences (~5.4 hours) with manual phoneme boundaries',
    curators: 'None (0 models) — controlled studio recording + expert phonetician hand-alignment.',
    paradigm: 'Clean laboratory capture: eliminate background noise at recording time rather than filtering later.'
  },
  {
    id: 'mnist',
    year: 1998,
    xPos: 2002,
    era: 1,
    modality: 'Image',
    name: 'MNIST & RBMs / Deep Belief Nets (1998–2006)',
    short: 'MNIST / RBM',
    labelPos: 'above',
    curatorModels: 0,
    scaleLog: 4.8,
    funnel: 'NIST census handwritten forms → 60K train / 10K test centered 28×28 grayscale digits',
    curators: 'None (0 models) — deterministic bounding-box centering, anti-aliasing, and manual digit verification.',
    paradigm: 'Standardized fixed-resolution benchmark tensors powering LeNet, RBMs (Hinton 2006), and early deep nets.'
  },
  {
    id: 'imagenet',
    year: 2009,
    xPos: 2009.5,
    era: 2,
    modality: 'Image',
    name: 'ImageNet (Deng et al., CVPR 2009)',
    short: 'ImageNet',
    labelPos: 'above',
    curatorModels: 0.4,
    scaleLog: 7.1,
    funnel: 'WordNet synset queries → web search scrapes → AMT human verification → 14.2M images (21.8K classes)',
    curators: 'Minimal (search engine ranking + crowdsourced Mechanical Turk consensus voting).',
    paradigm: 'Ontology-driven crowdsourcing: scale labels 200× past MNIST by organizing internet images around WordNet.'
  },
  {
    id: 'librispeech',
    year: 2015,
    xPos: 2014.5,
    era: 2,
    modality: 'Audio',
    name: 'LibriSpeech (Panayotov et al., ICASSP 2015)',
    short: 'LibriSpeech',
    labelPos: 'above',
    curatorModels: 1.2,
    scaleLog: 5.5,
    funnel: 'Public-domain LibriVox audiobooks → HMM-GMM forced alignment → 1,000 hrs clean/other splits',
    curators: '1 alignment pipeline (Kaldi HMM-GMM acoustic model aligning long audiobook chapters to text & splitting clean vs. noisy speakers by WER).',
    paradigm: 'Early model-assisted curation: use an existing acoustic model to segment and quality-stratify public audio.'
  },
  {
    id: 'audioset',
    year: 2017,
    xPos: 2017,
    era: 2,
    modality: 'Video',
    name: 'AudioSet & Kinetics (Google / DeepMind, 2017)',
    short: 'Kinetics / AudioSet',
    labelPos: 'below',
    curatorModels: 0.7,
    scaleLog: 6.3,
    funnel: 'YouTube metadata queries → 10s clips → human verification (2M AudioSet clips / 300K–650K Kinetics clips)',
    curators: 'Search/metadata retrieval + large-scale human raters verifying 632 audio classes and 400–700 action classes.',
    paradigm: 'Bringing ImageNet-style ontology verification to in-the-wild YouTube audio and human action video.'
  },
  {
    id: 'webtext',
    year: 2019,
    xPos: 2019.2,
    era: 3,
    modality: 'Text',
    name: 'WebText (GPT-2) & C4 (T5) (2019–2020)',
    short: 'WebText / C4',
    labelPos: 'right',
    curatorModels: 1.0,
    scaleLog: 8.5,
    funnel: 'Reddit ≥3 karma outbound URLs (40 GB WebText) & Common Crawl + heuristic rules (750 GB C4)',
    curators: 'Social-signal proxy (Reddit upvotes) + deterministic heuristics + langdetect / fastText language ID.',
    paradigm: 'Web-scale shift: stop labeling examples one by one; filter raw internet crawls with rules and human social proxies.'
  },
  {
    id: 'lee_dedup',
    year: 2022,
    xPos: 2021.3,
    era: 3,
    modality: 'Text',
    name: 'Lee et al. Deduplication (ACL 2022)',
    short: 'Lee Dedup',
    labelPos: 'left',
    curatorModels: 1.4,
    scaleLog: 8.7,
    funnel: 'C4 / RealNews / LM1B / Wiki-40B → ExactSubstr (suffix arrays ≥50 tokens) + NearDup (MinHash LSH s≥0.8)',
    curators: 'Algorithmic string/hash engines (Rust suffix arrays + 9,000-hash MinHash LSH) — no neural curator yet.',
    paradigm: 'Proved web deduplication cuts verbatim memorization ~10×, fixes >4% train–test leakage, and lowers compute.'
  },
  {
    id: 'laion5b',
    year: 2022,
    xPos: 2022.1,
    era: 3,
    modality: 'Multimodal',
    name: 'LAION-5B (Schuhmann et al., NeurIPS 2022)',
    short: 'LAION-5B',
    labelPos: 'left',
    curatorModels: 3.0,
    scaleLog: 9.8,
    funnel: '50B+ Common Crawl WAT img/alt-text → CLIP/mCLIP cosine ≥0.28/0.26 → 5.85B pairs + aesthetic/watermark tags',
    curators: '3 neural curators: pre-trained CLIP ViT-B/32 & mCLIP alignment filter + LAION-Aesthetic predictor + watermark/NSFW classifiers.',
    paradigm: 'First billion-scale milestone using a foundation model (CLIP) as a semantic gatekeeper for open web scraping.'
  },
  {
    id: 'whisper',
    year: 2022,
    xPos: 2022.5,
    era: 3,
    modality: 'Audio',
    name: 'Whisper Web Audio Curation (Radford et al., 2022)',
    short: 'Whisper 680Kh',
    labelPos: 'below',
    curatorModels: 2.3,
    scaleLog: 8.8,
    funnel: 'Raw web audio/transcripts → anti-machine-ASR heuristics + audio/text lang-ID match + iterative WER filtering → 680K hrs',
    curators: '2 neural curators: audio-vs-text language-ID cross-checker + an initial Whisper model flagging high-WER garbage sources.',
    paradigm: 'Iterative self-filtering: use an early version of the target model to hunt down low-quality or machine-generated web sources.'
  },
  {
    id: 'dinov2',
    year: 2023,
    xPos: 2023.0,
    era: 4,
    modality: 'Image',
    name: 'DINOv2 LVD-142M & Vo et al. (2023–2024)',
    short: 'DINOv2 / Vo',
    curatorModels: 2.8,
    scaleLog: 9.1,
    funnel: '1.2B raw web images → SSCD copy-detection dedup → ViT-H/16 retrieval (25 seeds) or 4-level hierarchical k-means → 142M',
    curators: '2–3 dedicated vision models: SSCD copy-detector + SSL embedding extractor + distributed hierarchical k-means balancer.',
    paradigm: 'Geometric embedding curation: balance heavy-tailed visual concepts and scrub benchmark leakage directly in feature space.'
  },
  {
    id: 'doremi',
    year: 2023,
    xPos: 2023.35,
    era: 4,
    modality: 'Text',
    name: 'DoReMi (Xie et al., NeurIPS 2023)',
    short: 'DoReMi',
    curatorModels: 3.4,
    scaleLog: 9.0,
    funnel: 'The Pile (22 domains) → 280M Reference + 280M Group-DRO Proxy LM → optimized static domain weights for 8B LLM',
    curators: '2 LMs trained SOLELY to compute data mixture weights (adding ~8% FLOPs to deliver a 2.6× speedup at 8B scale).',
    paradigm: 'Optimization-driven mixing: train dedicated small proxy models exclusively to solve the data-weighting problem.'
  },
  {
    id: 'sam_engine',
    year: 2023,
    xPos: 2023.65,
    era: 4,
    modality: 'Video',
    name: 'SAM (SA-1B) & SAM 2 (SA-V) Data Engines (2023–2024)',
    short: 'SAM / SAM 2',
    curatorModels: 4.0,
    scaleLog: 9.0,
    funnel: 'Assisted-manual → semi-auto → autonomous grid/masklet mining (11M imgs / 1.1B masks; 50.9K videos / 35.5M masks)',
    curators: 'Iterative model-in-the-loop data engine (retrained 6× in SAM; 8.4× human annotation speedup in SAM 2 video).',
    paradigm: 'Co-evolving model & dataset: the model itself becomes the primary annotation engine manufacturing its own training labels.'
  },
  {
    id: 'dfn',
    year: 2024,
    xPos: 2023.95,
    era: 4,
    modality: 'Multimodal',
    name: 'Data Filtering Networks — DFN (Fang et al., ICLR 2024)',
    short: 'DFN-5B',
    curatorModels: 4.6,
    scaleLog: 10.6,
    funnel: '43B raw web image-text pairs → purpose-built ViT-B/32 DFN trained on clean HQITP-350M → DFN-5B (84.4% IN ZS)',
    curators: 'Dedicated Data Filtering Network (DFN) trained strictly on clean seed data + weight ensembling — proving filter quality ≠ downstream accuracy.',
    paradigm: 'Formalized models trained exclusively as data curators: seed purity beats raw filter accuracy.'
  },
  {
    id: 'fineweb_dclm',
    year: 2024,
    xPos: 2024.25,
    era: 4,
    modality: 'Text',
    name: 'FineWeb-Edu & DCLM (NeurIPS 2024)',
    short: 'FineWeb / DCLM',
    curatorModels: 5.3,
    scaleLog: 11.4,
    funnel: '240T DCLM-Pool → Resiliparse + 13-gram BFF → top-10% fastText (3.8T); 15T FineWeb → Llama-3-70B → arctic-embed-m → 1.3T Edu',
    curators: 'LLM rubric judge (Llama-3-70B) distilling into a 100M arctic-embed-m edu scorer + dedicated OH-2.5/ELI5 fastText quality classifiers.',
    paradigm: 'Model-based text quality distillation: keep just 1.4%–8% of the web using learned quality classifiers trained from LLM rubrics.'
  },
  {
    id: 'emilia',
    year: 2024,
    xPos: 2024.55,
    era: 5,
    modality: 'Audio',
    name: 'Emilia / Emilia-Pipe (He et al., 2024)',
    short: 'Emilia-Pipe',
    curatorModels: 6.5,
    scaleLog: 8.6,
    funnel: 'Noisy in-the-wild podcasts/interviews → source separation → diarization → VAD → DNSMOS quality → WhisperX ASR → 101K hrs (6 langs)',
    curators: '5+ chained specialist audio models (music/noise separator, speaker diarizer, VAD, DNSMOS neural speech quality scorer, WhisperX ASR).',
    paradigm: 'Multi-model audio factory: convert messy, overlapping real-world recordings into studio-grade speech generation corpora automatically.'
  },
  {
    id: 'synthetic_text_img',
    year: 2025,
    xPos: 2024.9,
    era: 5,
    modality: 'Multimodal',
    name: 'DALL-E 3, Recap-DataComp-1B & Nemotron-CC (2023–2025)',
    short: 'Recap / Nemotron',
    curatorModels: 7.4,
    scaleLog: 11.8,
    funnel: '1.3B images recaptioned by LLaVA-LLaMA-3-8B; 99 CC dumps → 3-classifier ensemble + 20 buckets + Mistral-NeMo-12B → 6.3T (1.9T synthetic)',
    curators: 'Classifier ensembles + dedicated VLM recaptioners & 12B synthetic rephraser LLMs rewriting raw web data into dense, Q&A, and Wikipedia views.',
    paradigm: 'Generative data transformation: curator models no longer just discard bad data — they actively repair and rewrite the dataset itself.'
  },
  {
    id: 'video_factories',
    year: 2025,
    xPos: 2025.35,
    era: 5,
    modality: 'Video',
    name: 'Koala-36M, Movie Gen, Wan2.1 & V-JEPA 2 (2024–2025)',
    short: 'Wan / Movie Gen',
    labelPos: 'left',
    curatorModels: 8.4,
    scaleLog: 10.8,
    funnel: 'Billions of raw clips → copy-dedup → artifact/OCR/border drops → 100-cluster/VTSS scorers → 6-tier RAFT flow → tool-grounded MLLM captions → SigLIP I2V',
    curators: '8–10 orchestrated specialist models: Color-Struct SVM, 3D Swin+ConvNeXt VTSS, 100-cluster expert visual scorer, RAFT flow, Video OCR, Grounding DINO, 16-class camera classifier, dense MLLM captioners, and SigLIP coherence filters.',
    paradigm: 'Full multi-model data factories: dozens of purpose-trained vision, motion, OCR, and VLM models cooperate to manufacture progressive-curriculum video datasets.'
  },
  {
    id: 'multilingual_vlm_2025_26',
    year: 2025,
    xPos: 2025.85,
    era: 6,
    modality: 'Multimodal',
    name: 'FineWeb2, Dolma 3 / OLMo 3 & FineVision (2025–2026)',
    short: 'FineWeb2 / FineVision',
    labelPos: 'left',
    curatorModels: 9.0,
    scaleLog: 11.2,
    funnel: '1,000+ languages via GlotLID & rehydration (FineWeb2 20TB); 9T Dolma 3 + Dolmino/Longmino mid-training; 200+ VLM/GUI sources → 24M FineVision (66-bench decontaminated)',
    curators: 'Language-adaptive neural LID (GlotLID), per-source feedback loops, automated schema harmonization, and human-in-the-loop GUI/agentic trajectory auditing.',
    paradigm: 'Global & curriculum-engineered curation: breaking the English-only ceiling while systematically curating mid-training, long-context, and agentic-GUI mixes.'
  },
  {
    id: 'generative_curation_2026',
    year: 2026,
    xPos: 2026.25,
    era: 6,
    modality: 'Text',
    name: 'GC-Cascade, FinePhrase & Synthetic Megadocs (2026)',
    short: 'GC-Cascade / FinePhrase',
    labelPos: 'left',
    curatorModels: 9.7,
    scaleLog: 12.0,
    funnel: 'Raw Common Crawl HTML → LLM-distilled GC-Cascade → 17.1T Atlantic-CC; 486B structured FinePhrase (tables/math/FAQs); DataOrchestra per-example routing',
    curators: 'LLM-guided neural HTML extractors distilled into fast model cascades, structured synthetic rephrasers, and per-example adaptive orchestration routers.',
    paradigm: 'End-to-end neural extraction & orchestration: even HTML parsing and per-document cleaning recipes become learned models rather than static heuristic pipelines.'
  },
  {
    id: 'agentic_world_video_2026',
    year: 2026,
    xPos: 2026.6,
    era: 6,
    modality: 'Video',
    name: 'VidUEU-Agent, LAION-BVD, V-JEPA 2.1 & EchoWM (2026)',
    short: '2026 Agentic & World Video',
    labelPos: 'left',
    curatorModels: 10.6,
    scaleLog: 11.4,
    funnel: 'Autonomous multi-stage video/audio curation agents (VidUEU-Agent, Ditto-1M, AVVA) + Unreal Engine physics-rendered multi-view 1080p video (EchoWM) + 2B dense SSL (V-JEPA 2.1)',
    curators: '10+ closed-loop agents & simulators: perception/keyframe-mining/routing VLM agents, LLM audio-visual scorers (AVVA), and real-time physics + Movie Render Queue synthetic video engines.',
    paradigm: 'Autonomous agentic curation & physics simulation: agents dynamically mine/synthesize video-editing data while physics engines generate action-aligned 3D/world-model video that raw web scrapes lack.'
  }
];

function initialize() {
  const canvas = root.querySelector('.evo-lab__canvas');
  const titleEl = root.querySelector('.evo-lab__card-title');
  const badgesEl = root.querySelector('.evo-lab__badges');
  const ddEls = root.querySelectorAll('.evo-lab__readout dd');

  const state = {
    modality: 'All',
    era: 0, // 0 = All
    selectedId: 'agentic_world_video_2026'
  };

  const PAD = { l: 48, r: 22, t: 30, b: 36 };

  function isDarkMode() {
    return document.documentElement.classList.contains('theme-dark')
      || (!document.documentElement.classList.contains('theme-light')
        && window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
  }

  // Non-linear year mapping so 1985–2018 (33 yrs) and 2019–2026 (dense explosion!) both read clearly.
  function yearToFrac(y) {
    if (y <= 2018.5) {
      return ((y - 1984) / (2018.5 - 1984)) * 0.38;
    }
    return 0.38 + ((y - 2018.5) / (2026.9 - 2018.5)) * 0.62;
  }

  function pointXY(m, w, h) {
    const plotW = w - PAD.l - PAD.r;
    const plotH = h - PAD.t - PAD.b;
    const x = PAD.l + yearToFrac(m.xPos) * plotW;
    const y = PAD.t + (1 - m.curatorModels / 11.4) * plotH;
    return [x, y];
  }

  function isVisible(m) {
    const modOk = state.modality === 'All' || m.modality === state.modality;
    const eraOk = state.era === 0 || m.era === state.era;
    return modOk && eraOk;
  }

  function draw() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth || 660;
    const cssH = Math.round(cssW * 0.50);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);

    const dark = isDarkMode();
    const bg = dark ? '#141c1b' : '#f4f8f7';
    const gridCol = dark ? 'rgba(158, 179, 174, 0.16)' : 'rgba(75, 93, 88, 0.14)';
    const textCol = dark ? '#9eb3ae' : '#3a4b47';
    const strongCol = dark ? '#e6efed' : '#162220';

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, cssW, cssH);

    const plotW = cssW - PAD.l - PAD.r;
    const plotH = cssH - PAD.t - PAD.b;

    // Subtle alternating era bands.
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ERAS.forEach((era, idx) => {
      const x0 = PAD.l + yearToFrac(era.x0) * plotW;
      const x1 = PAD.l + yearToFrac(era.x1) * plotW;
      const activeEra = state.era === era.id;
      ctx.fillStyle = activeEra
        ? (dark ? 'rgba(34, 178, 184, 0.15)' : 'rgba(8, 126, 131, 0.11)')
        : (idx % 2 === 0
          ? (dark ? 'rgba(255,255,255,0.025)' : 'rgba(0,0,0,0.025)')
          : 'transparent');
      ctx.fillRect(x0, PAD.t, x1 - x0, plotH);

      ctx.fillStyle = activeEra ? strongCol : textCol;
      ctx.fillText(`Era ${era.id}`, (x0 + x1) * 0.5, PAD.t - 10);
    });

    // Horizontal grid lines (curator model sophistication).
    ctx.strokeStyle = gridCol;
    ctx.lineWidth = 1;
    ctx.textAlign = 'right';
    for (const yTick of [0, 2, 4, 6, 8, 10]) {
      const y = PAD.t + (1 - yTick / 11.4) * plotH;
      ctx.beginPath();
      ctx.moveTo(PAD.l, y);
      ctx.lineTo(PAD.l + plotW, y);
      ctx.stroke();
      ctx.fillStyle = textCol;
      ctx.fillText(yTick === 10 ? '10+' : String(yTick), PAD.l - 8, y + 3);
    }

    // X-axis year ticks (non-linear time scale).
    ctx.textAlign = 'center';
    for (const yr of [1985, 1995, 2005, 2015, 2019, 2021, 2023, 2025, 2026]) {
      const x = PAD.l + yearToFrac(yr) * plotW;
      ctx.fillStyle = textCol;
      ctx.fillText(String(yr), x, cssH - 12);
    }

    // Y-axis title.
    ctx.save();
    ctx.translate(14, PAD.t + plotH * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = textCol;
    ctx.font = '11px system-ui, -apple-system, sans-serif';
    ctx.fillText('Specialist Models in Curation Pipeline', 0, 0);
    ctx.restore();

    // Connecting trend curve across visible milestones.
    const visible = MILESTONES.filter(isVisible);
    if (visible.length > 1) {
      ctx.save();
      ctx.strokeStyle = dark ? 'rgba(158, 179, 174, 0.28)' : 'rgba(75, 93, 88, 0.25)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      visible.forEach((m, idx) => {
        const [x, y] = pointXY(m, cssW, cssH);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }

    // Draw dimmed non-matching nodes first, then active nodes.
    for (const m of MILESTONES) {
      const vis = isVisible(m);
      const [x, y] = pointXY(m, cssW, cssH);
      const r = 4.5 + (m.scaleLog / 12) * 5.2;
      const col = MODALITY_META[m.modality].color;

      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.globalAlpha = vis ? 0.88 : 0.14;
      ctx.fill();
      ctx.globalAlpha = 1.0;

      if (m.id === state.selectedId) {
        ctx.beginPath();
        ctx.arc(x, y, r + 3.5, 0, Math.PI * 2);
        ctx.strokeStyle = strongCol;
        ctx.lineWidth = 2.2;
        ctx.stroke();
      }

      if (vis) {
        ctx.font = m.id === state.selectedId
          ? 'bold 10px ui-monospace, SFMono-Regular, Menlo, monospace'
          : '9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = m.id === state.selectedId ? strongCol : textCol;
        const pos = m.labelPos || (x > cssW - 115 ? 'left' : 'right');
        let lx = x + r + 5;
        let ly = y + 3;
        if (pos === 'left') {
          ctx.textAlign = 'right';
          lx = x - r - 6;
        } else if (pos === 'above') {
          ctx.textAlign = 'center';
          lx = x;
          ly = y - r - 6;
        } else if (pos === 'below') {
          ctx.textAlign = 'center';
          lx = x;
          ly = y + r + 11;
        } else {
          ctx.textAlign = 'left';
        }
        ctx.fillText(m.short, lx, ly);
      }
    }
  }

  function renderCard() {
    const m = MILESTONES.find((item) => item.id === state.selectedId) || MILESTONES[MILESTONES.length - 1];
    titleEl.textContent = `${m.name}`;
    badgesEl.innerHTML = '';

    const bEra = document.createElement('span');
    bEra.className = 'evo-lab__badge';
    bEra.textContent = ERAS[m.era - 1].short;

    const bMod = document.createElement('span');
    bMod.className = 'evo-lab__badge';
    bMod.style.borderColor = MODALITY_META[m.modality].color;
    bMod.textContent = m.modality;

    const bYear = document.createElement('span');
    bYear.className = 'evo-lab__badge';
    bYear.textContent = String(m.year);

    badgesEl.append(bYear, bMod, bEra);

    ddEls[0].textContent = m.funnel;
    ddEls[1].textContent = m.curators;
    ddEls[2].textContent = m.paradigm;
  }

  function update() {
    draw();
    renderCard();
  }

  // Wire up modality filter pills.
  const modBtns = root.querySelectorAll('[data-evo-modality]');
  modBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.modality = btn.dataset.evoModality;
      modBtns.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      const firstMatch = MILESTONES.slice().reverse().find(isVisible);
      if (firstMatch && !isVisible(MILESTONES.find((m) => m.id === state.selectedId))) {
        state.selectedId = firstMatch.id;
      }
      update();
    });
  });

  // Wire up era filter pills.
  const eraBtns = root.querySelectorAll('[data-evo-era]');
  eraBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.era = Number(btn.dataset.evoEra);
      eraBtns.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      const firstMatch = MILESTONES.slice().reverse().find(isVisible);
      if (firstMatch && !isVisible(MILESTONES.find((m) => m.id === state.selectedId))) {
        state.selectedId = firstMatch.id;
      }
      update();
    });
  });

  // Click nearest milestone bubble.
  canvas.addEventListener('pointerdown', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let best = null;
    let bestDist = 28;
    for (const m of MILESTONES) {
      if (!isVisible(m)) continue;
      const [x, y] = pointXY(m, rect.width, rect.height);
      const d = Math.hypot(x - mx, y - my);
      if (d < bestDist) {
        bestDist = d;
        best = m;
      }
    }
    if (best) {
      state.selectedId = best.id;
      update();
    }
  });

  new ResizeObserver(() => draw()).observe(canvas);
  update();
}

if (root) {
  initialize();
}
