const root = document.getElementById('wan-lab');

const CLUSTERS = [
  { id: 0, name: 'Cinema & Realism', color: '#0b8a8f', longTail: false, count: 64, visMu: 3.95, visSd: 0.65, flowMu: 0.44, flowSd: 0.16, ocrBase: 0.04 },
  { id: 1, name: 'Wildlife & Nature', color: '#2e9e5b', longTail: false, count: 48, visMu: 3.85, visSd: 0.62, flowMu: 0.42, flowSd: 0.18, ocrBase: 0.02 },
  { id: 2, name: 'Sports & Action', color: '#e07a2f', longTail: false, count: 42, visMu: 3.30, visSd: 0.68, flowMu: 0.62, flowSd: 0.21, ocrBase: 0.08 },
  { id: 3, name: 'Interviews (Static)', color: '#7b68ee', longTail: false, count: 34, visMu: 3.70, visSd: 0.55, flowMu: 0.11, flowSd: 0.06, ocrBase: 0.09 },
  { id: 4, name: 'Animation & 3D (Tail)', color: '#d94b7a', longTail: true, count: 28, visMu: 3.15, visSd: 0.58, flowMu: 0.48, flowSd: 0.15, ocrBase: 0.05 },
  { id: 5, name: 'Bilingual Text & Signs (Tail)', color: '#2c7be5', longTail: true, count: 24, visMu: 2.85, visSd: 0.52, flowMu: 0.34, flowSd: 0.16, ocrBase: 0.24 }
];

const MOTION_TIERS = [
  { id: 1, label: 'T1 Optimal Subject', short: 'T1 Optimal', color: '#0b8a8f' },
  { id: 2, label: 'T2 Medium Motion', short: 'T2 Medium', color: '#2e9e5b' },
  { id: 3, label: 'T3 Static (Clean)', short: 'T3 Static', color: '#7b68ee' },
  { id: 4, label: 'T4 Camera-Only', short: 'T4 Camera', color: '#d49a2a' },
  { id: 5, label: 'T5 Occluded/Crowded', short: 'T5 Low-Q', color: '#d95d39' },
  { id: 6, label: 'T6 Shaky Handheld', short: 'T6 Shaky', color: '#b83232' }
];

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function buildSyntheticVideoPool() {
  const rng = mulberry32(20250326); // Wan2.1 arXiv release date seed.
  const clips = [];
  let id = 0;

  for (const cl of CLUSTERS) {
    for (let i = 0; i < cl.count; i++) {
      const visualScore = clamp(cl.visMu + randn(rng) * cl.visSd, 1.1, 4.95);
      const flow = clamp(cl.flowMu + randn(rng) * cl.flowSd, 0.02, 0.98);

      // Assign realistic Wan 6-tier motion class consistent with RAFT optical-flow magnitude.
      let motionTier;
      if (flow < 0.18) {
        motionTier = 3; // Static
      } else if (flow > 0.80) {
        motionTier = 6; // Shaky handheld
      } else if (flow > 0.68) {
        motionTier = rng() < 0.55 ? 5 : 2; // Occluded / chaotic vs medium
      } else if (flow < 0.30) {
        motionTier = rng() < 0.6 ? 4 : 2; // Camera-only pan/drone vs medium
      } else {
        motionTier = rng() < 0.62 ? 1 : 2; // Optimal vs medium subject motion
      }

      // Fundamental dimension flags (Step 1 drops ~48% of raw candidate web clips).
      const hasWatermark = rng() < 0.14;
      const hasBorder = rng() < 0.11;
      const isBlurry = rng() < (motionTier === 6 ? 0.45 : 0.16);
      const isNSFW = rng() < 0.04;
      const ocrArea = clamp(cl.ocrBase + Math.abs(randn(rng)) * 0.08, 0.0, 0.55);
      const heavyTextClutter = cl.id !== 5 && ocrArea > 0.20;
      const failsFundamental = hasWatermark || hasBorder || isBlurry || isNSFW || heavyTextClutter;

      const failReasons = [];
      if (hasWatermark) failReasons.push('watermark/logo');
      if (hasBorder) failReasons.push('letterbox border');
      if (isBlurry) failReasons.push('blur/artifact');
      if (isNSFW) failReasons.push('NSFW');
      if (heavyTextClutter) failReasons.push('OCR clutter');

      // SigLIP first-frame vs subsequent-frames temporal identity coherence (used in Wan I2V post-training).
      const siglipCoherence = clamp(
        0.88 - 0.28 * flow + (motionTier === 5 || motionTier === 6 ? -0.18 : 0) + randn(rng) * 0.06,
        0.32,
        0.98
      );

      clips.push({
        id: id++,
        clusterId: cl.id,
        cluster: cl,
        visualScore,
        flow,
        motionTier,
        ocrArea,
        failsFundamental,
        failReasons,
        siglipCoherence
      });
    }
  }
  return clips;
}

const PRESETS = {
  raw: {
    fundamental: false,
    clusterBalanced: false,
    visualCutoff: 1.0,
    keepStatic: true,
    keepCamera: true,
    dropBadMotion: false,
    siglipMin: 0.0
  },
  step1: {
    fundamental: true,
    clusterBalanced: false,
    visualCutoff: 1.0,
    keepStatic: true,
    keepCamera: true,
    dropBadMotion: false,
    siglipMin: 0.0
  },
  globalNaive: {
    fundamental: true,
    clusterBalanced: false,
    visualCutoff: 3.65,
    keepStatic: true,
    keepCamera: true,
    dropBadMotion: true,
    siglipMin: 0.0
  },
  wanPretrain: {
    fundamental: true,
    clusterBalanced: true,
    visualCutoff: 3.65,
    keepStatic: true,
    keepCamera: true,
    dropBadMotion: true,
    siglipMin: 0.0
  },
  wanPosttrain: {
    fundamental: true,
    clusterBalanced: true,
    visualCutoff: 4.15,
    keepStatic: false,
    keepCamera: true,
    dropBadMotion: true,
    siglipMin: 0.72
  }
};

function initialize() {
  const clips = buildSyntheticVideoPool();
  const scatterCanvas = root.querySelector('.wan-lab__scatter-canvas');
  const funnelCanvas = root.querySelector('.wan-lab__funnel-canvas');
  const clusterCanvas = root.querySelector('.wan-lab__cluster-canvas');

  const state = {
    preset: 'wanPretrain',
    ...PRESETS.wanPretrain,
    selectedClipId: null
  };

  // Populate legend dots.
  const legendEl = root.querySelector('.wan-lab__legend');
  CLUSTERS.forEach((cl) => {
    const span = document.createElement('span');
    span.className = 'wan-lab__legend-item';
    const dot = document.createElement('span');
    dot.className = 'wan-lab__swatch';
    dot.style.background = cl.color;
    span.append(dot, document.createTextNode(cl.name));
    legendEl.appendChild(span);
  });

  // Build readout rows.
  const readoutLabels = [
    'Surviving clips (vs. 240 raw)',
    'Long-tail cluster survival (Anim + Text)',
    'Mean expert visual score (1–5)',
    'Effective Optimal+Medium motion share',
    'Static / Shaky share in sampled batches',
    'Selected clip inspector'
  ];
  const readoutEl = root.querySelector('.wan-lab__readout');
  const readoutValues = readoutLabels.map((label) => {
    const dt = document.createElement('dt');
    const dd = document.createElement('dd');
    dt.textContent = label;
    readoutEl.append(dt, dd);
    return dd;
  });

  function evaluatePipeline() {
    // Stage 1: Fundamental filter.
    const afterStep1 = clips.filter((c) => !state.fundamental || !c.failsFundamental);

    // Stage 2: Visual quality selection — Global threshold vs. Wan's Cluster-Balanced Quota.
    const keepVisualIds = new Set();
    if (state.visualCutoff <= 1.05) {
      afterStep1.forEach((c) => keepVisualIds.add(c.id));
    } else if (!state.clusterBalanced) {
      afterStep1.forEach((c) => {
        if (c.visualScore >= state.visualCutoff) keepVisualIds.add(c.id);
      });
    } else {
      // Wan cluster-balanced quota: convert cutoff [1.0..4.5] into per-cluster top retention fraction
      // so every visual style cluster preserves its best representatives instead of vanishing!
      const keepFrac = clamp(1.0 - (state.visualCutoff - 1.0) / 4.2, 0.18, 1.0);
      for (const cl of CLUSTERS) {
        const members = afterStep1
          .filter((c) => c.clusterId === cl.id)
          .sort((a, b) => b.visualScore - a.visualScore);
        const quota = Math.max(members.length > 0 ? 2 : 0, Math.round(members.length * keepFrac));
        for (let i = 0; i < Math.min(quota, members.length); i++) {
          keepVisualIds.add(members[i].id);
        }
      }
    }
    const afterStep2 = afterStep1.filter((c) => keepVisualIds.has(c.id));

    // Stage 3 + Post-training SigLIP: Motion stratification weights & coherence gate.
    const results = new Map();
    let countAfterMotion = 0;
    let countAfterSiglip = 0;

    for (const c of clips) {
      let status = 'kept';
      let reason = 'Passed all active stages';
      let weight = 1.0;

      if (state.fundamental && c.failsFundamental) {
        status = 'dropped';
        reason = `Step 1 drop (${c.failReasons.join(', ')})`;
        weight = 0;
      } else if (!keepVisualIds.has(c.id)) {
        status = 'dropped';
        reason = state.clusterBalanced
          ? 'Step 2 drop (below cluster quota)'
          : `Step 2 drop (visual ${c.visualScore.toFixed(2)} < ${state.visualCutoff.toFixed(2)})`;
        weight = 0;
      } else {
        // Step 3 motion tier policy.
        if (state.dropBadMotion && (c.motionTier === 5 || c.motionTier === 6)) {
          status = 'dropped';
          reason = `Step 3 drop (${MOTION_TIERS[c.motionTier - 1].label})`;
          weight = 0;
        } else if (c.motionTier === 3) {
          if (!state.keepStatic) {
            status = 'dropped';
            reason = 'Step 3 drop (T3 Static excluded in SFT)';
            weight = 0;
          } else if (state.dropBadMotion) {
            weight = 0.2;
            reason = 'Kept · T3 Static down-sampled (0.20×)';
          }
        } else if (c.motionTier === 4) {
          if (!state.keepCamera) {
            status = 'dropped';
            reason = 'Step 3 drop (T4 Camera-only excluded)';
            weight = 0;
          } else if (state.dropBadMotion) {
            weight = 0.35;
            reason = 'Kept · T4 Camera-only down-sampled (0.35×)';
          }
        } else if (c.motionTier === 1 && state.dropBadMotion) {
          weight = 1.25;
          reason = 'Kept · T1 Optimal motion prioritized (1.25×)';
        }

        if (status === 'kept') {
          countAfterMotion++;
          if (state.siglipMin > 0 && c.siglipCoherence < state.siglipMin) {
            status = 'dropped';
            reason = `I2V SigLIP drop (${c.siglipCoherence.toFixed(2)} < ${state.siglipMin.toFixed(2)})`;
            weight = 0;
          } else {
            countAfterSiglip++;
          }
        }
      }
      results.set(c.id, { status, reason, weight });
    }

    return {
      results,
      stageCounts: [clips.length, afterStep1.length, afterStep2.length, countAfterMotion, countAfterSiglip]
    };
  }

  function isDarkMode() {
    return document.documentElement.classList.contains('theme-dark')
      || (!document.documentElement.classList.contains('theme-light')
        && window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
  }

  const PLOT = { padL: 44, padR: 16, padT: 24, padB: 34 };

  function clipToCanvasXY(c, w, h) {
    const plotW = w - PLOT.padL - PLOT.padR;
    const plotH = h - PLOT.padT - PLOT.padB;
    const x = PLOT.padL + c.flow * plotW;
    const y = PLOT.padT + (1 - (c.visualScore - 1.0) / 4.0) * plotH;
    return [x, y];
  }

  function drawScatter(evalData) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = scatterCanvas.clientWidth || 640;
    const cssH = Math.round(cssW * 0.52);
    scatterCanvas.width = Math.round(cssW * dpr);
    scatterCanvas.height = Math.round(cssH * dpr);
    const ctx = scatterCanvas.getContext('2d');
    ctx.scale(dpr, dpr);

    const dark = isDarkMode();
    const bg = dark ? '#141c1b' : '#f4f8f7';
    const gridCol = dark ? 'rgba(158, 179, 174, 0.16)' : 'rgba(75, 93, 88, 0.14)';
    const textCol = dark ? '#9eb3ae' : '#3a4b47';

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, cssW, cssH);

    const plotW = cssW - PLOT.padL - PLOT.padR;
    const plotH = cssH - PLOT.padT - PLOT.padB;

    // Shaded RAFT motion zones along X axis.
    const zones = [
      { x0: 0.0, x1: 0.18, label: 'T3 Static', fill: dark ? 'rgba(123,104,238,0.10)' : 'rgba(123,104,238,0.08)' },
      { x0: 0.18, x1: 0.30, label: 'T4 Cam', fill: dark ? 'rgba(212,154,42,0.08)' : 'rgba(212,154,42,0.07)' },
      { x0: 0.30, x1: 0.68, label: 'T1–T2 Optimal & Medium Motion', fill: dark ? 'rgba(11,138,143,0.09)' : 'rgba(11,138,143,0.07)' },
      { x0: 0.68, x1: 0.80, label: 'T5 Low-Q', fill: dark ? 'rgba(217,93,57,0.10)' : 'rgba(217,93,57,0.08)' },
      { x0: 0.80, x1: 1.0, label: 'T6 Shaky', fill: dark ? 'rgba(184,50,50,0.13)' : 'rgba(184,50,50,0.10)' }
    ];
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    for (const z of zones) {
      const zx = PLOT.padL + z.x0 * plotW;
      const zw = (z.x1 - z.x0) * plotW;
      ctx.fillStyle = z.fill;
      ctx.fillRect(zx, PLOT.padT, zw, plotH);
      ctx.fillStyle = textCol;
      ctx.fillText(z.label, zx + zw * 0.5, PLOT.padT - 8);
    }

    // Horizontal grid lines for visual score 1..5.
    ctx.strokeStyle = gridCol;
    ctx.lineWidth = 1;
    ctx.textAlign = 'right';
    for (let s = 1; s <= 5; s++) {
      const y = PLOT.padT + (1 - (s - 1) / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(PLOT.padL, y);
      ctx.lineTo(PLOT.padL + plotW, y);
      ctx.stroke();
      ctx.fillStyle = textCol;
      ctx.fillText(s.toFixed(0), PLOT.padL - 7, y + 3);
    }

    // Visual cutoff threshold line (only shown as a flat line in Global mode; dashed note in Cluster mode).
    if (state.visualCutoff > 1.05) {
      const cy = PLOT.padT + (1 - (state.visualCutoff - 1) / 4) * plotH;
      ctx.save();
      ctx.strokeStyle = state.clusterBalanced ? 'rgba(34, 178, 184, 0.65)' : '#d95d39';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(PLOT.padL, cy);
      ctx.lineTo(PLOT.padL + plotW, cy);
      ctx.stroke();
      ctx.restore();
    }

    // Axis labels.
    ctx.fillStyle = textCol;
    ctx.font = '11px system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('RAFT Optical-Flow Motion Magnitude →', PLOT.padL + plotW * 0.5, cssH - 9);
    ctx.save();
    ctx.translate(13, PLOT.padT + plotH * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Expert Visual Score (1–5)', 0, 0);
    ctx.restore();

    // Draw dropped clips first, then surviving clips on top.
    for (const c of clips) {
      const r = evalData.results.get(c.id);
      if (r.status === 'kept') continue;
      const [x, y] = clipToCanvasXY(c, cssW, cssH);
      ctx.beginPath();
      ctx.arc(x, y, 2.7, 0, Math.PI * 2);
      ctx.fillStyle = dark ? 'rgba(158, 179, 174, 0.16)' : 'rgba(75, 93, 88, 0.17)';
      ctx.fill();
    }

    for (const c of clips) {
      const r = evalData.results.get(c.id);
      if (r.status !== 'kept') continue;
      const [x, y] = clipToCanvasXY(c, cssW, cssH);
      const rad = 2.6 + Math.sqrt(r.weight) * 2.5;
      ctx.beginPath();
      ctx.arc(x, y, rad, 0, Math.PI * 2);
      ctx.fillStyle = c.cluster.color;
      ctx.globalAlpha = r.weight < 0.5 ? 0.58 : 0.92;
      ctx.fill();
      ctx.globalAlpha = 1.0;
      if (c.cluster.longTail) {
        ctx.lineWidth = 1.2;
        ctx.strokeStyle = dark ? '#ffffff' : '#162220';
        ctx.stroke();
      }
    }

    // Highlight selected clip.
    if (state.selectedClipId !== null) {
      const sel = clips[state.selectedClipId];
      if (sel) {
        const [x, y] = clipToCanvasXY(sel, cssW, cssH);
        ctx.beginPath();
        ctx.arc(x, y, 8.5, 0, Math.PI * 2);
        ctx.strokeStyle = dark ? '#ffffff' : '#162220';
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }
  }

  function drawFunnel(stageCounts) {
    const w = funnelCanvas.width;
    const h = funnelCanvas.height;
    const ctx = funnelCanvas.getContext('2d');
    const dark = isDarkMode();
    ctx.fillStyle = dark ? '#141c1b' : '#f7faf9';
    ctx.fillRect(0, 0, w, h);

    const labels = ['Raw pool', '1. Fundamental', '2. Visual Q', '3. Motion', '4. I2V SigLIP'];
    const colors = ['#78908c', '#4f9ea1', '#087e83', '#2e9e5b', '#2c7be5'];
    const total = stageCounts[0];
    const rowH = (h - 14) / labels.length;

    ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
    for (let i = 0; i < labels.length; i++) {
      const y = 7 + i * rowH;
      const pct = (stageCounts[i] / total) * 100;
      const barMaxW = w - 150;
      const bw = Math.max(2, (stageCounts[i] / total) * barMaxW);

      ctx.fillStyle = dark ? '#b8cbc7' : '#2a3a36';
      ctx.textAlign = 'left';
      ctx.fillText(labels[i], 6, y + 14);

      ctx.fillStyle = colors[i];
      ctx.fillRect(104, y + 4, bw, rowH - 9);

      ctx.fillStyle = dark ? '#e6efed' : '#162220';
      ctx.textAlign = 'right';
      ctx.fillText(`${pct.toFixed(0)}%`, w - 6, y + 14);
    }
  }

  function drawClusterRetention(evalData) {
    const w = clusterCanvas.width;
    const h = clusterCanvas.height;
    const ctx = clusterCanvas.getContext('2d');
    const dark = isDarkMode();
    ctx.fillStyle = dark ? '#141c1b' : '#f7faf9';
    ctx.fillRect(0, 0, w, h);

    const rowH = (h - 14) / CLUSTERS.length;
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';

    CLUSTERS.forEach((cl, idx) => {
      const y = 7 + idx * rowH;
      const members = clips.filter((c) => c.clusterId === cl.id);
      const kept = members.filter((c) => evalData.results.get(c.id).status === 'kept');
      const pct = (kept.length / members.length) * 100;
      const barMaxW = w - 134;
      const bw = Math.max(kept.length > 0 ? 2 : 0, (kept.length / members.length) * barMaxW);

      ctx.fillStyle = dark ? '#b8cbc7' : '#2a3a36';
      ctx.textAlign = 'left';
      ctx.fillText(cl.name.slice(0, 14), 5, y + 12);

      ctx.fillStyle = cl.color;
      ctx.fillRect(94, y + 3, bw, rowH - 7);

      ctx.fillStyle = dark ? '#e6efed' : '#162220';
      ctx.textAlign = 'right';
      ctx.fillText(`${pct.toFixed(0)}%`, w - 5, y + 12);
    });
  }

  function update() {
    root.querySelector('#wan-visual').value = state.visualCutoff;
    root.querySelector('#wan-visual-value').textContent = state.visualCutoff.toFixed(2);
    root.querySelector('#wan-siglip').value = state.siglipMin;
    root.querySelector('#wan-siglip-value').textContent = state.siglipMin.toFixed(2);
    root.querySelector('#wan-fundamental').checked = state.fundamental;
    root.querySelector('#wan-cluster-balanced').checked = state.clusterBalanced;
    root.querySelector('#wan-keep-static').checked = state.keepStatic;
    root.querySelector('#wan-keep-camera').checked = state.keepCamera;
    root.querySelector('#wan-drop-bad-motion').checked = state.dropBadMotion;

    const evalData = evaluatePipeline();
    const kept = clips.filter((c) => evalData.results.get(c.id).status === 'kept');
    const totalWeight = kept.reduce((acc, c) => acc + evalData.results.get(c.id).weight, 0);

    const tailAll = clips.filter((c) => c.cluster.longTail);
    const tailKept = tailAll.filter((c) => evalData.results.get(c.id).status === 'kept');
    const tailPct = (tailKept.length / tailAll.length) * 100;

    const meanVis = totalWeight > 0
      ? kept.reduce((acc, c) => acc + c.visualScore * evalData.results.get(c.id).weight, 0) / totalWeight
      : 0;

    const optMedShare = totalWeight > 0
      ? (kept.filter((c) => c.motionTier === 1 || c.motionTier === 2)
        .reduce((acc, c) => acc + evalData.results.get(c.id).weight, 0) / totalWeight) * 100
      : 0;

    const staticShare = totalWeight > 0
      ? (kept.filter((c) => c.motionTier === 3)
        .reduce((acc, c) => acc + evalData.results.get(c.id).weight, 0) / totalWeight) * 100
      : 0;

    const shakyShare = totalWeight > 0
      ? (kept.filter((c) => c.motionTier === 5 || c.motionTier === 6)
        .reduce((acc, c) => acc + evalData.results.get(c.id).weight, 0) / totalWeight) * 100
      : 0;

    readoutValues[0].textContent = `${kept.length} / ${clips.length} (${((kept.length / clips.length) * 100).toFixed(1)}%)`;
    readoutValues[1].textContent = `${tailKept.length} / ${tailAll.length} (${tailPct.toFixed(1)}%) ${state.clusterBalanced ? '[protected]' : '[unprotected]'}`;
    readoutValues[2].textContent = `${meanVis.toFixed(2)} / 5.00`;
    readoutValues[3].textContent = `${optMedShare.toFixed(1)}% weighted batch share`;
    readoutValues[4].textContent = `Static ${staticShare.toFixed(1)}% · Occluded/Shaky ${shakyShare.toFixed(1)}%`;

    if (state.selectedClipId !== null) {
      const sel = clips[state.selectedClipId];
      const res = evalData.results.get(sel.id);
      readoutValues[5].textContent =
        `${sel.cluster.name} · Vis ${sel.visualScore.toFixed(2)} · ${MOTION_TIERS[sel.motionTier - 1].short} · SigLIP ${sel.siglipCoherence.toFixed(2)} → ${res.reason}`;
    } else {
      readoutValues[5].textContent = 'Click any dot in the scatter plot to inspect a clip';
    }

    drawScatter(evalData);
    drawFunnel(evalData.stageCounts);
    drawClusterRetention(evalData);
  }

  // Wire up preset buttons.
  const presetBtns = root.querySelectorAll('[data-wan-preset]');
  presetBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.wanPreset;
      if (!PRESETS[key]) return;
      state.preset = key;
      Object.assign(state, PRESETS[key]);
      presetBtns.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      update();
    });
  });

  function clearPresetHighlight() {
    state.preset = 'custom';
    presetBtns.forEach((b) => b.setAttribute('aria-pressed', 'false'));
  }

  root.querySelector('#wan-visual').addEventListener('input', (e) => {
    state.visualCutoff = Number(e.target.value);
    clearPresetHighlight();
    update();
  });
  root.querySelector('#wan-siglip').addEventListener('input', (e) => {
    state.siglipMin = Number(e.target.value);
    clearPresetHighlight();
    update();
  });
  [
    ['wan-fundamental', 'fundamental'],
    ['wan-cluster-balanced', 'clusterBalanced'],
    ['wan-keep-static', 'keepStatic'],
    ['wan-keep-camera', 'keepCamera'],
    ['wan-drop-bad-motion', 'dropBadMotion']
  ].forEach(([id, key]) => {
    root.querySelector(`#${id}`).addEventListener('change', (e) => {
      state[key] = e.target.checked;
      clearPresetHighlight();
      update();
    });
  });

  // Click to inspect nearest clip dot.
  scatterCanvas.addEventListener('pointerdown', (e) => {
    const rect = scatterCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let bestId = null;
    let bestDist = 20;
    for (const c of clips) {
      const [x, y] = clipToCanvasXY(c, rect.width, rect.height);
      const d = Math.hypot(x - mx, y - my);
      if (d < bestDist) {
        bestDist = d;
        bestId = c.id;
      }
    }
    state.selectedClipId = bestId;
    update();
  });

  new ResizeObserver(() => update()).observe(scatterCanvas);
  update();
}

if (root) {
  initialize();
}
