const root = document.getElementById('sh-lab');

if (root) {
  initialize().catch((error) => {
    const status = root.querySelector('[role="status"]');
    if (status) {
      status.hidden = false;
      status.textContent =
        'The 3D Spherical Harmonics lab could not load. WebGL and access to the Three.js CDN are required. The article and equations below remain available.';
    }
    console.error('SH lab:', error);
  });
}

const PI = Math.PI;
const TWO_PI = Math.PI * 2;

// Real orthonormal Spherical Harmonics basis metadata for bands l = 0, 1, 2, 3 (16 functions).
// Convention matches Ramamoorthi & Hanrahan (2001) and our IBL lab (z = zonal axis for m = 0).
const SH_BASIS_META = [
  { idx: 0, l: 0, m: 0, name: 'Y(0, 0)', formula: '0.2821', exact: '1/(2√π)', aL: 'π ≈ 3.1416' },
  { idx: 1, l: 1, m: -1, name: 'Y(1, -1)', formula: '0.4886 · y', exact: '√(3/4π) · y', aL: '2π/3 ≈ 2.0944' },
  { idx: 2, l: 1, m: 0, name: 'Y(1, 0)', formula: '0.4886 · z', exact: '√(3/4π) · z', aL: '2π/3 ≈ 2.0944' },
  { idx: 3, l: 1, m: 1, name: 'Y(1, +1)', formula: '0.4886 · x', exact: '√(3/4π) · x', aL: '2π/3 ≈ 2.0944' },
  { idx: 4, l: 2, m: -2, name: 'Y(2, -2)', formula: '1.0925 · xy', exact: '√(15/4π) · xy', aL: 'π/4 ≈ 0.7854' },
  { idx: 5, l: 2, m: -1, name: 'Y(2, -1)', formula: '1.0925 · yz', exact: '√(15/4π) · yz', aL: 'π/4 ≈ 0.7854' },
  { idx: 6, l: 2, m: 0, name: 'Y(2, 0)', formula: '0.3154 · (3z² − 1)', exact: '√(5/16π) · (3z² − 1)', aL: 'π/4 ≈ 0.7854' },
  { idx: 7, l: 2, m: 1, name: 'Y(2, +1)', formula: '1.0925 · xz', exact: '√(15/4π) · xz', aL: 'π/4 ≈ 0.7854' },
  { idx: 8, l: 2, m: 2, name: 'Y(2, +2)', formula: '0.5463 · (x² − y²)', exact: '√(15/16π) · (x² − y²)', aL: 'π/4 ≈ 0.7854' },
  { idx: 9, l: 3, m: -3, name: 'Y(3, -3)', formula: '0.5900 · y(3x² − y²)', exact: '√(35/32π) · y(3x² − y²)', aL: '0 (vanishes!)' },
  { idx: 10, l: 3, m: -2, name: 'Y(3, -2)', formula: '2.8906 · xyz', exact: '√(105/4π) · xyz', aL: '0 (vanishes!)' },
  { idx: 11, l: 3, m: -1, name: 'Y(3, -1)', formula: '0.4570 · y(5z² − 1)', exact: '√(21/32π) · y(5z² − 1)', aL: '0 (vanishes!)' },
  { idx: 12, l: 3, m: 0, name: 'Y(3, 0)', formula: '0.3732 · z(5z² − 3)', exact: '√(7/16π) · z(5z² − 3)', aL: '0 (vanishes!)' },
  { idx: 13, l: 3, m: 1, name: 'Y(3, +1)', formula: '0.4570 · x(5z² − 1)', exact: '√(21/32π) · x(5z² − 1)', aL: '0 (vanishes!)' },
  { idx: 14, l: 3, m: 2, name: 'Y(3, +2)', formula: '1.4453 · z(x² − y²)', exact: '√(105/16π) · z(x² − y²)', aL: '0 (vanishes!)' },
  { idx: 15, l: 3, m: 3, name: 'Y(3, +3)', formula: '0.5900 · x(x² − 3y²)', exact: '√(35/32π) · x(x² − 3y²)', aL: '0 (vanishes!)' }
];

// Clamped-cosine convolution eigenvalues A_l per basis index.
const COSINE_EIGENVALUES = [
  PI,
  (2 * PI) / 3, (2 * PI) / 3, (2 * PI) / 3,
  PI / 4, PI / 4, PI / 4, PI / 4, PI / 4,
  0, 0, 0, 0, 0, 0, 0
];

const BAND_COUNTS = [1, 4, 9, 16];

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function mix(a, b, t) {
  return a + (b - a) * t;
}

function normalize3(x, y, z) {
  const inv = 1 / (Math.hypot(x, y, z) || 1);
  return [x * inv, y * inv, z * inv];
}

function acesToneMap(x) {
  const v = Math.max(0, x);
  return clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), 0, 1);
}

function encodeSRGB(linear) {
  const c = clamp(linear, 0, 1);
  return c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055;
}

function evalSH16(x, y, z) {
  const x2 = x * x;
  const y2 = y * y;
  const z2 = z * z;
  return [
    0.28209479177387814,
    0.4886025119029199 * y,
    0.4886025119029199 * z,
    0.4886025119029199 * x,
    1.0925484305920792 * x * y,
    1.0925484305920792 * y * z,
    0.31539156525252005 * (3 * z2 - 1),
    1.0925484305920792 * x * z,
    0.5462742152960396 * (x2 - y2),
    0.5900435899266435 * y * (3 * x2 - y2),
    2.890611442640554 * x * y * z,
    0.4570457994644658 * y * (5 * z2 - 1),
    0.3731763325901154 * z * (5 * z2 - 3),
    0.4570457994644658 * x * (5 * z2 - 1),
    1.445305721320277 * z * (x2 - y2),
    0.5900435899266435 * x * (x2 - 3 * y2)
  ];
}

function equirectUVToDir(u, v) {
  const phi = (u - 0.5) * TWO_PI;
  const theta = v * PI;
  const sinT = Math.sin(theta);
  return [sinT * Math.sin(phi), Math.cos(theta), sinT * Math.cos(phi)];
}

function softbox(dx, dy, dz, centerDir, halfU, halfV, feather, color, intensity) {
  const cx = centerDir[0];
  const cy = centerDir[1];
  const cz = centerDir[2];
  const dot = dx * cx + dy * cy + dz * cz;
  if (dot <= 0.05) return [0, 0, 0];

  const upX = Math.abs(cy) < 0.95 ? 0 : 1;
  const upY = Math.abs(cy) < 0.95 ? 1 : 0;
  const upZ = 0;

  let tx = upY * cz - upZ * cy;
  let ty = upZ * cx - upX * cz;
  let tz = upX * cy - upY * cx;
  const tLen = Math.hypot(tx, ty, tz) || 1;
  tx /= tLen; ty /= tLen; tz /= tLen;

  const bx = cy * tz - cz * ty;
  const by = cz * tx - cx * tz;
  const bz = cx * ty - cy * tx;

  const uProj = (dx * tx + dy * ty + dz * tz) / dot;
  const vProj = (dx * bx + dy * by + dz * bz) / dot;

  const m = (1 - smoothstep(halfU, halfU + feather, Math.abs(uProj)))
    * (1 - smoothstep(halfV, halfV + feather, Math.abs(vProj))) * intensity;
  return [color[0] * m, color[1] * m, color[2] * m];
}

const STUDIO_KEY = normalize3(-0.46, 0.72, 0.52);
const STUDIO_FILL = normalize3(0.76, 0.24, 0.60);
const STUDIO_RIM = normalize3(0.42, 0.44, -0.79);
const SUNSET_SUN = normalize3(-0.52, 0.28, 0.81);
const NEON_CYAN = normalize3(-0.74, 0.18, 0.65);
const NEON_MAGENTA = normalize3(0.72, 0.26, 0.64);
const NEON_AMBER = normalize3(-0.14, 0.80, -0.58);
const SPOT_DIR = normalize3(0.42, 0.64, 0.64);

function evaluateSignal(signalId, dx, dy, dz) {
  let r = 0;
  let g = 0;
  let b = 0;

  if (signalId === 'studio') {
    const horizon = Math.exp(-Math.abs(dy) * 5.0);
    const upper = smoothstep(-0.08, 0.65, dy);
    r = mix(0.035, 0.07, upper) + 0.065 * horizon;
    g = mix(0.038, 0.078, upper) + 0.07 * horizon;
    b = mix(0.045, 0.09, upper) + 0.08 * horizon;

    const k = softbox(dx, dy, dz, STUDIO_KEY, 0.34, 0.24, 0.08, [1.05, 0.98, 0.9], 6.5);
    const f = softbox(dx, dy, dz, STUDIO_FILL, 0.22, 0.42, 0.09, [0.55, 0.82, 1.2], 3.8);
    const rm = softbox(dx, dy, dz, STUDIO_RIM, 0.42, 0.12, 0.06, [1.25, 0.84, 0.52], 4.5);
    r += k[0] + f[0] + rm[0];
    g += k[1] + f[1] + rm[1];
    b += k[2] + f[2] + rm[2];
  } else if (signalId === 'sunset') {
    const sunDot = Math.max(0, dx * SUNSET_SUN[0] + dy * SUNSET_SUN[1] + dz * SUNSET_SUN[2]);
    if (dy >= 0) {
      const t = Math.pow(dy, 0.52);
      const hGlow = Math.exp(-dy * 4.5);
      r = mix(1.2, 0.045, t) + 0.4 * hGlow * sunDot * sunDot;
      g = mix(0.56, 0.14, t) + 0.2 * hGlow * sunDot * sunDot;
      b = mix(0.3, 0.48, t) + 0.06 * hGlow;
    } else {
      const gFade = Math.exp(dy * 5.0);
      r = mix(0.08, 0.32, gFade);
      g = mix(0.065, 0.19, gFade);
      b = mix(0.06, 0.14, gFade);
    }
    const sun = Math.pow(sunDot, 12) * 1.4 + Math.pow(sunDot, 70) * 5.0 + smoothstep(0.985, 0.996, sunDot) * 14.0;
    r += sun * 1.05;
    g += sun * 0.78;
    b += sun * 0.44;
  } else if (signalId === 'neon') {
    if (dy >= 0) {
      const t = Math.pow(dy, 0.6);
      r = mix(0.055, 0.015, t);
      g = mix(0.042, 0.024, t);
      b = mix(0.095, 0.068, t);
    } else {
      const wet = Math.exp(dy * 3.5);
      r = 0.025 + smoothstep(-0.1, 0.8, dx) * wet * 0.22;
      g = 0.028 + smoothstep(-0.1, 0.8, -dx) * wet * 0.2;
      b = 0.042 + wet * 0.2;
    }
    const cSign = softbox(dx, dy, dz, NEON_CYAN, 0.18, 0.44, 0.08, [0.1, 0.96, 1.2], 7.0);
    const mSign = softbox(dx, dy, dz, NEON_MAGENTA, 0.36, 0.16, 0.08, [1.2, 0.14, 0.82], 6.8);
    const aLamp = softbox(dx, dy, dz, NEON_AMBER, 0.22, 0.22, 0.1, [1.25, 0.72, 0.2], 5.5);
    r += cSign[0] + mSign[0] + aLamp[0];
    g += cSign[1] + mSign[1] + aLamp[1];
    b += cSign[2] + mSign[2] + aLamp[2];
  } else {
    // Sharp warm spotlight + dark cool ambient: highlights Gibbs ringing vs. cosine smoothing!
    const d = Math.max(0, dx * SPOT_DIR[0] + dy * SPOT_DIR[1] + dz * SPOT_DIR[2]);
    const lobe = Math.pow(d, 36) * 8.5 + smoothstep(0.955, 0.985, d) * 4.5;
    r = 0.03 + lobe * 1.05;
    g = 0.04 + lobe * 0.82;
    b = 0.07 + lobe * 0.48;
  }

  return [r, g, b];
}

function buildSignalPackage(THREE, signalId) {
  // 1. Sample base equirectangular HDR radiance on a 96 x 48 grid.
  const radW = 96;
  const radH = 48;
  const radFloat = new Float32Array(radW * radH * 4);
  const shRad = Array.from({ length: 16 }, () => [0, 0, 0]);

  const dTheta = PI / radH;
  const dPhi = TWO_PI / radW;
  let totalRadEnergy = 0;

  for (let y = 0; y < radH; y++) {
    const v = (y + 0.5) / radH;
    const theta = v * PI;
    const dOmega = Math.sin(theta) * dTheta * dPhi;
    for (let x = 0; x < radW; x++) {
      const u = (x + 0.5) / radW;
      const dir = equirectUVToDir(u, v);
      const rgb = evaluateSignal(signalId, dir[0], dir[1], dir[2]);
      const idx = (y * radW + x) * 4;
      radFloat[idx] = rgb[0];
      radFloat[idx + 1] = rgb[1];
      radFloat[idx + 2] = rgb[2];
      radFloat[idx + 3] = 1;

      totalRadEnergy += (rgb[0] * rgb[0] + rgb[1] * rgb[1] + rgb[2] * rgb[2]) * dOmega;

      const basis = evalSH16(dir[0], dir[1], dir[2]);
      for (let k = 0; k < 16; k++) {
        const w = basis[k] * dOmega;
        shRad[k][0] += rgb[0] * w;
        shRad[k][1] += rgb[1] * w;
        shRad[k][2] += rgb[2] * w;
      }
    }
  }

  // 2. Cosine-convolved SH irradiance coefficients E_{lm} = A_l * L_{lm}.
  const shIrr = shRad.map((c, k) => [
    c[0] * COSINE_EIGENVALUES[k],
    c[1] * COSINE_EIGENVALUES[k],
    c[2] * COSINE_EIGENVALUES[k]
  ]);

  // 3. Exact brute-force hemisphere integral E(n) on a 48 x 24 grid (using 48 x 24 integration grid).
  const irrW = 48;
  const irrH = 24;
  const irrFloat = new Float32Array(irrW * irrH * 4);
  const dirs = [];
  const srcRgb = [];
  const srcW = [];
  const dT2 = PI / irrH;
  const dP2 = TWO_PI / irrW;

  for (let y = 0; y < irrH; y++) {
    const v = (y + 0.5) / irrH;
    const theta = v * PI;
    const dOmega = Math.sin(theta) * dT2 * dP2;
    for (let x = 0; x < irrW; x++) {
      const u = (x + 0.5) / irrW;
      const d = equirectUVToDir(u, v);
      dirs.push(d);
      srcRgb.push(evaluateSignal(signalId, d[0], d[1], d[2]));
      srcW.push(dOmega);
    }
  }

  let totalIrrEnergy = 0;
  for (let i = 0; i < dirs.length; i++) {
    const n = dirs[i];
    let er = 0;
    let eg = 0;
    let eb = 0;
    for (let j = 0; j < dirs.length; j++) {
      const l = dirs[j];
      const ndl = n[0] * l[0] + n[1] * l[1] + n[2] * l[2];
      if (ndl > 0) {
        const w = ndl * srcW[j];
        er += srcRgb[j][0] * w;
        eg += srcRgb[j][1] * w;
        eb += srcRgb[j][2] * w;
      }
    }
    const o = i * 4;
    irrFloat[o] = er;
    irrFloat[o + 1] = eg;
    irrFloat[o + 2] = eb;
    irrFloat[o + 3] = 1;
    totalIrrEnergy += (er * er + eg * eg + eb * eb) * srcW[i];
  }

  // 4. Precompute exact RMSE and % L2 energy captured for each band cap L = 0, 1, 2, 3.
  const radStats = [];
  const irrStats = [];

  for (let maxL = 0; maxL <= 3; maxL++) {
    const count = BAND_COUNTS[maxL];

    let radErrSq = 0;
    let radCaptured = 0;
    for (let k = 0; k < count; k++) {
      radCaptured += shRad[k][0] ** 2 + shRad[k][1] ** 2 + shRad[k][2] ** 2;
    }
    for (let y = 0; y < radH; y++) {
      const v = (y + 0.5) / radH;
      const dOmega = Math.sin(v * PI) * dTheta * dPhi;
      for (let x = 0; x < radW; x++) {
        const u = (x + 0.5) / radW;
        const d = equirectUVToDir(u, v);
        const basis = evalSH16(d[0], d[1], d[2]);
        let rr = 0; let rg = 0; let rb = 0;
        for (let k = 0; k < count; k++) {
          rr += shRad[k][0] * basis[k];
          rg += shRad[k][1] * basis[k];
          rb += shRad[k][2] * basis[k];
        }
        const idx = (y * radW + x) * 4;
        const dr = rr - radFloat[idx];
        const dg = rg - radFloat[idx + 1];
        const db = rb - radFloat[idx + 2];
        radErrSq += (dr * dr + dg * dg + db * db) * dOmega;
      }
    }
    radStats.push({
      rmse: Math.sqrt(radErrSq / (4 * PI * 3)),
      energyPct: totalRadEnergy > 0 ? clamp((1 - radErrSq / totalRadEnergy) * 100, 0, 100) : 100
    });

    let irrErrSq = 0;
    let irrCaptured = 0;
    for (let k = 0; k < count; k++) {
      irrCaptured += shIrr[k][0] ** 2 + shIrr[k][1] ** 2 + shIrr[k][2] ** 2;
    }
    for (let i = 0; i < dirs.length; i++) {
      const d = dirs[i];
      const basis = evalSH16(d[0], d[1], d[2]);
      let er = 0; let eg = 0; let eb = 0;
      for (let k = 0; k < count; k++) {
        er += shIrr[k][0] * basis[k];
        eg += shIrr[k][1] * basis[k];
        eb += shIrr[k][2] * basis[k];
      }
      const o = i * 4;
      const dr = er - irrFloat[o];
      const dg = eg - irrFloat[o + 1];
      const db = eb - irrFloat[o + 2];
      irrErrSq += (dr * dr + dg * dg + db * db) * srcW[i];
    }
    irrStats.push({
      rmse: Math.sqrt(irrErrSq / (4 * PI * 3)),
      energyPct: totalIrrEnergy > 0 ? clamp((1 - irrErrSq / totalIrrEnergy) * 100, 0, 100) : 100
    });
  }

  // 5. Upload HalfFloat DataTextures for exact target rendering in WebGL2.
  function makeHalfFloatTex(buf, w, h) {
    const half = new Uint16Array(buf.length);
    for (let i = 0; i < buf.length; i++) {
      half[i] = THREE.DataUtils.toHalfFloat(buf[i]);
    }
    const tex = new THREE.DataTexture(half, w, h, THREE.RGBAFormat, THREE.HalfFloatType);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.flipY = false;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;
    return tex;
  }

  return {
    radW, radH, radFloat, radTex: makeHalfFloatTex(radFloat, radW, radH),
    irrW, irrH, irrFloat, irrTex: makeHalfFloatTex(irrFloat, irrW, irrH),
    shRad, shIrr, radStats, irrStats
  };
}

async function initialize() {
  const THREE = await import('https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js');

  const viewport = root.querySelector('.sh-lab__viewport');
  const status = root.querySelector('[role="status"]');
  const basisPanel = root.querySelector('#sh-basis-panel');
  const signalPanel = root.querySelector('#sh-signal-panel');
  const spectrumCanvas = root.querySelector('.sh-lab__spectrum-canvas');
  const compareCanvas = root.querySelector('.sh-lab__compare-canvas');

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.domElement.setAttribute('aria-label', 'Interactive 3D Spherical Harmonics visualization; drag to rotate');
  renderer.domElement.setAttribute('role', 'img');
  viewport.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 16 / 10, 0.1, 40);

  const pivot = new THREE.Group();
  scene.add(pivot);

  // Subtle X (red), Y (green), Z (blue) reference axes.
  function makeAxis(dir, color) {
    const geom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-dir[0] * 1.45, -dir[1] * 1.45, -dir[2] * 1.45),
      new THREE.Vector3(dir[0] * 1.45, dir[1] * 1.45, dir[2] * 1.45)
    ]);
    return new THREE.Line(geom, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.45 }));
  }
  const axesGroup = new THREE.Group();
  axesGroup.add(makeAxis([1, 0, 0], 0xd94b4b));
  axesGroup.add(makeAxis([0, 1, 0], 0x2e9e5b));
  axesGroup.add(makeAxis([0, 0, 1], 0x2c7be5));
  pivot.add(axesGroup);

  const signalCache = new Map();
  function getSignalPackage(id) {
    if (!signalCache.has(id)) {
      signalCache.set(id, buildSignalPackage(THREE, id));
    }
    return signalCache.get(id);
  }

  const state = {
    mode: 'basis', // 'basis' | 'radiance' | 'irradiance'
    basisIdx: 6,   // Y(2, 0) hourglass + ring
    lobeMorph: 1.0, // 1.0 = 3D |Y_lm| lobes, 0.0 = unit sphere colored by sign
    signalId: 'studio',
    maxBand: 2,
    showExact: false,
    yaw: 0.62,
    pitch: 0.36
  };

  let activePkg = getSignalPackage(state.signalId);

  const shUniforms = Array.from({ length: 16 }, () => new THREE.Vector3());

  const uniforms = {
    uMode: { value: 0 }, // 0: basis, 1: SH reconstruct, 2: exact texture
    uBasisIdx: { value: state.basisIdx },
    uLobeMorph: { value: state.lobeMorph },
    uMaxCount: { value: BAND_COUNTS[state.maxBand] },
    uScale: { value: 1.0 },
    uSH: { value: shUniforms },
    uTargetTex: { value: activePkg.radTex }
  };

  const material = new THREE.ShaderMaterial({
    uniforms,
    side: THREE.DoubleSide,
    vertexShader: `
      uniform int uMode;
      uniform int uBasisIdx;
      uniform float uLobeMorph;

      varying vec3 vDir;
      varying float vBasisVal;
      varying vec3 vViewNormal;

      float evalBasis(int idx, vec3 d) {
        float x = d.x, y = d.y, z = d.z;
        float x2 = x * x, y2 = y * y, z2 = z * z;
        if (idx == 0) return 0.28209479;
        if (idx == 1) return 0.48860251 * y;
        if (idx == 2) return 0.48860251 * z;
        if (idx == 3) return 0.48860251 * x;
        if (idx == 4) return 1.09254843 * x * y;
        if (idx == 5) return 1.09254843 * y * z;
        if (idx == 6) return 0.31539157 * (3.0 * z2 - 1.0);
        if (idx == 7) return 1.09254843 * x * z;
        if (idx == 8) return 0.54627422 * (x2 - y2);
        if (idx == 9) return 0.59004359 * y * (3.0 * x2 - y2);
        if (idx == 10) return 2.89061144 * x * y * z;
        if (idx == 11) return 0.45704580 * y * (5.0 * z2 - 1.0);
        if (idx == 12) return 0.37317633 * z * (5.0 * z2 - 3.0);
        if (idx == 13) return 0.45704580 * x * (5.0 * z2 - 1.0);
        if (idx == 14) return 1.44530572 * z * (x2 - y2);
        return 0.59004359 * x * (x2 - 3.0 * y2);
      }

      vec3 displacedPos(vec3 dir) {
        if (uMode != 0) return dir;
        float val = evalBasis(uBasisIdx, dir);
        float r = mix(1.0, abs(val) * 1.48 + 0.03, uLobeMorph);
        return dir * r;
      }

      void main() {
        vec3 d = normalize(position);
        vDir = d;
        vBasisVal = evalBasis(uBasisIdx, d);

        vec3 p = displacedPos(d);

        // Compute smooth surface normal via finite differences on the tangent plane.
        vec3 up = abs(d.y) < 0.98 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        vec3 t1 = normalize(cross(up, d));
        vec3 t2 = cross(d, t1);
        float eps = 0.008;
        vec3 p1 = displacedPos(normalize(d + t1 * eps));
        vec3 p2 = displacedPos(normalize(d + t2 * eps));
        vec3 localN = normalize(cross(p1 - p, p2 - p));
        if (dot(localN, d) < 0.0) localN = -localN;

        vViewNormal = normalize(normalMatrix * localN);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
      }
    `,
    fragmentShader: `
      precision highp float;
      const float PI = 3.14159265359;
      const float TWO_PI = 6.28318530718;

      uniform int uMode;
      uniform int uBasisIdx;
      uniform float uLobeMorph;
      uniform int uMaxCount;
      uniform float uScale;
      uniform vec3 uSH[16];
      uniform sampler2D uTargetTex;

      varying vec3 vDir;
      varying float vBasisVal;
      varying vec3 vViewNormal;

      vec3 acesToneMap(vec3 x) {
        vec3 v = max(x, vec3(0.0));
        return clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), 0.0, 1.0);
      }

      vec3 encodeSRGB(vec3 linearColor) {
        vec3 c = clamp(linearColor, 0.0, 1.0);
        vec3 low = c * 12.92;
        vec3 high = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
        return mix(low, high, step(vec3(0.0031308), c));
      }

      vec3 evalSH16Color(vec3 d) {
        float x = d.x, y = d.y, z = d.z;
        float x2 = x * x, y2 = y * y, z2 = z * z;
        vec3 sum = uSH[0] * 0.28209479;
        if (uMaxCount > 1) {
          sum += uSH[1] * (0.48860251 * y)
               + uSH[2] * (0.48860251 * z)
               + uSH[3] * (0.48860251 * x);
        }
        if (uMaxCount > 4) {
          sum += uSH[4] * (1.09254843 * x * y)
               + uSH[5] * (1.09254843 * y * z)
               + uSH[6] * (0.31539157 * (3.0 * z2 - 1.0))
               + uSH[7] * (1.09254843 * x * z)
               + uSH[8] * (0.54627422 * (x2 - y2));
        }
        if (uMaxCount > 9) {
          sum += uSH[9]  * (0.59004359 * y * (3.0 * x2 - y2))
               + uSH[10] * (2.89061144 * x * y * z)
               + uSH[11] * (0.45704580 * y * (5.0 * z2 - 1.0))
               + uSH[12] * (0.37317633 * z * (5.0 * z2 - 3.0))
               + uSH[13] * (0.45704580 * x * (5.0 * z2 - 1.0))
               + uSH[14] * (1.44530572 * z * (x2 - y2))
               + uSH[15] * (0.59004359 * x * (x2 - 3.0 * y2));
        }
        return sum;
      }

      void main() {
        vec3 d = normalize(vDir);
        vec3 n = normalize(vViewNormal);

        if (uMode == 0) {
          // Signed color map: teal for positive Y_lm, coral for negative Y_lm, pale neutral near zero nodal lines.
          vec3 posCol = vec3(0.04, 0.56, 0.59);
          vec3 negCol = vec3(0.84, 0.32, 0.18);
          vec3 zeroCol = vec3(0.88, 0.91, 0.90);
          float mag = clamp(abs(vBasisVal) * 1.65, 0.0, 1.0);
          vec3 baseCol = mix(zeroCol, vBasisVal >= 0.0 ? posCol : negCol, mix(mag, 0.25 + 0.75 * mag, uLobeMorph));

          // Subtle studio key + rim shading so 3D lobe curvature reads clearly.
          float key = max(0.0, dot(n, normalize(vec3(0.45, 0.7, 0.65))));
          float fill = max(0.0, dot(n, normalize(vec3(-0.6, -0.3, 0.5))));
          float rim = pow(1.0 - abs(n.z), 2.4) * 0.22;
          float shade = 0.36 + 0.58 * key + 0.16 * fill + rim;

          // Subtle nodal line highlight where Y_lm crosses zero.
          float nodal = 1.0 - smoothstep(0.0, 0.025, abs(vBasisVal));
          vec3 col = mix(baseCol * shade, vec3(0.15, 0.2, 0.2), nodal * 0.35 * (1.0 - 0.5 * uLobeMorph));
          gl_FragColor = vec4(encodeSRGB(clamp(col, 0.0, 1.0)), 1.0);
          return;
        }

        vec3 linearCol;
        if (uMode == 1) {
          linearCol = evalSH16Color(d) * uScale;
        } else {
          float phi = atan(d.x, d.z);
          vec2 uv = vec2(fract(phi / TWO_PI + 0.5), acos(clamp(d.y, -1.0, 1.0)) / PI);
          linearCol = texture2D(uTargetTex, uv).rgb * uScale;
        }

        // Flag subtle Gibbs negative ringing only if severe, otherwise clamp smoothly before ACES.
        vec3 mapped = acesToneMap(max(linearCol, vec3(0.0)));
        gl_FragColor = vec4(encodeSRGB(mapped), 1.0);
      }
    `
  });

  const mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 128, 96), material);
  pivot.add(mesh);

  // Build the 4-row SH Pyramid button matrix dynamically.
  const pyramidEl = root.querySelector('.sh-lab__pyramid');
  const basisButtons = [];
  for (let l = 0; l <= 3; l++) {
    const row = document.createElement('div');
    row.className = 'sh-lab__pyramid-row';
    const tag = document.createElement('span');
    tag.className = 'sh-lab__band-tag';
    tag.textContent = `l = ${l}`;
    row.appendChild(tag);

    for (let m = -l; m <= l; m++) {
      const meta = SH_BASIS_META.find((item) => item.l === l && item.m === m);
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sh-lab__basis-btn';
      btn.textContent = `(${l},${m >= 0 ? `+${m}` : m})`;
      btn.dataset.basisIdx = String(meta.idx);
      btn.setAttribute('aria-pressed', String(meta.idx === state.basisIdx));
      btn.addEventListener('click', () => {
        state.basisIdx = meta.idx;
        basisButtons.forEach((b) => b.setAttribute('aria-pressed', String(Number(b.dataset.basisIdx) === state.basisIdx)));
        update();
      });
      row.appendChild(btn);
      basisButtons.push(btn);
    }
    pyramidEl.appendChild(row);
  }

  // Numerical readout table.
  const readoutEl = root.querySelector('.sh-lab__readout');
  const readoutRows = Array.from({ length: 6 }, () => {
    const dt = document.createElement('dt');
    const dd = document.createElement('dd');
    readoutEl.append(dt, dd);
    return [dt, dd];
  });

  function drawSpectrumChart(coeffs, maxBand) {
    if (!spectrumCanvas) return;
    const w = spectrumCanvas.width;
    const h = spectrumCanvas.height;
    const ctx = spectrumCanvas.getContext('2d');
    const isDark = document.documentElement.classList.contains('theme-dark')
      || (!document.documentElement.classList.contains('theme-light')
        && window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);

    ctx.fillStyle = isDark ? '#141c1b' : '#f5f8f7';
    ctx.fillRect(0, 0, w, h);

    const mags = coeffs.map((c) => Math.hypot(c[0], c[1], c[2]));
    const maxMag = Math.max(0.001, ...mags);
    const activeCount = BAND_COUNTS[maxBand];

    const padL = 8;
    const padR = 8;
    const padT = 14;
    const padB = 22;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const barW = plotW / 16 - 3;

    // Band separator lines (after idx 0, 3, 8).
    ctx.strokeStyle = isDark ? 'rgba(158, 179, 174, 0.25)' : 'rgba(75, 93, 88, 0.22)';
    ctx.lineWidth = 1;
    for (const sep of [1, 4, 9]) {
      const sx = padL + (sep / 16) * plotW - 1.5;
      ctx.beginPath();
      ctx.moveTo(sx, padT - 4);
      ctx.lineTo(sx, h - 6);
      ctx.stroke();
    }

    for (let k = 0; k < 16; k++) {
      const x = padL + (k / 16) * plotW + 1.5;
      const frac = mags[k] / maxMag;
      const bh = Math.max(mags[k] > 1e-5 ? 2 : 0, frac * plotH);
      const y = padT + plotH - bh;
      const active = k < activeCount;

      const c = coeffs[k];
      const maxC = Math.max(0.001, Math.abs(c[0]), Math.abs(c[1]), Math.abs(c[2]));
      const r = Math.round(clamp(Math.abs(c[0]) / maxC, 0.18, 1) * (active ? 225 : 115));
      const g = Math.round(clamp(Math.abs(c[1]) / maxC, 0.22, 1) * (active ? 225 : 115));
      const b = Math.round(clamp(Math.abs(c[2]) / maxC, 0.24, 1) * (active ? 225 : 115));

      ctx.fillStyle = active ? `rgb(${r},${g},${b})` : `rgba(${r},${g},${b},0.32)`;
      ctx.fillRect(x, y, barW, bh);
    }

    ctx.fillStyle = isDark ? '#9eb3ae' : '#4b5d58';
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    const bandCenters = [[0.5, 'l=0'], [2.5, 'l=1'], [6.5, 'l=2'], [12.5, 'l=3']];
    for (const [pos, label] of bandCenters) {
      ctx.fillText(label, padL + (pos / 16) * plotW, h - 6);
    }
  }

  function drawCompareStrip(pkg, isIrradiance, maxBand) {
    if (!compareCanvas) return;
    const w = compareCanvas.width;
    const h = compareCanvas.height;
    const halfH = h >> 1;
    const ctx = compareCanvas.getContext('2d');
    const img = ctx.createImageData(w, h);

    const targetBuf = isIrradiance ? pkg.irrFloat : pkg.radFloat;
    const tw = isIrradiance ? pkg.irrW : pkg.radW;
    const th = isIrradiance ? pkg.irrH : pkg.radH;
    const coeffs = isIrradiance ? pkg.shIrr : pkg.shRad;
    const count = BAND_COUNTS[maxBand];
    const scale = isIrradiance ? 1 / PI : 1.0;

    for (let y = 0; y < halfH; y++) {
      const v = (y + 0.5) / halfH;
      const ty = clamp(Math.floor(v * th), 0, th - 1);
      for (let x = 0; x < w; x++) {
        const u = (x + 0.5) / w;
        const tx = clamp(Math.floor(u * tw), 0, tw - 1);

        // Top half: exact target.
        const si = (ty * tw + tx) * 4;
        const topIdx = (y * w + x) * 4;
        img.data[topIdx] = Math.round(encodeSRGB(acesToneMap(targetBuf[si] * scale)) * 255);
        img.data[topIdx + 1] = Math.round(encodeSRGB(acesToneMap(targetBuf[si + 1] * scale)) * 255);
        img.data[topIdx + 2] = Math.round(encodeSRGB(acesToneMap(targetBuf[si + 2] * scale)) * 255);
        img.data[topIdx + 3] = 255;

        // Bottom half: SH reconstruction up to maxBand.
        const d = equirectUVToDir(u, v);
        const basis = evalSH16(d[0], d[1], d[2]);
        let rr = 0; let rg = 0; let rb = 0;
        for (let k = 0; k < count; k++) {
          rr += coeffs[k][0] * basis[k];
          rg += coeffs[k][1] * basis[k];
          rb += coeffs[k][2] * basis[k];
        }
        const botIdx = ((y + halfH) * w + x) * 4;
        img.data[botIdx] = Math.round(encodeSRGB(acesToneMap(Math.max(0, rr * scale))) * 255);
        img.data[botIdx + 1] = Math.round(encodeSRGB(acesToneMap(Math.max(0, rg * scale))) * 255);
        img.data[botIdx + 2] = Math.round(encodeSRGB(acesToneMap(Math.max(0, rb * scale))) * 255);
        img.data[botIdx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);

    // Subtle divider & labels.
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.75)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, halfH + 0.5);
    ctx.lineTo(w, halfH + 0.5);
    ctx.stroke();

    ctx.font = 'bold 10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = 'rgba(0, 0, 0, 0.55)';
    ctx.fillRect(4, 4, 82, 14);
    ctx.fillRect(4, halfH + 4, 118, 14);
    ctx.fillStyle = '#ffffff';
    ctx.fillText('Exact target', 8, 14);
    ctx.fillText(`SH (L <= ${maxBand}, ${count} fn)`, 8, halfH + 14);
  }

  function updateCamera() {
    const r = 3.55;
    const cp = Math.cos(state.pitch);
    camera.position.set(r * cp * Math.sin(state.yaw), r * Math.sin(state.pitch), r * cp * Math.cos(state.yaw));
    camera.lookAt(0, 0, 0);
  }

  function update() {
    updateCamera();
    const isBasis = state.mode === 'basis';
    const isIrr = state.mode === 'irradiance';

    basisPanel.hidden = !isBasis;
    signalPanel.hidden = isBasis;
    axesGroup.visible = isBasis;

    root.querySelector('#sh-morph').value = state.lobeMorph;
    root.querySelector('#sh-morph-value').textContent = state.lobeMorph.toFixed(2);
    root.querySelector('#sh-band').value = state.maxBand;
    root.querySelector('#sh-band-value').textContent =
      `L = ${state.maxBand} (${BAND_COUNTS[state.maxBand]} coeff${BAND_COUNTS[state.maxBand] > 1 ? 's' : ''})`;

    if (isBasis) {
      uniforms.uMode.value = 0;
      uniforms.uBasisIdx.value = state.basisIdx;
      uniforms.uLobeMorph.value = state.lobeMorph;

      const meta = SH_BASIS_META[state.basisIdx];
      const viewDir = camera.position.clone().normalize();
      const valAtCam = evalSH16(viewDir.x, viewDir.y, viewDir.z)[state.basisIdx];

      const rows = [
        ['Selected harmonic', `${meta.name} — band l = ${meta.l}, order m = ${meta.m}`],
        ['Exact polynomial form', meta.exact],
        ['Numeric Cartesian form', meta.formula],
        ['Cosine convolution A_l', meta.aL],
        ['Orthonormality integral', '∫ Y(l,m)² dω = 1.000 (orthogonal to all other pairs)'],
        ['Value along camera dir', `Y(${viewDir.x.toFixed(2)}, ${viewDir.y.toFixed(2)}, ${viewDir.z.toFixed(2)}) = ${valAtCam.toFixed(4)}`]
      ];
      rows.forEach(([k, v], i) => {
        readoutRows[i][0].textContent = k;
        readoutRows[i][1].textContent = v;
      });
    } else {
      activePkg = getSignalPackage(state.signalId);
      const coeffs = isIrr ? activePkg.shIrr : activePkg.shRad;
      const stats = (isIrr ? activePkg.irrStats : activePkg.radStats)[state.maxBand];

      for (let k = 0; k < 16; k++) {
        shUniforms[k].set(coeffs[k][0], coeffs[k][1], coeffs[k][2]);
      }

      uniforms.uMode.value = state.showExact ? 2 : 1;
      uniforms.uMaxCount.value = BAND_COUNTS[state.maxBand];
      uniforms.uScale.value = isIrr ? 1 / PI : 1.0;
      uniforms.uTargetTex.value = isIrr ? activePkg.irrTex : activePkg.radTex;

      drawSpectrumChart(coeffs, state.maxBand);
      drawCompareStrip(activePkg, isIrr, state.maxBand);

      const activeCount = BAND_COUNTS[state.maxBand];
      const floats = activeCount * 3;
      const c0 = coeffs[0];
      const rows = [
        ['Target function', isIrr ? 'Diffuse irradiance E(n) = ∫ L_i(ω) max(0, n·ω) dω' : 'Raw HDR environment radiance L_i(ω)'],
        ['Active representation', state.showExact ? 'Exact dense grid (ground truth)' : `Truncated SH up to L = ${state.maxBand} (${activeCount} RGB coeffs = ${floats} floats)`],
        ['L² energy captured', `${stats.energyPct.toFixed(2)}% of total spherical energy`],
        ['RMS error vs. exact', `${stats.rmse.toFixed(4)} (linear HDR units)`],
        ['DC term c(0, 0) [RGB]', `(${c0[0].toFixed(2)}, ${c0[1].toFixed(2)}, ${c0[2].toFixed(2)})`],
        ['Band l = 3 effect', isIrr ? 'Zero change (A_3 = 0 identically for clamped cosine!)' : 'Tightens sharp light lobes (7 additional harmonics)']
      ];
      rows.forEach(([k, v], i) => {
        readoutRows[i][0].textContent = k;
        readoutRows[i][1].textContent = v;
      });
    }

    renderer.render(scene, camera);
  }

  // Wire up mode radios.
  root.querySelectorAll('input[name="sh-mode"]').forEach((input) => {
    input.addEventListener('change', () => {
      state.mode = input.value;
      update();
    });
  });

  // Wire up sliders and toggles.
  root.querySelector('#sh-morph').addEventListener('input', (e) => {
    state.lobeMorph = Number(e.target.value);
    update();
  });
  root.querySelector('#sh-band').addEventListener('input', (e) => {
    state.maxBand = Number(e.target.value);
    update();
  });
  root.querySelector('#sh-exact-toggle').addEventListener('change', (e) => {
    state.showExact = e.target.checked;
    update();
  });

  // Wire up signal preset pills.
  const sigButtons = root.querySelectorAll('[data-sh-signal]');
  sigButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.signalId = btn.dataset.shSignal;
      sigButtons.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      update();
    });
  });

  // Drag-to-orbit camera controls.
  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  renderer.domElement.addEventListener('pointerdown', (e) => {
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    renderer.domElement.setPointerCapture(e.pointerId);
  });
  renderer.domElement.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    state.yaw -= dx * 0.0085;
    state.pitch = clamp(state.pitch + dy * 0.0085, -1.45, 1.45);
    update();
  });
  renderer.domElement.addEventListener('pointerup', () => {
    dragging = false;
  });

  new ResizeObserver(() => {
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    if (!width || !height) return;
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
    update();
  }).observe(viewport);

  renderer.domElement.addEventListener('webglcontextlost', (e) => {
    e.preventDefault();
    status.hidden = false;
    status.textContent = 'The graphics context was lost. Reload the page to restart the Spherical Harmonics lab.';
  });

  update();
  status.hidden = true;
}
