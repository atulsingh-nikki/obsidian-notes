const root = document.getElementById('ibl-lab');

if (root) {
  initialize().catch((error) => {
    const status = root.querySelector('[role="status"]');
    if (status) {
      status.hidden = false;
      status.textContent =
        'The 3D IBL lab could not load. WebGL2 and access to the Three.js CDN are required. The article and equations below remain available.';
    }
    console.error('IBL lab:', error);
  });
}

const PI = Math.PI;
const TWO_PI = Math.PI * 2;
const INV_PI = 1 / Math.PI;

const MATERIAL_PRESETS = {
  red: { label: 'Red paint', albedo: [0.8, 0.025, 0.035], roughness: 0.25, metallic: 0.0, swatch: '#e52b31' },
  gold: { label: 'Brushed gold', albedo: [1.0, 0.766, 0.336], roughness: 0.22, metallic: 1.0, swatch: '#f3c669' },
  chrome: { label: 'Chrome', albedo: [0.95, 0.95, 0.96], roughness: 0.06, metallic: 1.0, swatch: '#dce3e6' },
  clay: { label: 'Matte clay', albedo: [0.76, 0.71, 0.66], roughness: 0.85, metallic: 0.0, swatch: '#c9bfb5' }
};

const LEVEL_SPECS = [
  { roughness: 0.0, width: 256, height: 128 },
  { roughness: 0.2, width: 96, height: 48 },
  { roughness: 0.4, width: 64, height: 32 },
  { roughness: 0.6, width: 48, height: 24 },
  { roughness: 0.8, width: 32, height: 16 },
  { roughness: 1.0, width: 32, height: 16 }
];

// Orthonormal real Spherical Harmonics basis constants (bands l = 0, 1, 2).
const SH_C0 = 0.28209479177387814; // 1 / (2 * sqrt(pi))
const SH_C1 = 0.4886025119029199;  // sqrt(3 / (4 * pi))
const SH_C2_0 = 1.0925484305920792; // sqrt(15 / (4 * pi))
const SH_C2_1 = 0.31539156525252005; // sqrt(5 / (16 * pi))
const SH_C2_2 = 0.5462742152960396; // sqrt(15 / (16 * pi))

// Ramamoorthi & Hanrahan (2001) clamped-cosine convolution eigenvalues:
// A_0 = pi, A_1 = 2*pi/3, A_2 = pi/4.
const SH_CONV = [
  PI,
  (2 * PI) / 3, (2 * PI) / 3, (2 * PI) / 3,
  PI / 4, PI / 4, PI / 4, PI / 4, PI / 4
];

function clamp(value, lo, hi) {
  return value < lo ? lo : value > hi ? hi : value;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function mix(a, b, t) {
  return a + (b - a) * t;
}

function acesToneMapChannel(x) {
  const v = Math.max(0, x);
  return clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), 0, 1);
}

function encodeSRGBChannel(linear) {
  const v = clamp(linear, 0, 1);
  return v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055;
}

function dirToEquirectUV(dx, dy, dz, rotationRad = 0) {
  const phi = Math.atan2(dx, dz) - rotationRad;
  let u = phi / TWO_PI + 0.5;
  u = u - Math.floor(u);
  const v = Math.acos(clamp(dy, -1, 1)) / PI;
  return [u, v];
}

function equirectUVToDir(u, v) {
  const phi = (u - 0.5) * TWO_PI;
  const theta = v * PI;
  const sinT = Math.sin(theta);
  return [sinT * Math.sin(phi), Math.cos(theta), sinT * Math.cos(phi)];
}

function rotateY(v, angleRad) {
  const c = Math.cos(angleRad);
  const s = Math.sin(angleRad);
  // Sample direction in unrotated environment coordinates: phi' = phi - angleRad
  // x' = x*cos(a) - z*sin(a), z' = x*sin(a) + z*cos(a)
  return [v[0] * c - v[2] * s, v[1], v[0] * s + v[2] * c];
}

function softbox(dx, dy, dz, centerDir, halfU, halfV, feather, color, intensity) {
  // Build an orthonormal frame around centerDir for rectangular area light on the sphere.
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

  const maskU = 1 - smoothstep(halfU, halfU + feather, Math.abs(uProj));
  const maskV = 1 - smoothstep(halfV, halfV + feather, Math.abs(vProj));
  const m = maskU * maskV * intensity;
  return [color[0] * m, color[1] * m, color[2] * m];
}

function normalize3(x, y, z) {
  const inv = 1 / (Math.hypot(x, y, z) || 1);
  return [x * inv, y * inv, z * inv];
}

const STUDIO_KEY = normalize3(-0.46, 0.72, 0.52);
const STUDIO_FILL = normalize3(0.76, 0.24, 0.60);
const STUDIO_RIM = normalize3(0.42, 0.44, -0.79);
const STUDIO_BACK_STRIP = normalize3(-0.68, 0.16, -0.71);

const SUNSET_SUN = normalize3(-0.52, 0.28, 0.81);
const NEON_CYAN = normalize3(-0.74, 0.18, 0.65);
const NEON_MAGENTA = normalize3(0.72, 0.26, 0.64);
const NEON_AMBER = normalize3(-0.14, 0.80, -0.58);
const NEON_BACK = normalize3(0.32, 0.14, -0.94);

function evaluateProceduralEnv(envId, dx, dy, dz) {
  let r = 0;
  let g = 0;
  let b = 0;

  if (envId === 'studio') {
    // Dark studio cyclorama with soft horizon band and floor bounce.
    const horizon = Math.exp(-Math.abs(dy) * 5.0);
    const upper = smoothstep(-0.08, 0.65, dy);
    r = mix(0.032, 0.065, upper) + 0.065 * horizon;
    g = mix(0.035, 0.072, upper) + 0.070 * horizon;
    b = mix(0.042, 0.085, upper) + 0.078 * horizon;

    // Floor bounce reflection card.
    const floorMask = smoothstep(-0.02, -0.55, dy);
    r += floorMask * 0.045;
    g += floorMask * 0.042;
    b += floorMask * 0.040;

    // Large warm-white overhead-left key softbox (HDR peak ~11.5).
    const k = softbox(dx, dy, dz, STUDIO_KEY, 0.34, 0.24, 0.08, [1.05, 0.98, 0.90], 11.5);
    // Cool right fill panel (HDR peak ~4.8).
    const f = softbox(dx, dy, dz, STUDIO_FILL, 0.22, 0.42, 0.09, [0.62, 0.84, 1.18], 4.8);
    // Warm back-right rim strip (HDR peak ~7.5).
    const rm = softbox(dx, dy, dz, STUDIO_RIM, 0.42, 0.10, 0.06, [1.22, 0.86, 0.56], 7.5);
    // Secondary cool back accent (visible in skybox behind sphere).
    const bk = softbox(dx, dy, dz, STUDIO_BACK_STRIP, 0.12, 0.38, 0.07, [0.58, 0.78, 1.10], 3.2);

    r += k[0] + f[0] + rm[0] + bk[0];
    g += k[1] + f[1] + rm[1] + bk[1];
    b += k[2] + f[2] + rm[2] + bk[2];
  } else if (envId === 'sunset') {
    const sunDot = Math.max(0, dx * SUNSET_SUN[0] + dy * SUNSET_SUN[1] + dz * SUNSET_SUN[2]);
    if (dy >= 0) {
      const t = Math.pow(dy, 0.52);
      // Horizon warm apricot -> mid lavender-blue -> deep zenith cobalt.
      const horizonGlow = Math.exp(-dy * 4.5);
      r = mix(1.25, 0.045, t) + 0.42 * horizonGlow * Math.pow(sunDot, 2.0);
      g = mix(0.58, 0.14, t) + 0.22 * horizonGlow * Math.pow(sunDot, 2.0);
      b = mix(0.32, 0.46, t) + 0.06 * horizonGlow;

      // Soft warm cloud bands near low-to-mid altitude.
      const az = Math.atan2(dx, dz);
      const cloudWave = 0.5 + 0.5 * Math.sin(az * 3.0 + dy * 14.0) * Math.cos(az * 2.0 - dy * 8.0);
      const cloudMask = smoothstep(0.04, 0.22, dy) * (1 - smoothstep(0.34, 0.62, dy)) * smoothstep(0.45, 0.92, cloudWave);
      const cloudLight = 0.25 + 1.35 * Math.pow(sunDot, 3.0);
      r += cloudMask * 0.75 * cloudLight;
      g += cloudMask * 0.42 * cloudLight;
      b += cloudMask * 0.24 * cloudLight;
    } else {
      // Warm bounced ground plane fading to dusky earth.
      const gFade = Math.exp(dy * 5.0);
      r = mix(0.08, 0.34, gFade);
      g = mix(0.065, 0.20, gFade);
      b = mix(0.06, 0.14, gFade);
    }

    // Mie solar aureole + blazing HDR sun disc (peak ~24.0).
    const halo = Math.pow(sunDot, 12.0) * 1.45 + Math.pow(sunDot, 80.0) * 4.2;
    const disc = smoothstep(0.992, 0.9975, sunDot) * 24.0;
    r += (halo + disc) * 1.05;
    g += (halo + disc) * 0.78;
    b += (halo + disc) * 0.44;
  } else {
    // Neon Alley: dark midnight sky + wet ground bounce + vivid HDR cyan/magenta/amber signs.
    if (dy >= 0) {
      const t = Math.pow(dy, 0.6);
      r = mix(0.055, 0.015, t);
      g = mix(0.042, 0.024, t);
      b = mix(0.095, 0.068, t);
    } else {
      // Wet asphalt softly reflecting left cyan and right magenta from below.
      const wet = Math.exp(dy * 3.5);
      const leftTint = smoothstep(-0.1, 0.8, -dx) * wet;
      const rightTint = smoothstep(-0.1, 0.8, dx) * wet;
      r = 0.025 + rightTint * 0.22 + leftTint * 0.03;
      g = 0.028 + leftTint * 0.20 + rightTint * 0.04;
      b = 0.042 + leftTint * 0.25 + rightTint * 0.18;
    }

    const cSign = softbox(dx, dy, dz, NEON_CYAN, 0.16, 0.44, 0.08, [0.12, 0.96, 1.18], 11.0);
    const mSign = softbox(dx, dy, dz, NEON_MAGENTA, 0.36, 0.14, 0.08, [1.18, 0.14, 0.82], 10.5);
    const aLamp = softbox(dx, dy, dz, NEON_AMBER, 0.20, 0.20, 0.10, [1.22, 0.72, 0.20], 8.5);
    const bSign = softbox(dx, dy, dz, NEON_BACK, 0.28, 0.12, 0.07, [0.22, 0.92, 0.82], 5.5);

    r += cSign[0] + mSign[0] + aLamp[0] + bSign[0];
    g += cSign[1] + mSign[1] + aLamp[1] + bSign[1];
    b += cSign[2] + mSign[2] + aLamp[2] + bSign[2];
  }

  return [r, g, b];
}

function radicalInverseVdC(bits) {
  let b = bits >>> 0;
  b = ((b << 16) | (b >>> 16)) >>> 0;
  b = (((b & 0x55555555) << 1) | ((b & 0xaaaaaaaa) >>> 1)) >>> 0;
  b = (((b & 0x33333333) << 2) | ((b & 0xcccccccc) >>> 2)) >>> 0;
  b = (((b & 0x0f0f0f0f) << 4) | ((b & 0xf0f0f0f0) >>> 4)) >>> 0;
  b = (((b & 0x00ff00ff) << 8) | ((b & 0xff00ff00) >>> 8)) >>> 0;
  return b * 2.3283064365386963e-10; // / 0x100000000
}

function importanceSampleGGX(xi1, xi2, roughness, nx, ny, nz) {
  const a = roughness * roughness;
  const a2 = a * a;
  const phi = TWO_PI * xi1;
  const cosTheta = Math.sqrt((1 - xi2) / (1 + (a2 - 1) * xi2));
  const sinTheta = Math.sqrt(Math.max(0, 1 - cosTheta * cosTheta));

  const hx = Math.cos(phi) * sinTheta;
  const hy = Math.sin(phi) * sinTheta;
  const hz = cosTheta;

  // Orthonormal tangent basis around N.
  const upX = Math.abs(nz) < 0.999 ? 0 : 1;
  const upY = 0;
  const upZ = Math.abs(nz) < 0.999 ? 1 : 0;

  let tx = upY * nz - upZ * ny;
  let ty = upZ * nx - upX * nz;
  let tz = upX * ny - upY * nx;
  const tLen = Math.hypot(tx, ty, tz) || 1;
  tx /= tLen; ty /= tLen; tz /= tLen;

  const bx = ny * tz - nz * ty;
  const by = nz * tx - nx * tz;
  const bz = nx * ty - ny * tx;

  const sx = tx * hx + bx * hy + nx * hz;
  const sy = ty * hx + by * hy + ny * hz;
  const sz = tz * hx + bz * hy + nz * hz;
  return normalize3(sx, sy, sz);
}

function geometrySchlickGGXIBL(nDotV, roughness) {
  const a = roughness * roughness;
  const k = a * 0.5;
  return nDotV / (nDotV * (1 - k) + k);
}

function geometrySmithIBL(nDotV, nDotL, roughness) {
  return geometrySchlickGGXIBL(nDotV, roughness) * geometrySchlickGGXIBL(nDotL, roughness);
}

function computeBRDFLut(size = 64, sampleCount = 64) {
  const floatData = new Float32Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const roughness = Math.max(0.001, (y + 0.5) / size);
    for (let x = 0; x < size; x++) {
      const nDotV = Math.max(0.001, (x + 0.5) / size);
      const vx = Math.sqrt(Math.max(0, 1 - nDotV * nDotV));
      const vy = 0;
      const vz = nDotV;

      let scaleA = 0;
      let biasB = 0;
      for (let i = 0; i < sampleCount; i++) {
        const xi1 = i / sampleCount;
        const xi2 = radicalInverseVdC(i);
        const h = importanceSampleGGX(xi1, xi2, roughness, 0, 0, 1);
        const vDotH = vx * h[0] + vy * h[1] + vz * h[2];
        const lx = 2 * vDotH * h[0] - vx;
        const ly = 2 * vDotH * h[1] - vy;
        const lz = 2 * vDotH * h[2] - vz;

        const nDotL = Math.max(lz, 0);
        const nDotH = Math.max(h[2], 0);
        const vDotHClamped = Math.max(vDotH, 0);

        if (nDotL > 0) {
          const g = geometrySmithIBL(nDotV, nDotL, roughness);
          const gVis = (g * vDotHClamped) / Math.max(nDotH * nDotV, 1e-6);
          const fc = (1 - vDotHClamped) ** 5;
          scaleA += (1 - fc) * gVis;
          biasB += fc * gVis;
        }
      }
      const idx = (y * size + x) * 4;
      floatData[idx] = scaleA / sampleCount;
      floatData[idx + 1] = biasB / sampleCount;
      floatData[idx + 2] = 0;
      floatData[idx + 3] = 1;
    }
  }
  return { size, floatData };
}

function sampleEquirectFloat(buffer, width, height, u, v) {
  const wrappedU = u - Math.floor(u);
  const clampedV = clamp(v, 0, 1);
  const fx = wrappedU * width - 0.5;
  const fy = clampedV * height - 0.5;

  const x0 = ((Math.floor(fx) % width) + width) % width;
  const x1 = (x0 + 1) % width;
  const y0 = clamp(Math.floor(fy), 0, height - 1);
  const y1 = clamp(y0 + 1, 0, height - 1);

  const tx = fx - Math.floor(fx);
  const ty = clamp(fy - Math.floor(fy), 0, 1);

  const i00 = (y0 * width + x0) * 4;
  const i10 = (y0 * width + x1) * 4;
  const i01 = (y1 * width + x0) * 4;
  const i11 = (y1 * width + x1) * 4;

  const r = mix(mix(buffer[i00], buffer[i10], tx), mix(buffer[i01], buffer[i11], tx), ty);
  const g = mix(mix(buffer[i00 + 1], buffer[i10 + 1], tx), mix(buffer[i01 + 1], buffer[i11 + 1], tx), ty);
  const b = mix(mix(buffer[i00 + 2], buffer[i10 + 2], tx), mix(buffer[i01 + 2], buffer[i11 + 2], tx), ty);
  return [r, g, b];
}

function sampleFloat2DLut(lut, nDotV, roughness) {
  const { size, floatData } = lut;
  const fx = clamp(nDotV, 0, 1) * size - 0.5;
  const fy = clamp(roughness, 0, 1) * size - 0.5;
  const x0 = clamp(Math.floor(fx), 0, size - 1);
  const x1 = clamp(x0 + 1, 0, size - 1);
  const y0 = clamp(Math.floor(fy), 0, size - 1);
  const y1 = clamp(y0 + 1, 0, size - 1);
  const tx = clamp(fx - x0, 0, 1);
  const ty = clamp(fy - y0, 0, 1);

  const i00 = (y0 * size + x0) * 4;
  const i10 = (y0 * size + x1) * 4;
  const i01 = (y1 * size + x0) * 4;
  const i11 = (y1 * size + x1) * 4;

  const a = mix(mix(floatData[i00], floatData[i10], tx), mix(floatData[i01], floatData[i11], tx), ty);
  const b = mix(mix(floatData[i00 + 1], floatData[i10 + 1], tx), mix(floatData[i01 + 1], floatData[i11 + 1], tx), ty);
  return [a, b];
}

function buildBoxMipPyramid(baseBuffer, baseWidth, baseHeight) {
  const mips = [{ data: baseBuffer, width: baseWidth, height: baseHeight }];
  let prev = mips[0];
  while (prev.width > 16 && prev.height > 8) {
    const w = prev.width >> 1;
    const h = prev.height >> 1;
    const next = new Float32Array(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i00 = ((y * 2) * prev.width + x * 2) * 4;
        const i10 = ((y * 2) * prev.width + x * 2 + 1) * 4;
        const i01 = ((y * 2 + 1) * prev.width + x * 2) * 4;
        const i11 = ((y * 2 + 1) * prev.width + x * 2 + 1) * 4;
        const o = (y * w + x) * 4;
        next[o] = 0.25 * (prev.data[i00] + prev.data[i10] + prev.data[i01] + prev.data[i11]);
        next[o + 1] = 0.25 * (prev.data[i00 + 1] + prev.data[i10 + 1] + prev.data[i01 + 1] + prev.data[i11 + 1]);
        next[o + 2] = 0.25 * (prev.data[i00 + 2] + prev.data[i10 + 2] + prev.data[i01 + 2] + prev.data[i11 + 2]);
        next[o + 3] = 1;
      }
    }
    prev = { data: next, width: w, height: h };
    mips.push(prev);
  }
  return mips;
}

function evaluateSHBasis(x, y, z) {
  return [
    SH_C0,
    SH_C1 * y,
    SH_C1 * z,
    SH_C1 * x,
    SH_C2_0 * x * y,
    SH_C2_0 * y * z,
    SH_C2_1 * (3 * z * z - 1),
    SH_C2_0 * x * z,
    SH_C2_2 * (x * x - y * y)
  ];
}

function evaluateIrradianceSH(shIrradiance, nx, ny, nz) {
  const basis = evaluateSHBasis(nx, ny, nz);
  let r = 0;
  let g = 0;
  let b = 0;
  for (let i = 0; i < 9; i++) {
    const w = basis[i];
    r += shIrradiance[i][0] * w;
    g += shIrradiance[i][1] * w;
    b += shIrradiance[i][2] * w;
  }
  return [Math.max(0, r), Math.max(0, g), Math.max(0, b)];
}

function buildEnvironmentPackage(THREE, envId, isHDR) {
  const baseSpec = LEVEL_SPECS[0];
  const baseW = baseSpec.width;
  const baseH = baseSpec.height;
  const baseFloat = new Float32Array(baseW * baseH * 4);

  // Project L2 Spherical Harmonics simultaneously while rasterizing the base HDR map.
  const shRaw = Array.from({ length: 9 }, () => [0, 0, 0]);
  const dTheta = PI / baseH;
  const dPhi = TWO_PI / baseW;

  let peakLuminance = 0;

  for (let y = 0; y < baseH; y++) {
    const v = (y + 0.5) / baseH;
    const theta = v * PI;
    const dOmega = Math.sin(theta) * dTheta * dPhi;
    for (let x = 0; x < baseW; x++) {
      const u = (x + 0.5) / baseW;
      const dir = equirectUVToDir(u, v);
      let rgb = evaluateProceduralEnv(envId, dir[0], dir[1], dir[2]);
      if (!isHDR) {
        rgb = [clamp(rgb[0], 0, 1), clamp(rgb[1], 0, 1), clamp(rgb[2], 0, 1)];
      }
      const lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
      if (lum > peakLuminance) peakLuminance = lum;

      const idx = (y * baseW + x) * 4;
      baseFloat[idx] = rgb[0];
      baseFloat[idx + 1] = rgb[1];
      baseFloat[idx + 2] = rgb[2];
      baseFloat[idx + 3] = 1;

      const basis = evaluateSHBasis(dir[0], dir[1], dir[2]);
      for (let i = 0; i < 9; i++) {
        const w = basis[i] * dOmega;
        shRaw[i][0] += rgb[0] * w;
        shRaw[i][1] += rgb[1] * w;
        shRaw[i][2] += rgb[2] * w;
      }
    }
  }

  // Convolve SH radiance coefficients with the clamped-cosine kernel A_l.
  const shIrradiance = shRaw.map((coeff, i) => [
    coeff[0] * SH_CONV[i],
    coeff[1] * SH_CONV[i],
    coeff[2] * SH_CONV[i]
  ]);

  // Build mip pyramid for filtered importance sampling (prevents HDR sun fireflies).
  const pyramid = buildBoxMipPyramid(baseFloat, baseW, baseH);
  const maxMip = pyramid.length - 1;
  const saTexel = (4 * PI) / (baseW * baseH);

  // Prefilter specular environment levels across roughness [0, 0.2, 0.4, 0.6, 0.8, 1.0].
  const levels = [{ width: baseW, height: baseH, floatData: baseFloat }];
  const sampleCount = 64;

  for (let lvl = 1; lvl < LEVEL_SPECS.length; lvl++) {
    const { roughness, width, height } = LEVEL_SPECS[lvl];
    const a = roughness * roughness;
    const a2 = a * a;
    const out = new Float32Array(width * height * 4);

    for (let y = 0; y < height; y++) {
      const v = (y + 0.5) / height;
      for (let x = 0; x < width; x++) {
        const u = (x + 0.5) / width;
        const n = equirectUVToDir(u, v); // Isotropic approximation: N = V = R.
        let sumR = 0;
        let sumG = 0;
        let sumB = 0;
        let totalWeight = 0;

        for (let i = 0; i < sampleCount; i++) {
          const xi1 = i / sampleCount;
          const xi2 = radicalInverseVdC(i);
          const h = importanceSampleGGX(xi1, xi2, roughness, n[0], n[1], n[2]);
          const nDotH = Math.max(n[0] * h[0] + n[1] * h[1] + n[2] * h[2], 0);
          const lx = 2 * nDotH * h[0] - n[0];
          const ly = 2 * nDotH * h[1] - n[1];
          const lz = 2 * nDotH * h[2] - n[2];
          const nDotL = n[0] * lx + n[1] * ly + n[2] * lz;

          if (nDotL > 0) {
            const denom = nDotH * nDotH * (a2 - 1) + 1;
            const d = a2 / Math.max(PI * denom * denom, 1e-6);
            const pdf = Math.max((d * nDotH) / Math.max(4 * nDotH, 1e-6), 1e-6);
            const saSample = 1 / (sampleCount * pdf);
            const mipLevel = clamp(0.5 * Math.log2(saSample / saTexel), 0, maxMip);
            const mipIdx = Math.round(mipLevel);
            const mip = pyramid[mipIdx];

            const [su, sv] = dirToEquirectUV(lx, ly, lz, 0);
            const rgb = sampleEquirectFloat(mip.data, mip.width, mip.height, su, sv);
            sumR += rgb[0] * nDotL;
            sumG += rgb[1] * nDotL;
            sumB += rgb[2] * nDotL;
            totalWeight += nDotL;
          }
        }

        const idx = (y * width + x) * 4;
        const invW = totalWeight > 0 ? 1 / totalWeight : 1;
        out[idx] = sumR * invW;
        out[idx + 1] = sumG * invW;
        out[idx + 2] = sumB * invW;
        out[idx + 3] = 1;
      }
    }
    levels.push({ width, height, floatData: out });
  }

  // Upload each level as a HalfFloat DataTexture (natively linear-filterable in WebGL2).
  const textures = levels.map((lvl) => {
    const half = new Uint16Array(lvl.floatData.length);
    for (let i = 0; i < lvl.floatData.length; i++) {
      half[i] = THREE.DataUtils.toHalfFloat(lvl.floatData[i]);
    }
    const tex = new THREE.DataTexture(half, lvl.width, lvl.height, THREE.RGBAFormat, THREE.HalfFloatType);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.flipY = false;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;
    return tex;
  });

  return { levels, textures, shIrradiance, peakLuminance };
}

function samplePrefilteredCPU(pkg, dir, roughness, rotationRad) {
  const [u, v] = dirToEquirectUV(dir[0], dir[1], dir[2], rotationRad);
  const scaled = clamp(roughness, 0, 1) * (LEVEL_SPECS.length - 1);
  const lo = Math.min(Math.floor(scaled), LEVEL_SPECS.length - 1);
  const hi = Math.min(lo + 1, LEVEL_SPECS.length - 1);
  const t = scaled - lo;

  const a = sampleEquirectFloat(pkg.levels[lo].floatData, pkg.levels[lo].width, pkg.levels[lo].height, u, v);
  if (lo === hi) return a;
  const b = sampleEquirectFloat(pkg.levels[hi].floatData, pkg.levels[hi].width, pkg.levels[hi].height, u, v);
  return [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)];
}

async function initialize() {
  const THREE = await import('https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js');

  const viewport = root.querySelector('.ibl-lab__viewport');
  const status = root.querySelector('[role="status"]');
  const envCanvas = root.querySelector('.ibl-lab__env-canvas');
  const lutCanvas = root.querySelector('.ibl-lab__lut-canvas');

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.domElement.setAttribute('aria-label', 'Interactive PBR IBL sphere; click anywhere on the sphere to inspect vectors and radiance values');
  renderer.domElement.setAttribute('role', 'img');
  viewport.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 16 / 10, 0.1, 50);
  const CAMERA_Z = 3.6;
  camera.position.set(0, 0, CAMERA_Z);
  camera.lookAt(0, 0, 0);

  // Precompute the 2D BRDF Integration LUT once (independent of environment and F0).
  const brdfLut = computeBRDFLut(64, 64);
  const lutHalf = new Uint16Array(brdfLut.floatData.length);
  for (let i = 0; i < brdfLut.floatData.length; i++) {
    lutHalf[i] = THREE.DataUtils.toHalfFloat(brdfLut.floatData[i]);
  }
  const brdfLutTex = new THREE.DataTexture(lutHalf, brdfLut.size, brdfLut.size, THREE.RGBAFormat, THREE.HalfFloatType);
  brdfLutTex.wrapS = THREE.ClampToEdgeWrapping;
  brdfLutTex.wrapT = THREE.ClampToEdgeWrapping;
  brdfLutTex.minFilter = THREE.LinearFilter;
  brdfLutTex.magFilter = THREE.LinearFilter;
  brdfLutTex.flipY = false;
  brdfLutTex.generateMipmaps = false;
  brdfLutTex.needsUpdate = true;

  // Render the static BRDF LUT background image once into an offscreen buffer.
  const lutImageCanvas = document.createElement('canvas');
  lutImageCanvas.width = brdfLut.size;
  lutImageCanvas.height = brdfLut.size;
  const lutImgCtx = lutImageCanvas.getContext('2d');
  const lutImgData = lutImgCtx.createImageData(brdfLut.size, brdfLut.size);
  for (let y = 0; y < brdfLut.size; y++) {
    // Draw roughness = 0 at bottom, roughness = 1 at top to match standard plot axes.
    const srcY = brdfLut.size - 1 - y;
    for (let x = 0; x < brdfLut.size; x++) {
      const si = (srcY * brdfLut.size + x) * 4;
      const di = (y * brdfLut.size + x) * 4;
      lutImgData.data[di] = Math.round(clamp(brdfLut.floatData[si], 0, 1) * 255);
      lutImgData.data[di + 1] = Math.round(clamp(brdfLut.floatData[si + 1], 0, 1) * 255);
      lutImgData.data[di + 2] = 0;
      lutImgData.data[di + 3] = 255;
    }
  }
  lutImgCtx.putImageData(lutImgData, 0, 0);

  // Lazy cache for (envId, isHDR) packages.
  const envCache = new Map();
  function getEnvPackage(envId, isHDR) {
    const key = `${envId}:${isHDR ? 'hdr' : 'ldr'}`;
    if (!envCache.has(key)) {
      envCache.set(key, buildEnvironmentPackage(THREE, envId, isHDR));
    }
    return envCache.get(key);
  }

  const state = {
    mode: 0, // 0: full IBL, 1: diffuse SH, 2: specular split-sum, 3: raw mirror L(R), 4: point light + ambient
    envId: 'studio',
    isHDR: true,
    showSkybox: true,
    materialId: 'red',
    albedo: [...MATERIAL_PRESETS.red.albedo],
    roughness: MATERIAL_PRESETS.red.roughness,
    metallic: MATERIAL_PRESETS.red.metallic,
    envRotationDeg: 0,
    exposureEV: 0,
    probe: new THREE.Vector3(-0.25, 0.40, Math.sqrt(1 - 0.25 * 0.25 - 0.40 * 0.40))
  };

  let activePkg = getEnvPackage(state.envId, state.isHDR);

  const shUniformVectors = Array.from({ length: 9 }, () => new THREE.Vector3());

  const sphereUniforms = {
    uEnv0: { value: activePkg.textures[0] },
    uEnv1: { value: activePkg.textures[1] },
    uEnv2: { value: activePkg.textures[2] },
    uEnv3: { value: activePkg.textures[3] },
    uEnv4: { value: activePkg.textures[4] },
    uEnv5: { value: activePkg.textures[5] },
    uBrdfLut: { value: brdfLutTex },
    uSH: { value: shUniformVectors },
    uAlbedo: { value: new THREE.Vector3(...state.albedo) },
    uRoughness: { value: state.roughness },
    uMetallic: { value: state.metallic },
    uEnvRotation: { value: 0 },
    uExposure: { value: 1 },
    uViewMode: { value: state.mode },
    uCamPos: { value: new THREE.Vector3(0, 0, CAMERA_Z) }
  };

  const sphereMaterial = new THREE.ShaderMaterial({
    uniforms: sphereUniforms,
    vertexShader: `
      varying vec3 vWorldPos;
      varying vec3 vNormal;
      void main() {
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldPos = worldPos.xyz;
        vNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: `
      precision highp float;

      const float PI = 3.14159265359;
      const float TWO_PI = 6.28318530718;

      uniform sampler2D uEnv0;
      uniform sampler2D uEnv1;
      uniform sampler2D uEnv2;
      uniform sampler2D uEnv3;
      uniform sampler2D uEnv4;
      uniform sampler2D uEnv5;
      uniform sampler2D uBrdfLut;
      uniform vec3 uSH[9];

      uniform vec3 uAlbedo;
      uniform float uRoughness;
      uniform float uMetallic;
      uniform float uEnvRotation;
      uniform float uExposure;
      uniform int uViewMode;
      uniform vec3 uCamPos;

      varying vec3 vWorldPos;
      varying vec3 vNormal;

      vec2 dirToUV(vec3 d, float rot) {
        float phi = atan(d.x, d.z) - rot;
        float u = fract(phi / TWO_PI + 0.5);
        float v = acos(clamp(d.y, -1.0, 1.0)) / PI;
        return vec2(u, v);
      }

      vec3 rotateYVec(vec3 d, float rot) {
        float c = cos(rot);
        float s = sin(rot);
        return vec3(d.x * c - d.z * s, d.y, d.x * s + d.z * c);
      }

      vec3 sampleEnvLevel(int idx, vec2 uv) {
        if (idx == 0) return texture2D(uEnv0, uv).rgb;
        if (idx == 1) return texture2D(uEnv1, uv).rgb;
        if (idx == 2) return texture2D(uEnv2, uv).rgb;
        if (idx == 3) return texture2D(uEnv3, uv).rgb;
        if (idx == 4) return texture2D(uEnv4, uv).rgb;
        return texture2D(uEnv5, uv).rgb;
      }

      vec3 samplePrefiltered(vec3 rDir, float roughness) {
        vec2 uv = dirToUV(rDir, uEnvRotation);
        float scaled = clamp(roughness, 0.0, 1.0) * 5.0;
        float fl = floor(scaled);
        int lo = int(fl);
        int hi = min(lo + 1, 5);
        float frac = scaled - fl;
        return mix(sampleEnvLevel(lo, uv), sampleEnvLevel(hi, uv), frac);
      }

      vec3 evalIrradianceSH(vec3 nWorld) {
        vec3 n = rotateYVec(nWorld, uEnvRotation);
        vec3 E = uSH[0] * 0.28209479
          + uSH[1] * (0.48860251 * n.y)
          + uSH[2] * (0.48860251 * n.z)
          + uSH[3] * (0.48860251 * n.x)
          + uSH[4] * (1.09254843 * n.x * n.y)
          + uSH[5] * (1.09254843 * n.y * n.z)
          + uSH[6] * (0.31539157 * (3.0 * n.z * n.z - 1.0))
          + uSH[7] * (1.09254843 * n.x * n.z)
          + uSH[8] * (0.54627422 * (n.x * n.x - n.y * n.y));
        return max(E, vec3(0.0));
      }

      vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
        return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
      }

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

      void main() {
        vec3 N = normalize(vNormal);
        vec3 V = normalize(uCamPos - vWorldPos);
        vec3 R = reflect(-V, N);
        float NdotV = clamp(dot(N, V), 0.001, 1.0);

        if (uViewMode == 4) {
          // Direct callback to the previous post: single point light at (-2, 2, 3) + 0.08 constant ambient floor.
          vec3 L = normalize(vec3(-2.0, 2.0, 3.0) - vWorldPos);
          float q = max(0.0, dot(N, L));
          float intensity = 0.08 + 0.92 * q;
          vec3 col = encodeSRGB(uAlbedo * intensity);
          gl_FragColor = vec4(col, 1.0);
          return;
        }

        vec3 F0 = mix(vec3(0.04), uAlbedo, uMetallic);
        vec3 F_ibl = fresnelSchlickRoughness(NdotV, F0, uRoughness);
        vec3 kD = (vec3(1.0) - F_ibl) * (1.0 - uMetallic);

        vec3 irradiance = evalIrradianceSH(N);
        vec3 diffuseIBL = kD * (uAlbedo / PI) * irradiance;

        vec3 prefiltered = samplePrefiltered(R, uRoughness);
        vec2 brdf = texture2D(uBrdfLut, vec2(NdotV, clamp(uRoughness, 0.001, 0.999))).rg;
        vec3 specularIBL = prefiltered * (F0 * brdf.x + brdf.y);

        vec3 radiance = diffuseIBL + specularIBL;
        if (uViewMode == 1) {
          radiance = diffuseIBL;
        } else if (uViewMode == 2) {
          radiance = specularIBL;
        } else if (uViewMode == 3) {
          radiance = texture2D(uEnv0, dirToUV(R, uEnvRotation)).rgb;
        }

        vec3 mapped = acesToneMap(radiance * uExposure);
        gl_FragColor = vec4(encodeSRGB(mapped), 1.0);
      }
    `
  });

  const sphereMesh = new THREE.Mesh(new THREE.SphereGeometry(1, 128, 96), sphereMaterial);
  scene.add(sphereMesh);

  // Skybox backdrop sphere (shows the actual 360 HDR environment behind the object).
  const skyUniforms = {
    uEnv0: { value: activePkg.textures[0] },
    uEnvRotation: { value: 0 },
    uExposure: { value: 1 }
  };
  const skyMaterial = new THREE.ShaderMaterial({
    uniforms: skyUniforms,
    side: THREE.BackSide,
    depthWrite: false,
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      precision highp float;
      const float PI = 3.14159265359;
      const float TWO_PI = 6.28318530718;
      uniform sampler2D uEnv0;
      uniform float uEnvRotation;
      uniform float uExposure;
      varying vec3 vDir;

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

      void main() {
        vec3 d = normalize(vDir);
        float phi = atan(d.x, d.z) - uEnvRotation;
        vec2 uv = vec2(fract(phi / TWO_PI + 0.5), acos(clamp(d.y, -1.0, 1.0)) / PI);
        vec3 rad = texture2D(uEnv0, uv).rgb;
        // Slightly dim skybox exposure by 0.65 so the foreground sphere reads crisply.
        vec3 mapped = acesToneMap(rad * uExposure * 0.65);
        gl_FragColor = vec4(encodeSRGB(mapped), 1.0);
      }
    `
  });
  const skyMesh = new THREE.Mesh(new THREE.SphereGeometry(20, 48, 32), skyMaterial);
  scene.add(skyMesh);

  // Surface probe ring + Normal (yellow), View (magenta), Reflection (cyan) arrows.
  const marker = new THREE.Mesh(
    new THREE.RingGeometry(0.026, 0.04, 32),
    new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false, transparent: true, side: THREE.DoubleSide })
  );
  marker.renderOrder = 4;
  scene.add(marker);

  const normalArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 0.42, 0xf2b705, 0.095, 0.055);
  const viewArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 0.36, 0xe05297, 0.085, 0.05);
  const reflectArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 0.48, 0x00bcd4, 0.095, 0.055);

  for (const arrow of [normalArrow, viewArrow, reflectArrow]) {
    arrow.line.material.depthTest = false;
    arrow.cone.material.depthTest = false;
    arrow.line.renderOrder = 3;
    arrow.cone.renderOrder = 3;
    scene.add(arrow);
  }

  // Numerical readout table.
  const readoutLabels = [
    'Unit normal N / view V',
    'Reflection R & N dot V',
    'Fresnel F0 / F_IBL(N dot V)',
    'Raw env radiance L_i(R)',
    'Diffuse irradiance E(N) [L2 SH]',
    'Prefiltered L_spec(R, r)',
    'BRDF LUT (A, B)',
    'Diffuse + Specular linear L_o',
    'Tone-mapped sRGB display'
  ];
  const readoutEl = root.querySelector('.ibl-lab__readout');
  const readoutValues = readoutLabels.map((label) => {
    const dt = document.createElement('dt');
    const dd = document.createElement('dd');
    dt.textContent = label;
    readoutEl.append(dt, dd);
    return dd;
  });

  const fmt3 = (v) => `(${v[0].toFixed(2)}, ${v[1].toFixed(2)}, ${v[2].toFixed(2)})`;
  const fmt3Prec = (v) => `(${v[0].toFixed(3)}, ${v[1].toFixed(3)}, ${v[2].toFixed(3)})`;

  function drawEnvMapPreview(normalArr, reflectArr, rotRad, exposure) {
    if (!envCanvas) return;
    const w = envCanvas.width;
    const h = envCanvas.height;
    const ctx = envCanvas.getContext('2d');
    const img = ctx.createImageData(w, h);
    const base = activePkg.levels[0];

    const uShift = rotRad / TWO_PI;
    for (let y = 0; y < h; y++) {
      const v = (y + 0.5) / h;
      for (let x = 0; x < w; x++) {
        const u = (x + 0.5) / w - uShift;
        const rgb = sampleEquirectFloat(base.floatData, base.width, base.height, u, v);
        const idx = (y * w + x) * 4;
        img.data[idx] = Math.round(encodeSRGBChannel(acesToneMapChannel(rgb[0] * exposure)) * 255);
        img.data[idx + 1] = Math.round(encodeSRGBChannel(acesToneMapChannel(rgb[1] * exposure)) * 255);
        img.data[idx + 2] = Math.round(encodeSRGBChannel(acesToneMapChannel(rgb[2] * exposure)) * 255);
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);

    // Draw GGX specular lobe footprint around R (projected angular cone approximation).
    const [uR, vR] = dirToEquirectUV(reflectArr[0], reflectArr[1], reflectArr[2], 0);
    const [uN, vN] = dirToEquirectUV(normalArr[0], normalArr[1], normalArr[2], 0);

    const rx = uR * w;
    const ry = vR * h;
    const nx = uN * w;
    const ny = vN * h;

    // GGX half-angle scales roughly with alpha = roughness^2.
    const alpha = state.roughness * state.roughness;
    const halfAngle = Math.atan(Math.max(0.03, alpha * 1.4));
    const radY = (halfAngle / PI) * h;
    const sinThetaR = Math.max(0.22, Math.sin(vR * PI));
    const radX = Math.min(w * 0.48, (halfAngle / TWO_PI) * (w / sinThetaR));

    ctx.save();
    ctx.strokeStyle = 'rgba(0, 212, 232, 0.9)';
    ctx.fillStyle = 'rgba(0, 212, 232, 0.16)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    for (const offset of [-w, 0, w]) {
      ctx.beginPath();
      ctx.ellipse(rx + offset, ry, Math.max(4, radX), Math.max(4, radY), 0, 0, TWO_PI);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();

    // Draw N marker (yellow) and R marker (cyan).
    const drawMarker = (mx, my, color, text) => {
      ctx.save();
      ctx.beginPath();
      ctx.arc(mx, my, 5, 0, TWO_PI);
      ctx.fillStyle = 'rgba(0, 0, 0, 0.55)';
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = color;
      ctx.stroke();

      ctx.font = 'bold 11px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = '#000000';
      ctx.fillText(text, mx + 8, my + 4);
      ctx.fillStyle = color;
      ctx.fillText(text, mx + 7, my + 3);
      ctx.restore();
    };
    drawMarker(nx, ny, '#ffd23f', 'N');
    drawMarker(rx, ry, '#38e8ff', 'R');
  }

  function drawBrdfLutPreview(nDotV, roughness) {
    if (!lutCanvas) return;
    const w = lutCanvas.width;
    const h = lutCanvas.height;
    const ctx = lutCanvas.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(lutImageCanvas, 0, 0, w, h);

    const cx = clamp(nDotV, 0, 1) * w;
    const cy = (1 - clamp(roughness, 0, 1)) * h;

    ctx.save();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.72)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, 0);
    ctx.lineTo(cx, h);
    ctx.moveTo(0, cy);
    ctx.lineTo(w, cy);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, 4.5, 0, TWO_PI);
    ctx.fillStyle = 'rgba(0, 0, 0, 0.55)';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();

    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = 'rgba(255, 255, 255, 0.88)';
    ctx.fillText('N·V →', w - 36, h - 5);
    ctx.fillText('r ↑', 5, 12);
    ctx.restore();
  }

  function syncEnvironmentUniforms() {
    activePkg = getEnvPackage(state.envId, state.isHDR);
    sphereUniforms.uEnv0.value = activePkg.textures[0];
    sphereUniforms.uEnv1.value = activePkg.textures[1];
    sphereUniforms.uEnv2.value = activePkg.textures[2];
    sphereUniforms.uEnv3.value = activePkg.textures[3];
    sphereUniforms.uEnv4.value = activePkg.textures[4];
    sphereUniforms.uEnv5.value = activePkg.textures[5];
    skyUniforms.uEnv0.value = activePkg.textures[0];
    for (let i = 0; i < 9; i++) {
      shUniformVectors[i].set(
        activePkg.shIrradiance[i][0],
        activePkg.shIrradiance[i][1],
        activePkg.shIrradiance[i][2]
      );
    }
  }

  function update() {
    const rotRad = (state.envRotationDeg * PI) / 180;
    const exposure = 2 ** state.exposureEV;

    sphereUniforms.uAlbedo.value.set(state.albedo[0], state.albedo[1], state.albedo[2]);
    sphereUniforms.uRoughness.value = state.roughness;
    sphereUniforms.uMetallic.value = state.metallic;
    sphereUniforms.uEnvRotation.value = rotRad;
    sphereUniforms.uExposure.value = exposure;
    sphereUniforms.uViewMode.value = state.mode;

    skyUniforms.uEnvRotation.value = rotRad;
    skyUniforms.uExposure.value = exposure;
    skyMesh.visible = state.showSkybox && state.mode !== 4;

    // Update slider readouts.
    root.querySelector('#ibl-roughness').value = state.roughness;
    root.querySelector('#ibl-roughness-value').textContent = state.roughness.toFixed(2);
    root.querySelector('#ibl-metallic').value = state.metallic;
    root.querySelector('#ibl-metallic-value').textContent = state.metallic.toFixed(2);
    root.querySelector('#ibl-rotation').value = state.envRotationDeg;
    root.querySelector('#ibl-rotation-value').textContent = `${Math.round(state.envRotationDeg)}°`;
    root.querySelector('#ibl-exposure').value = state.exposureEV;
    root.querySelector('#ibl-exposure-value').textContent =
      `${state.exposureEV >= 0 ? '+' : ''}${state.exposureEV.toFixed(1)} EV`;

    // Probe geometry and exact CPU evaluation mirroring the fragment shader.
    const P = state.probe.clone().normalize();
    const N = P.clone();
    const V = camera.position.clone().sub(P).normalize();
    const nDotV = clamp(N.dot(V), 0.001, 1);
    const R = N.clone().multiplyScalar(2 * nDotV).sub(V).normalize();

    marker.position.copy(P).multiplyScalar(1.012);
    marker.lookAt(camera.position);

    normalArrow.position.copy(P);
    normalArrow.setDirection(N);
    viewArrow.position.copy(P);
    viewArrow.setDirection(V);
    reflectArrow.position.copy(P);
    reflectArrow.setDirection(R);

    const nArr = N.toArray();
    const vArr = V.toArray();
    const rArr = R.toArray();

    const f0 = [
      mix(0.04, state.albedo[0], state.metallic),
      mix(0.04, state.albedo[1], state.metallic),
      mix(0.04, state.albedo[2], state.metallic)
    ];
    const fresnelPow = Math.pow(1 - nDotV, 5);
    const fIbl = [0, 1, 2].map((c) => {
      const cap = Math.max(1 - state.roughness, f0[c]);
      return f0[c] + (cap - f0[c]) * fresnelPow;
    });
    const kD = [0, 1, 2].map((c) => (1 - fIbl[c]) * (1 - state.metallic));

    const nRot = rotateY(nArr, rotRad);
    const irradiance = evaluateIrradianceSH(activePkg.shIrradiance, nRot[0], nRot[1], nRot[2]);
    const diffuse = [0, 1, 2].map((c) => kD[c] * (state.albedo[c] * INV_PI) * irradiance[c]);

    const rawEnvR = samplePrefilteredCPU(activePkg, rArr, 0, rotRad);
    const prefiltered = samplePrefilteredCPU(activePkg, rArr, state.roughness, rotRad);
    const [lutA, lutB] = sampleFloat2DLut(brdfLut, nDotV, state.roughness);
    const specular = [0, 1, 2].map((c) => prefiltered[c] * (f0[c] * lutA + lutB));

    let linearOut = [diffuse[0] + specular[0], diffuse[1] + specular[1], diffuse[2] + specular[2]];
    let displaySRGB;
    if (state.mode === 1) {
      linearOut = diffuse;
    } else if (state.mode === 2) {
      linearOut = specular;
    } else if (state.mode === 3) {
      linearOut = rawEnvR;
    }

    if (state.mode === 4) {
      const L = new THREE.Vector3(-2, 2, 3).sub(P).normalize();
      const q = Math.max(0, N.dot(L));
      const mult = 0.08 + 0.92 * q;
      linearOut = state.albedo.map((c) => c * mult);
      displaySRGB = linearOut.map(encodeSRGBChannel);
    } else {
      displaySRGB = linearOut.map((c) => encodeSRGBChannel(acesToneMapChannel(c * exposure)));
    }

    readoutValues[0].textContent = `${fmt3(nArr)} / ${fmt3(vArr)}`;
    readoutValues[1].textContent = `${fmt3(rArr)} · N·V = ${nDotV.toFixed(3)}`;
    readoutValues[2].textContent = `${fmt3(f0)} → ${fmt3(fIbl)}`;
    readoutValues[3].textContent = `${fmt3(rawEnvR)}${state.isHDR ? '' : ' [clamped]'}`;
    readoutValues[4].textContent = fmt3(irradiance);
    readoutValues[5].textContent = fmt3(prefiltered);
    readoutValues[6].textContent = `A = ${lutA.toFixed(3)}, B = ${lutB.toFixed(3)}`;
    readoutValues[7].textContent =
      state.mode === 4
        ? `${fmt3Prec(linearOut)} [point + ambient]`
        : `${fmt3Prec(linearOut)} (diff ${fmt3(diffuse)} + spec ${fmt3(specular)})`;
    readoutValues[8].textContent = fmt3Prec(displaySRGB);

    drawEnvMapPreview(nArr, rArr, rotRad, exposure);
    drawBrdfLutPreview(nDotV, state.roughness);

    renderer.render(scene, camera);
  }

  // Wire up view modes.
  const modeValues = ['full', 'diffuse', 'specular', 'mirror', 'point'];
  root.querySelectorAll('input[name="ibl-view"]').forEach((input) => {
    input.addEventListener('change', () => {
      state.mode = modeValues.indexOf(input.value);
      update();
    });
  });

  // Wire up sliders.
  const sliderBindings = [
    ['ibl-roughness', 'roughness'],
    ['ibl-metallic', 'metallic'],
    ['ibl-rotation', 'envRotationDeg'],
    ['ibl-exposure', 'exposureEV']
  ];
  sliderBindings.forEach(([id, key]) => {
    root.querySelector(`#${id}`).addEventListener('input', (event) => {
      state[key] = Number(event.target.value);
      update();
    });
  });

  // Wire up material preset pills.
  const matButtons = root.querySelectorAll('[data-ibl-material]');
  matButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.iblMaterial;
      const preset = MATERIAL_PRESETS[key];
      if (!preset) return;
      state.materialId = key;
      state.albedo = [...preset.albedo];
      state.roughness = preset.roughness;
      state.metallic = preset.metallic;
      matButtons.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      update();
    });
  });

  // Wire up environment preset pills.
  const envButtons = root.querySelectorAll('[data-ibl-env]');
  envButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const nextEnv = btn.dataset.iblEnv;
      if (!nextEnv || nextEnv === state.envId) return;
      state.envId = nextEnv;
      envButtons.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      syncEnvironmentUniforms();
      update();
    });
  });

  // Wire up HDR / skybox checkboxes.
  root.querySelector('#ibl-hdr-toggle').addEventListener('change', (event) => {
    state.isHDR = event.target.checked;
    syncEnvironmentUniforms();
    update();
  });
  root.querySelector('#ibl-skybox-toggle').addEventListener('change', (event) => {
    state.showSkybox = event.target.checked;
    update();
  });

  // Analytical ray-sphere probe picking on click or drag.
  const raycaster = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();
  let dragging = false;

  function pickSurfacePoint(event) {
    const rect = renderer.domElement.getBoundingClientRect();
    pointerNdc.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointerNdc, camera);
    const hits = raycaster.intersectObject(sphereMesh, false);
    if (hits.length > 0) {
      state.probe.copy(hits[0].point).normalize();
      update();
    }
  }

  renderer.domElement.addEventListener('pointerdown', (event) => {
    dragging = true;
    pickSurfacePoint(event);
  });
  window.addEventListener('pointermove', (event) => {
    if (dragging) pickSurfacePoint(event);
  });
  window.addEventListener('pointerup', () => {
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

  renderer.domElement.addEventListener('webglcontextlost', (event) => {
    event.preventDefault();
    status.hidden = false;
    status.textContent = 'The graphics context was lost. Reload the page to restart the IBL lab.';
  });

  syncEnvironmentUniforms();
  update();
  status.hidden = true;
}
