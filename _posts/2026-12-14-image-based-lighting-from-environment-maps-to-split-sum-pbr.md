---
layout: post
title: "Image-Based Lighting: From a Single Point Light to Real-Time PBR Environments"
description: "An interactive, mathematically complete guide to Image-Based Lighting (IBL): replace a point light and constant ambient floor with a 360° HDR environment map, L2 Spherical Harmonics diffuse irradiance, and Epic's split-sum specular approximation."
tags: [computer-vision, graphics, lighting, pbr, hdr, rendering, interactive]
---

In [From a Red Circle to a Sphere]({{ site.baseurl }}{% link _posts/2026-11-05-from-red-circle-to-sphere-depth-normals-lighting.md %}), we turned a flat red disk into a shaded 3D sphere by evaluating a single point light and adding a constant ambient floor:

$$
I = a + (1 - a)\max(0,\, \mathbf{n} \cdot \mathbf{l}).
$$

That chain — **geometry $\to$ surface normal $\to$ light direction $\to$ reflected brightness** — gave the disk convincing 3D curvature. Yet even at its best, the sphere looked like a textbook diagram rather than a painted billiard ball sitting in a room.

Why? Because real objects are almost never illuminated by one tiny lamp plus a flat gray constant $a$. Walk into any room or step outside at dusk and light arrives from **every direction on the sphere surrounding the object**: an overhead window or softbox, a cool blue sky dome, warm light bouncing off the floor, colored reflections from nearby walls.

**Image-Based Lighting (IBL)** replaces the hand-placed lamp and fake ambient floor with a **360° High Dynamic Range (HDR) environment map** — an omnidirectional photograph (or radiance field) capturing the true linear light arriving from every direction. Every pixel in that panorama acts as a light source.

The catch is computational: integrating incoming light over the entire upper hemisphere at every screen pixel, for every roughness and material, is far too expensive to brute-force at 60 frames per second. Modern real-time physically based rendering (PBR) solves this with two precomputation breakthroughs:

1. **Diffuse IBL via Spherical Harmonics (SH):** compress the entire diffuse hemisphere integral into **9 RGB coefficients** (27 floats total) that evaluate in a few multiply-adds.
2. **Specular IBL via the Split-Sum Approximation:** factor the glossy reflection integral into a **prefiltered HDR environment mip-chain** and a single **environment-independent 2D BRDF lookup table (LUT)**.

Below, you can inspect the full pipeline live in WebGL2 before we derive every equation underneath it.

## The interactive IBL lab

Start in **Full PBR IBL** on the same linear red paint `(0.80, 0.025, 0.035)` from the previous sphere post, then switch to **Point light + ambient** to compare the two lighting models side by side. Click or drag anywhere on the sphere to inspect a surface point: the yellow arrow is the **outward normal** $\mathbf{n}$, magenta points **toward the camera** $\mathbf{v}$, and cyan is the **mirror reflection** $\mathbf{r}$. Below the sphere, watch the live equirectangular HDR environment map (with the roughness-dependent GGX specular footprint around $\mathbf{r}$) and the 2D BRDF integration LUT tracking $(\mathbf{n} \cdot \mathbf{v},\, r)$ in real time.

<link rel="stylesheet" href="{{ '/assets/css/ibl-lab.css' | relative_url }}">
<div id="ibl-lab" class="ibl-lab">
  <fieldset class="ibl-lab__modes">
    <legend>Shading view</legend>
    <label><input type="radio" name="ibl-view" value="full" checked> Full PBR IBL</label>
    <label><input type="radio" name="ibl-view" value="diffuse"> Diffuse only (SH)</label>
    <label><input type="radio" name="ibl-view" value="specular"> Specular only (Split-Sum)</label>
    <label><input type="radio" name="ibl-view" value="mirror"> Raw mirror L(R)</label>
    <label><input type="radio" name="ibl-view" value="point"> Point light + ambient</label>
  </fieldset>

  <div class="ibl-lab__viewport" aria-label="Interactive PBR IBL sphere">
    <p class="ibl-lab__status" role="status">Precomputing HDR environment, L2 Spherical Harmonics, and BRDF LUT...</p>
  </div>

  <div class="ibl-lab__maps">
    <div class="ibl-lab__map-card">
      <div class="ibl-lab__map-header">
        <span class="ibl-lab__map-title">Equirectangular HDR environment</span>
        <span class="ibl-lab__map-legend">N (yellow) · R + GGX lobe (cyan)</span>
      </div>
      <canvas class="ibl-lab__env-canvas" width="320" height="160" aria-label="Equirectangular HDR environment map with normal and reflection markers"></canvas>
    </div>
    <div class="ibl-lab__map-card">
      <div class="ibl-lab__map-header">
        <span class="ibl-lab__map-title">2D BRDF LUT (A, B)</span>
        <span class="ibl-lab__map-legend">R = scale A · G = bias B</span>
      </div>
      <canvas class="ibl-lab__lut-canvas" width="160" height="160" aria-label="2D BRDF integration lookup table with live N dot V and roughness crosshair"></canvas>
    </div>
  </div>

  <div class="ibl-lab__controls">
    <fieldset>
      <legend>Material</legend>
      <div class="ibl-lab__pills" role="group" aria-label="Material presets">
        <button type="button" class="ibl-lab__pill" data-ibl-material="red" aria-pressed="true"><span class="ibl-lab__swatch" style="background:#e52b31"></span>Red paint</button>
        <button type="button" class="ibl-lab__pill" data-ibl-material="gold" aria-pressed="false"><span class="ibl-lab__swatch" style="background:#f3c669"></span>Brushed gold</button>
        <button type="button" class="ibl-lab__pill" data-ibl-material="chrome" aria-pressed="false"><span class="ibl-lab__swatch" style="background:#dce3e6"></span>Chrome</button>
        <button type="button" class="ibl-lab__pill" data-ibl-material="clay" aria-pressed="false"><span class="ibl-lab__swatch" style="background:#c9bfb5"></span>Matte clay</button>
      </div>
      <label for="ibl-roughness">Roughness r <output id="ibl-roughness-value">0.25</output></label>
      <input id="ibl-roughness" type="range" min="0.02" max="1" step="0.01" value="0.25">
      <label for="ibl-metallic">Metallic m <output id="ibl-metallic-value">0.00</output></label>
      <input id="ibl-metallic" type="range" min="0" max="1" step="0.01" value="0">
      <label for="ibl-exposure">Exposure <output id="ibl-exposure-value">+0.0 EV</output></label>
      <input id="ibl-exposure" type="range" min="-2" max="2" step="0.1" value="0">
    </fieldset>

    <fieldset>
      <legend>Environment</legend>
      <div class="ibl-lab__pills" role="group" aria-label="HDR environment presets">
        <button type="button" class="ibl-lab__pill" data-ibl-env="studio" aria-pressed="true">Studio Softboxes</button>
        <button type="button" class="ibl-lab__pill" data-ibl-env="sunset" aria-pressed="false">Golden Sunset</button>
        <button type="button" class="ibl-lab__pill" data-ibl-env="neon" aria-pressed="false">Neon Alley</button>
      </div>
      <label for="ibl-rotation">Env rotation <output id="ibl-rotation-value">0°</output></label>
      <input id="ibl-rotation" type="range" min="-180" max="180" step="1" value="0">
      <div class="ibl-lab__toggles">
        <label class="ibl-lab__toggle"><input id="ibl-hdr-toggle" type="checkbox" checked> HDR radiance (uncheck to clamp to LDR [0, 1])</label>
        <label class="ibl-lab__toggle"><input id="ibl-skybox-toggle" type="checkbox" checked> Show 360° skybox backdrop</label>
      </div>
    </fieldset>
  </div>

  <dl class="ibl-lab__readout" aria-label="Selected surface point IBL values"></dl>
  <noscript>JavaScript and WebGL2 are needed for the interactive IBL lab. All derivations and worked numbers below remain available.</noscript>
</div>
<script type="module" src="{{ '/assets/js/ibl-lab.js' | relative_url }}"></script>

Everything in the lab runs genuine PBR IBL math: procedural floating-point HDR environments (`HalfFloat` textures), exact 9-coefficient L2 Spherical Harmonics projection for diffuse irradiance, 64-sample Hammersley GGX filtered importance sampling for the 6 prefiltered specular roughness levels, a real 64×64 integrated BRDF LUT, and ACES filmic tone mapping before sRGB encoding.

## 1. From one lamp to the hemisphere integral

A single directional or point light contributes radiance from one direction $\mathbf{l}$. To shade a non-emissive surface point $\mathbf{p}$ illuminated from **all** directions above its tangent plane, we evaluate Kajiya's rendering equation over the upper hemisphere $\Omega(\mathbf{n})$:

$$
L_o(\mathbf{p}, \omega_o) = \int_{\Omega(\mathbf{n})} f_r(\mathbf{p}, \omega_i, \omega_o)\, L_i(\mathbf{p}, \omega_i)\, (\mathbf{n} \cdot \omega_i)\, d\omega_i,
$$

where:
- $\omega_o = \mathbf{v}$ is the outgoing direction toward the camera,
- $\omega_i$ is an incoming light direction on the hemisphere ($\mathbf{n} \cdot \omega_i \ge 0$),
- $L_i(\mathbf{p}, \omega_i)$ is the incoming radiance arriving from direction $\omega_i$,
- $f_r(\mathbf{p}, \omega_i, \omega_o)$ is the material's Bidirectional Reflectance Distribution Function (BRDF), and
- $(\mathbf{n} \cdot \omega_i)\, d\omega_i$ is the projected solid angle (Lambert's cosine foreshortening factor).

### The distant-environment assumption

Evaluating $L_i(\mathbf{p}, \omega_i)$ separately for every 3D position $\mathbf{p}$ would require tracing rays through the scene. Classical IBL makes one simplifying geometric assumption: **the light sources in the environment are infinitely far away**, so incoming radiance depends only on direction $\omega_i$, not on the point $\mathbf{p}$:

$$
L_i(\mathbf{p}, \omega_i) \approx L_i(\omega_i).
$$

That single approximation lets us store the entire 360° light field of a room, studio, or sky in **one 2D image** (a cubemap or equirectangular panorama). It also defines IBL's boundary: basic distant IBL does not automatically produce local parallax, near-field reflections, or self-shadowing (we return to those in Section 7).

### Splitting diffuse and specular reflection

In the standard metallic-roughness Cook-Torrance microfacet PBR model, the BRDF splits into a Lambertian diffuse lobe and a microfacet specular lobe:

$$
f_r(\omega_i, \omega_o) = k_d \frac{\rho}{\pi} + \frac{D(\mathbf{h})\, F(\omega_o, \mathbf{h})\, G(\omega_i, \omega_o)}{4(\mathbf{n} \cdot \omega_o)(\mathbf{n} \cdot \omega_i)},
$$

where $\mathbf{h} = \frac{\omega_i + \omega_o}{\lVert \omega_i + \omega_o \rVert}$ is the half-vector, $\rho$ is linear base color (albedo), $D$ is the GGX normal distribution function parameterized by roughness $\alpha = r^2$, $G$ is the Smith masking-shadowing term, and $F$ is Schlick's Fresnel reflectance.

The metallic parameter $m \in [0, 1]$ interpolates between dielectrics (plastics, paint, stone — achromatic normal-incidence reflectance $F_0 \approx 0.04$ plus subsurface diffuse color) and conductors (gold, chrome — colored $F_0 = \rho$ and zero diffuse reflection):

$$
F_0 = (1 - m)\cdot 0.04 + m \cdot \rho.
$$

Because light reflected off the surface as specular cannot also enter the surface to scatter diffusely, energy conservation links the diffuse weight $k_d$ to the specular Fresnel reflection. For IBL, where light arrives from an entire hemisphere rather than one half-vector $\mathbf{h}$, Sébastien Lagarde's roughness-attenuated Fresnel gives the diffuse/specular split:

$$
\begin{aligned}
F_{\mathrm{IBL}}(\mathbf{n} \cdot \omega_o, F_0, r) &= F_0 + \left(\max(1 - r,\, F_0) - F_0\right)\left(1 - \mathbf{n} \cdot \omega_o\right)^5, \\
k_d &= (1 - F_{\mathrm{IBL}})(1 - m).
\end{aligned}
$$

Substituting the split BRDF into the rendering equation separates IBL into **two independent integrals**:

$$
\begin{aligned}
L_o(\omega_o) &=
\underbrace{k_d \frac{\rho}{\pi} \int_{\Omega(\mathbf{n})} L_i(\omega_i)\, (\mathbf{n} \cdot \omega_i)\, d\omega_i}_{\text{Diffuse IBL}} \\
&\quad + \underbrace{\int_{\Omega(\mathbf{n})} f_{\mathrm{spec}}(\omega_i, \omega_o)\, L_i(\omega_i)\, (\mathbf{n} \cdot \omega_i)\, d\omega_i}_{\text{Specular IBL}}.
\end{aligned}
$$

Here is the complete precomputation and real-time evaluation pipeline that turns those two integrals into a sub-millisecond pixel shader:

```mermaid
flowchart LR
    ENV["360° HDR Environment Map<br/>L_i(ω) in linear float"] --> SH["Offline / Load-Time:<br/>L2 SH Projection &<br/>Cosine Convolution"]
    ENV --> PREF["Offline / Load-Time:<br/>GGX Importance-Sampled<br/>Prefiltered Mip Chain"]
    BRDF_GEN["One-Time Precompute:<br/>GGX Integration<br/>(Env-Independent)"] --> LUT["2D BRDF LUT<br/>A(N·V, r), B(N·V, r)"]

    SH -->|"9 RGB coeffs<br/>eval at N"| DIFF["Diffuse IBL<br/>k_d · (ρ / π) · E(N)"]
    PREF -->|"sample at (R, r)"| SPEC["Specular IBL<br/>L_pref(R, r) · (F_0·A + B)"]
    LUT -->|"sample at (N·V, r)"| SPEC

    DIFF --> SUM["Linear HDR L_o"]
    SPEC --> SUM
    SUM --> TM["Exposure + ACES Tone Map<br/>+ sRGB Encoding"]
```

## 2. Environment maps and why HDR is non-negotiable

Before we integrate $L_i(\omega_i)$, we have to store a 360° spherical function on a 2D GPU texture.

### Equirectangular projection vs. cubemaps

Most captured light probes (`.hdr` Radiance RGBE or `.exr` OpenEXR files) are distributed in **equirectangular (latitude-longitude)** format, mapping a unit direction $\mathbf{d} = (d_x, d_y, d_z)$ in a right-handed Y-up coordinate frame to texture coordinates $(u, v) \in [0, 1]^2$:

$$
\phi = \operatorname{atan2}(d_x, d_z) \in (-\pi, \pi], \qquad
\theta = \arccos(d_y) \in [0, \pi],
$$

$$
u = \frac{\phi}{2\pi} + \frac{1}{2}, \qquad
v = \frac{\theta}{\pi}.
$$

Equirectangular maps are intuitive to inspect (the interactive lab displays one live beneath the sphere), but they stretch heavily near the north and south poles: a full horizontal row of pixels near $\theta \approx 0$ covers almost zero area on the sphere. Whenever you integrate over an equirectangular map — for example, when projecting Spherical Harmonics — every texel **must** be weighted by its spherical solid angle:

$$
d\omega = \sin\theta\, d\theta\, d\phi.
$$

Forgetting the $\sin\theta$ Jacobian massively over-weights the zenith and nadir! Production engines typically convert equirectangular `.hdr`/`.exr` assets into **cubemaps** or **octahedral maps** at import time for more uniform texel density and hardware-accelerated trilinear filtering.

### Why 8-bit LDR images break IBL

A standard 8-bit JPEG or PNG clamps every pixel to $[0, 1]$ and applies gamma encoding. In the real world, the luminance ratio between a bright light source and ambient sky or shadow is enormous:
- A studio softbox can be **$10\times$ to $20\times$** brighter than the dark studio walls.
- The midday sun disc is **$10{,}000\times$ to $100{,}000\times$** brighter than the blue sky around it, even though it occupies less than $0.002\%$ of the sphere's solid angle!

When an environment map is clamped to $[0, 1]$ (LDR), two catastrophic failures happen simultaneously:

1. **Diffuse lighting flattens and loses directionality.** A bright sun or softbox carries most of the directional energy in the integral $\int L_i(\omega_i)(\mathbf{n} \cdot \omega_i)\, d\omega_i$. Clamping its peak from $12.0$ or $24.0$ down to $1.0$ wipes out over $80\%$ of its energy, leaving the lit side barely brighter than the shadowed side.
2. **Dielectric specular highlights vanish.** Painted surfaces, plastics, glass, and skin only reflect about **$4\%$** of light at normal incidence ($F_0 = 0.04$). The only reason a red painted ball shows a crisp white specular gleam is that $0.04 \times 12.0 \approx 0.48$ is bright! Clamp that softbox to $1.0$, and $0.04 \times 1.0 = 0.04$ disappears into noise.

You can test this directly in the lab by unchecking **HDR radiance** and watching the highlight and numerical readout collapse.

## 3. Diffuse IBL: Irradiance and L2 Spherical Harmonics

Look closely at the diffuse integral:

$$
E(\mathbf{n}) = \int_{\Omega(\mathbf{n})} L_i(\omega_i)\, (\mathbf{n} \cdot \omega_i)\, d\omega_i = \int_{S^2} L_i(\omega_i)\, \max(0,\, \mathbf{n} \cdot \omega_i)\, d\omega_i.
$$

Two properties make $E(\mathbf{n})$ remarkably friendly:

1. **It is completely independent of view direction $\omega_o$ and material properties.** It depends solely on the surface normal $\mathbf{n}$.
2. **It is an extreme low-pass filter.** Convolving $L_i$ with the broad clamped-cosine kernel $h(\theta) = \max(0, \cos\theta)$ blurs away every sharp edge in the environment map. Two nearby normals see almost the exact same hemisphere of light.

One option is to precompute $E(\mathbf{n})$ into a tiny low-resolution **irradiance cubemap** (even $32 \times 32$ per face is plenty). An even more elegant solution, introduced to graphics by **Ramamoorthi and Hanrahan (2001)**, expands both $L_i$ and $E$ in **real Spherical Harmonics (SH)** — the spherical analogue of Fourier series (explored in depth with an interactive 3D lobe and reconstruction lab in [Spherical Harmonics: Fourier Analysis on the Sphere]({{ site.baseurl }}{% link _posts/2026-12-14-spherical-harmonics-fourier-analysis-on-the-sphere.md %})).

### Projection and Funk-Hecke convolution

The real orthonormal SH basis functions $Y_{lm}(\omega)$ are indexed by frequency band $l \ge 0$ and index $m \in \{-l, \dots, l\}$. Projecting the HDR environment map onto the first three bands ($l = 0, 1, 2$ — just **9 basis functions**) yields 9 RGB radiance coefficients:

$$
L_{lm} = \int_{S^2} L_i(\omega)\, Y_{lm}(\omega)\, d\omega \approx \sum_{x, y} L_i(\omega_{x,y})\, Y_{lm}(\omega_{x,y})\, \sin\theta_y\, \Delta\theta\, \Delta\phi.
$$

Just as convolution in the spatial domain becomes multiplication in the Fourier domain, the **Funk-Hecke theorem** states that convolving a spherical function $L_i$ with any rotationally symmetric (zonal) kernel $h(\cos\theta)$ multiplies each SH band $l$ by a single scalar eigenvalue $\hat A_l$:

$$
\hat A_l = 2\pi \int_0^1 u\, P_l(u)\, du,
$$

where $P_l(u)$ is the degree-$l$ Legendre polynomial and $u = \cos\theta$. Computing the first few bands explicitly:

| Band $l$ | Legendre $P_l(u)$ | Eigenvalue $\hat A_l$ | Basis count $(2l+1)$ |
| --- | --- | --- | --- |
| $l = 0$ | $1$ | $\pi$ | $1$ |
| $l = 1$ | $u$ | $\frac{2\pi}{3}$ | $3$ |
| $l = 2$ | $\frac{1}{2}(3u^2 - 1)$ | $\frac{\pi}{4}$ | $5$ |
| $l = 3$ | $\frac{1}{2}(5u^3 - 3u)$ | $0$ | $7$ |
| $l = 4$ | $\frac{1}{8}(35u^4 - 30u^2 + 3)$ | $-\frac{\pi}{24}$ | $9$ |

Notice that $l = 3$ (and every odd band $l \ge 3$) vanishes identically, and $\hat A_4$ is already tiny. How much of the clamped-cosine kernel's total $L^2$ energy is captured by just the first three bands ($l \le 2$)?

By Parseval's identity on the sphere, the squared $L^2$ norm of $\max(0, \cos\theta)$ is $\int_{S^2} \max(0, \cos\theta)^2\, d\omega = 2\pi \int_0^1 u^2\, du = \frac{2\pi}{3} = \frac{128\pi}{192}$. Meanwhile, the energy in bands $l = 0, 1, 2$ is:

$$
\sum_{l=0}^{2} \frac{2l + 1}{4\pi}\, \hat A_l^2
= \frac{\pi}{4} + \frac{\pi}{3} + \frac{5\pi}{64}
= \frac{127\pi}{192}.
$$

Dividing the two gives the exact fraction:

$$
\frac{127}{128} = 99.21875\%.
$$

**Over $99.2\%$ of the clamped-cosine filter's energy sits inside just 9 coefficients!** At render time, we pre-multiply $E_{lm} = \hat A_l L_{lm}$ once per environment and reconstruct diffuse irradiance at any normal $\mathbf{n} = (n_x, n_y, n_z)$ with zero texture fetches:

$$
E(\mathbf{n}) \approx \sum_{l=0}^{2} \sum_{m=-l}^{l} E_{lm}\, Y_{lm}(\mathbf{n}).
$$

That is the exact formula running inside the lab's **Diffuse only (SH)** mode: 27 floating-point numbers encode the entire 360° diffuse lighting of the scene. (Because diffuse irradiance is a smooth polynomial over $\mathbf{n}$, game engines also interpolate these 9 SH vectors across 3D light-probe grids to light moving characters in real time.)

## 4. Specular IBL and the Split-Sum Approximation

Diffuse irradiance was view-independent. Specular IBL is much harder:

$$
L_{\mathrm{spec}}(\omega_o) = \int_{\Omega(\mathbf{n})} f_{\mathrm{spec}}(\omega_i, \omega_o)\, L_i(\omega_i)\, (\mathbf{n} \cdot \omega_i)\, d\omega_i.
$$

Now the integrand depends on **view direction** $\omega_o$, **normal** $\mathbf{n}$, **roughness** $r$, and **base reflectance** $F_0$ — a 5D+ function that cannot be baked into a single 2D map or compressed into 9 SH bands (mirror reflections preserve arbitrarily high frequencies).

### Monte Carlo importance sampling

We can estimate the specular integral numerically by drawing $N$ half-vectors $\mathbf h_k$ distributed according to the GGX microfacet distribution $D_{\mathrm{GGX}}(\mathbf{h})$ (concentrating samples inside the bright reflection lobe rather than wasting them across the hemisphere), reflecting $\mathbf{v}$ across each $\mathbf h_k$ to obtain $\mathbf l_k = 2(\mathbf{v} \cdot \mathbf h_k)\mathbf h_k - \mathbf{v}$, and averaging:

$$
L_{\mathrm{spec}}(\omega_o) \approx \frac{1}{N} \sum_{k=1}^{N} \frac{L_i(\mathbf l_k)\, f_{\mathrm{spec}}(\mathbf l_k, \omega_o)\, (\mathbf{n} \cdot \mathbf l_k)}{p(\mathbf l_k \mid \omega_o)},
$$

where $p(\mathbf l_k \mid \omega_o) = \frac{D(\mathbf h_k)(\mathbf{n} \cdot \mathbf h_k)}{4(\omega_o \cdot \mathbf h_k)}$ is the probability density of sampling direction $\mathbf l_k$ given view $\omega_o$. Offline path tracers evaluate this directly, but taking 64–256 environment fetches per pixel is far too slow for real-time graphics.

### Epic Games' Split-Sum Approximation (Karis, 2013)

In *Real Shading in Unreal Engine 4* (SIGGRAPH 2013), Brian Karis approximated the integral of the product by the **product of two separate integrals** — exact when $L_i$ is constant, and remarkably accurate for realistic environments:

$$
\begin{aligned}
&\int_{\Omega} L_i(\omega_i)\, f_{\mathrm{spec}}(\omega_i, \omega_o)\, (\mathbf{n} \cdot \omega_i)\, d\omega_i \\
&\quad \approx
\underbrace{\left( \frac{\sum_{k=1}^{N} L_i(\mathbf l_k)\, (\mathbf{n} \cdot \mathbf l_k)}{\sum_{k=1}^{N} (\mathbf{n} \cdot \mathbf l_k)} \right)}_{\text{Term 1: Prefiltered } L_{\mathrm{pref}}(\mathbf{r}, r)}
\cdot
\underbrace{\int_{\Omega} f_{\mathrm{spec}}(\omega_i, \omega_o)\, (\mathbf{n} \cdot \omega_i)\, d\omega_i}_{\text{Term 2: BRDF LUT}}.
\end{aligned}
$$

Let's examine each half carefully.

#### Term 1: The Prefiltered Environment Map $L_{\mathrm{pref}}(\mathbf{r}, r)$

To precompute Term 1 without knowing the runtime camera angle $\omega_o$, we make the **isotropic view assumption**: set $\mathbf{v} = \mathbf{n} = \mathbf{r}$ during prefiltering. Now the blurred environment depends only on the reflection direction $\mathbf{r} = \operatorname{reflect}(-\mathbf{v}, \mathbf{n})$ and the roughness $r$.

We store increasingly blurred GGX convolutions in successive **mipmap levels** of the environment texture:
- Mip level $0$ ($r = 0$): sharp mirror environment $L_i(\mathbf{r})$.
- Higher mip levels ($r = 0.2, 0.4, \dots, 1.0$): progressively wider GGX convolutions that need lower texture resolution because high frequencies have already been blurred out.

One practical gotcha when prefiltering HDR environments with a blazing sun or tiny bright lamp: naive Monte Carlo sampling produces bright speckled "fireflies" in medium-roughness mips. Following **Křivánek and Colbert (2008)** (*Filtered Importance Sampling*), we pre-build a box-filtered mip pyramid of the raw HDR map and sample each direction $\mathbf l_k$ at a mip level proportional to the ratio of the sample's solid angle $\omega_s = \frac{1}{N\, p(\mathbf l_k \mid \omega_o)}$ to a base texel's solid angle $\omega_p$:

$$
\mathrm{mip} = \frac{1}{2} \log_2 \left(\frac{\omega_s}{\omega_p}\right).
$$

Our interactive lab runs this exact filtered importance sampler across 6 roughness levels in real time when you switch environments.

What does the $\mathbf{v} = \mathbf{n} = \mathbf{r}$ assumption give up? At steep grazing angles on rough surfaces (like wet asphalt at night), real GGX reflections elongate vertically into long streaks; the isotropic prefilter replaces those streaks with symmetric circular lobes.

#### Term 2: The Environment BRDF (2D Integration LUT)

Term 2 integrates the specular BRDF under a uniform white environment ($L_i \equiv 1$). At first glance it still looks like a 3D function of $(\mathbf{n} \cdot \omega_o,\, r,\, F_0)$. The trick is to substitute Schlick's Fresnel approximation,

$$
F(\omega_o, \mathbf{h}) = F_0 + (1 - F_0)\, F_c, \qquad F_c = (1 - \omega_o \cdot \mathbf{h})^5,
$$

and **factor the constant $F_0$ completely outside the integral**:

$$
\begin{aligned}
&\int_{\Omega} f_{\mathrm{spec}}(\omega_i, \omega_o)\, (\mathbf{n} \cdot \omega_i)\, d\omega_i \\
&\quad = F_0 \cdot \underbrace{\int_{\Omega} \frac{f_{\mathrm{spec}}}{F} (1 - F_c)\, (\mathbf{n} \cdot \omega_i)\, d\omega_i}_{A(\mathbf{n} \cdot \omega_o,\, r)}
+ \underbrace{\int_{\Omega} \frac{f_{\mathrm{spec}}}{F}\, F_c\, (\mathbf{n} \cdot \omega_i)\, d\omega_i}_{B(\mathbf{n} \cdot \omega_o,\, r)}.
\end{aligned}
$$

When we evaluate $A$ and $B$ via GGX importance sampling, the $D(\mathbf{h})$ factor in $f_{\mathrm{spec}}$ cancels identically with $D(\mathbf{h})$ in the GGX sampling PDF $p(\mathbf l_k \mid \omega_o)$, leaving the remarkably clean per-sample weight:

$$
G_{\mathrm{vis}} = \frac{G(\mathbf{n}, \mathbf{v}, \mathbf{l})\, (\mathbf{v} \cdot \mathbf{h})}{(\mathbf{n} \cdot \mathbf{h})\, (\mathbf{n} \cdot \mathbf{v})},
$$

using Schlick-GGX geometry attenuation with the IBL remapping $k = \frac{\alpha}{2} = \frac{r^2}{2}$. Averaging $(1 - F_c)\, G_{\mathrm{vis}}$ and $F_c\, G_{\mathrm{vis}}$ over $N$ Hammersley samples produces two scalars $(A, B) \in [0, 1]^2$ that depend **only on $(\mathbf{n} \cdot \omega_o,\, r)$** — completely independent of the scene's lighting or material color!

We precompute $(A, B)$ **once** into a tiny 2-channel (`RG`) 2D lookup table — you can see it rendered live in the right-hand diagnostic card of the lab above:
- **Red channel ($A$, Fresnel scale):** approaches $1$ across most smooth/frontal angles and tapers near grazing angles where $(1 - F_c) \to 0$.
- **Green channel ($B$, Fresnel bias):** glows bright near the left edge ($\mathbf{n} \cdot \mathbf{v} \to 0$), capturing the strong white grazing Fresnel rim on every dielectric and conductor.

> **A subtle implementation detail:** Because Schlick's $(1 - \omega_o \cdot \mathbf{h})^5$ curve is *already* integrated inside $A$ and $B$, the exact Karis split-sum specular term multiplies $A$ by the normal-incidence **$F_0$**, not by $F_{\mathrm{IBL}}(\mathbf{n} \cdot \mathbf{v})$:
>
> $$
> L_{\mathrm{spec}}(\omega_o) \approx L_{\mathrm{pref}}(\mathbf{r}, r) \cdot \left(F_0 \cdot A(\mathbf{n} \cdot \omega_o, r) + B(\mathbf{n} \cdot \omega_o, r)\right).
> $$
>
> Substituting $F_{\mathrm{IBL}}$ here (a common tutorial shortcut) double-counts the grazing Fresnel boost. We still use $F_{\mathrm{IBL}}$ for the diffuse energy conservation factor $k_d = (1 - F_{\mathrm{IBL}})(1 - m)$.

### Putting the real-time shader together

At runtime, evaluating the entire 360° HDR hemisphere at a pixel reduces to **9 SH multiply-adds** plus **2 texture lookups**:

$$
\begin{aligned}
L_o(\omega_o) &= k_d \frac{\rho}{\pi} E_{\mathrm{SH}}(\mathbf{n}) \\
&\quad + L_{\mathrm{pref}}(\mathbf{r}, r) \cdot \left(F_0 \cdot A(\mathbf{n} \cdot \omega_o, r) + B(\mathbf{n} \cdot \omega_o, r)\right).
\end{aligned}
$$

One subtle caveat of single-scattering microfacet BRDFs is visible right inside the BRDF LUT: at high roughness ($r \to 1$), $A + B$ drops below $1.0$ (the upper region of the LUT looks darker). Physically, rays that bounce once between rough microfacets are discarded instead of scattering a second time, making rough metals slightly too dark. Production engines (such as Filament and modern Unreal Engine) fix this with **multi-scattering energy compensation** (Turquin 2019; Fdez-Agüera 2019), scaling specular energy using $1 - (A + B)$ from the exact same LUT.

## 5. Tone mapping and a worked point

Because $L_i(\omega_i)$ is true HDR linear radiance, the outgoing radiance $L_o(\omega_o)$ regularly exceeds $1.0$ on specular highlights and brightly lit diffuse surfaces. Sending values above $1.0$ straight to an sRGB monitor clips channels to harsh flat white and shifts hues.

Instead, the lab applies an exposure multiplier $2^{\mathrm{EV}}$, compresses HDR luminance smoothly into $[0, 1]$ with the **ACES filmic tone-mapping curve** (Narkowicz fit),

$$
T(x) = \operatorname{clamp}\!\left(\frac{x(2.51x + 0.03)}{x(2.43x + 0.59) + 0.14},\; 0,\; 1\right),
$$

and finally applies the IEC 61966-2-1 linear-to-sRGB transfer function.

### A worked point from the lab's default state

Leave the lab on its landing preset: **Red paint** ($\rho = (0.80, 0.025, 0.035)$, $r = 0.25$, $m = 0.0$), **Studio Softboxes**, exposure $0.0\text{ EV}$, and the default probed point near the upper-left key highlight:

$$
\mathbf{p} = \mathbf{n} = (-0.250,\, 0.400,\, 0.882).
$$

With the camera at $(0, 0, 3.6)$:

$$
\mathbf{v} = \frac{(0, 0, 3.6) - \mathbf{p}}{\lVert (0, 0, 3.6) - \mathbf{p} \rVert} = (0.091,\, -0.145,\, 0.985),
\qquad
\mathbf{n} \cdot \mathbf{v} = 0.788.
$$

Reflecting $-\mathbf{v}$ across $\mathbf{n}$ gives:

$$
\mathbf{r} = 2(\mathbf{n} \cdot \mathbf{v})\mathbf{n} - \mathbf{v} = (-0.485,\, 0.775,\, 0.405),
$$

which points straight into the overhead-left warm key softbox. Now compare the exact numbers in **HDR** versus **LDR (clamped to $[0, 1]$)**:

| Quantity at $\mathbf{p} = (-0.25, 0.40, 0.882)$ | HDR environment | LDR clamped $[0, 1]$ |
| --- | --- | --- |
| Dielectric $F_0$ / diffuse weight $k_d$ | $0.040$ / $0.960$ | $0.040$ / $0.960$ |
| Raw mirror radiance $L_i(\mathbf{r})$ | $(12.14,\, 11.34,\, 10.44)$ | $(1.00,\, 1.00,\, 1.00)$ |
| Diffuse irradiance $E(\mathbf{n})$ (L2 SH) | $(4.54,\, 4.50,\, 4.53)$ | $(0.74,\, 0.76,\, 0.79)$ |
| Diffuse IBL $k_d \frac{\rho}{\pi} E(\mathbf{n})$ | $(1.110,\, 0.034,\, 0.048)$ | $(0.181,\, 0.006,\, 0.008)$ |
| Prefiltered specular $L_{\mathrm{pref}}(\mathbf{r}, 0.25)$ | $(10.11,\, 9.45,\, 8.70)$ | $(0.87,\, 0.87,\, 0.87)$ |
| BRDF LUT $(A,\, B)$ at $(0.788,\, 0.25)$ | $(0.979,\, 0.001)$ | $(0.979,\, 0.001)$ |
| Specular IBL $L_{\mathrm{pref}} \cdot (F_0 A + B)$ | $(0.404,\, 0.377,\, 0.347)$ | $(0.035,\, 0.035,\, 0.035)$ |
| Combined linear $L_o$ | $(1.513,\, 0.411,\, 0.396)$ | $(0.215,\, 0.040,\, 0.043)$ |
| ACES + sRGB display RGB | $(0.944,\, 0.768,\, 0.759)$ | $(0.604,\, 0.195,\, 0.206)$ |

Look at the specular row. Because red paint is a dielectric, $F_0 A + B = 0.04 \times 0.979 + 0.00074 \approx 0.040$ — it reflects only **$4\%$** of incoming specular light! In HDR, $4\%$ of the prefiltered $10.11$ softbox still produces a crisp $(0.404, 0.377, 0.347)$ warm-white highlight that rides cleanly on top of the deep red diffuse body. Clamp the environment to LDR and that highlight collapses by **$11.7\times$** to $(0.035, 0.035, 0.035)$, while diffuse irradiance simultaneously drops by **$84\%$**.

## 6. Experiments worth trying

1. **Point light + ambient vs. Full PBR IBL:** keep **Red paint** selected and toggle between **Point light + ambient** and **Full PBR IBL**. Notice how IBL immediately supplies colored fill from the cool right panel, warm rim separation, and crisp specular reflections — none of which exist in the constant-ambient model.
2. **Watch HDR collapse into LDR:** stay on **Red paint** (or **Golden Sunset**) and toggle **HDR radiance** off and on. Watch both the sphere and the readout's `Raw env radiance L_i(R)` and `Specular IBL` rows.
3. **See roughness widen the GGX lobe:** switch to **Chrome** (`Metallic 1.0`), then drag **Roughness** from `0.02` to `1.00`. Watch the dashed cyan GGX cone on the equirectangular map expand from a pinpoint to cover a broad swath of the panorama as the sharp studio softboxes blur into soft gradients.
4. **Track the grazing Fresnel rim on the BRDF LUT:** switch to **Specular only (Split-Sum)** on **Red paint** (`Metallic 0.0`, `Roughness 0.15`). Drag the probe from the center of the sphere ($\mathbf{n} \cdot \mathbf{v} \approx 1.0$) all the way out to the silhouette edge ($\mathbf{n} \cdot \mathbf{v} \to 0.0$). Watch the crosshair slide left into the glowing green bias region $B$ of the BRDF LUT as the edge of the red ball turns into a bright mirror!
5. **Dielectric vs. Conductor color:** switch to **Neon Alley**, pick **Brushed gold**, and drag **Metallic** from `0.0` to `1.0`. At `0.0`, the cyan and magenta reflections sit on top as untinted colored lights over a gold diffuse body; at `1.0`, diffuse drops to zero (`k_d = 0`) and $F_0 = \rho$ tints every reflection through gold's spectral reflectance.
6. **Low-pass nature of diffuse SH:** switch to **Diffuse only (SH)** in **Neon Alley** and drag **Env rotation** slowly across $360^\circ$. Even though the raw neon signs have razor-sharp edges, the L2 SH diffuse sphere rotates as a silky, smooth cyan-magenta-amber gradient — the visual signature of the $\frac{127}{128}$ cosine low-pass filter.

## 7. Real-world limits and where IBL goes next

Distant IBL solves omnidirectional lighting cleanly, but its core assumption — $L_i(\mathbf{p}, \omega_i) \approx L_i(\omega_i)$ — leaves four real-world phenomena that modern graphics and vision pipelines layer on top:

- **Self-occlusion and contact shadows:** a point inside a deep crease or beneath an overhang cannot actually see the full hemisphere of the environment map. Engines multiply diffuse and specular IBL by **ambient occlusion** (baked AO, SSAO, GTAO, or bent normals that steer the lookup toward the unoccluded cone).
- **Local parallax:** inside a room, reflections shift as you walk past a window or mirror. Game engines place **local reflection probes** and intersect $\mathbf{r}$ against a proxy bounding box (**box-projected cubemaps**) to restore approximate parallax.
- **Dynamic global illumination:** static environment maps don't react when a door opens or a red car drives past a white wall. Modern pipelines blend multiple interpolated light probes, real-time ray-traced reflections, or neural radiance caches.
- **Inverse rendering and relighting in computer vision:** running IBL **backward** — estimating an HDR environment map (or SH coefficients) from a single LDR image alongside geometry and material albedo — is one of the central problems in neural relighting, virtual object insertion, and 3D reconstruction.

Our chain from the previous post has now grown into the core real-time PBR pipeline: **geometry $\to$ normals & view vectors $\to$ 360° HDR environment $\to$ L2 SH diffuse irradiance + split-sum specular IBL $\to$ tone-mapped display**.

## Further reading

- [Spherical Harmonics: Fourier Analysis on the Sphere for Graphics and Vision]({{ site.baseurl }}{% link _posts/2026-12-14-spherical-harmonics-fourier-analysis-on-the-sphere.md %}) — a dedicated interactive deep dive into the $Y_{lm}$ basis lobes, Funk-Hecke convolution, Gibbs ringing, and 3D Gaussian Splatting.
- [From a Red Circle to a Sphere: Depth, Surface Normals, and Light]({{ site.baseurl }}{% link _posts/2026-11-05-from-red-circle-to-sphere-depth-normals-lighting.md %}) — the direct predecessor to this post, deriving surface height, normals, and single-light diffuse shading.
- [SDR and HDR Contrast Comparison]({{ site.baseurl }}{% link _posts/2025-12-30-sdr-hdr-contrast-comparison.md %}) and [How Cameras and Eyes See Light]({{ site.baseurl }}{% link _posts/2025-09-22-how-cameras-and-eyes-ses-light-from-spectra-to-illuminants.md %}) — for dynamic range, radiance, and linear-vs-display encoding.
- [Hollywood Color Pipeline: Dailies, DI, and Show LUTs]({{ site.baseurl }}{% link _posts/2026-02-14-hollywood-color-pipeline-dailies-di-show-lut.md %}) — for ACES and filmic tone-mapping workflows.
- Paul Debevec, [*Rendering Synthetic Objects into Real Scenes*](https://www.pauldebevec.com/Research/IBL/) (SIGGRAPH 1998) — the foundational paper that introduced HDR light probes and Image-Based Lighting.
- Ravi Ramamoorthi and Pat Hanrahan, [*An Efficient Representation for Irradiance Environment Maps*](https://cseweb.ucsd.edu/~ravir/papers/envmap/envmap.pdf) (SIGGRAPH 2001) — the 9-coefficient L2 Spherical Harmonics derivation.
- Brian Karis, [*Real Shading in Unreal Engine 4*](https://blog.selfshadow.com/publications/s2013-shading-course/karis/s2013_pbs_epic_notes_v2.pdf) (SIGGRAPH 2013) — the split-sum specular IBL approximation and 2D BRDF LUT.
- Sébastien Lagarde and Charles de Rousiers, [*Moving Frostbite to Physically Based Rendering 3.0*](https://seblagarde.wordpress.com/wp-content/uploads/2015/07/course_notes_moving_frostbite_to_pbr_v32.pdf) (SIGGRAPH 2014) — production notes on IBL energy conservation, specular occlusion, and local probe parallax.
- Matt Pharr, Wenzel Jakob, and Greg Humphreys, [*Physically Based Rendering: Infinite Lights*](https://pbr-book.org/4ed/Light_Sources/Infinite_Lights) (4th ed.) — radiometric formulation and importance sampling of environment maps.
