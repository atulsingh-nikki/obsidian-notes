---
layout: post
title: "Spherical Harmonics: Fourier Analysis on the Sphere for Graphics and Vision"
description: "An interactive 3D guide to Spherical Harmonics (SH): explore real basis lobes from l = 0 to l = 3, project HDR environments, derive the Funk-Hecke cosine-lobe theorem, and see why SH powers both real-time IBL and 3D Gaussian Splatting."
tags: [computer-vision, graphics, mathematics, lighting, spherical-harmonics, rendering, interactive]
---

In [Image-Based Lighting: From a Single Point Light to Real-Time PBR Environments]({{ site.baseurl }}{% link _posts/2026-12-14-image-based-lighting-from-environment-maps-to-split-sum-pbr.md %}), we compressed an entire 360° HDR environment's diffuse lighting into **9 RGB numbers** — 27 floats in total — and still recovered over $99.2\%$ of the clamped-cosine irradiance energy at every normal on the sphere.

At first glance, that sounds almost suspicious. How can 9 numbers replace a 32,000-pixel panorama? And why do the exact same functions — **Spherical Harmonics (SH)** — reappear across real-time game lighting, [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/), diffusion MRI, and the $s, p, d, f$ electron orbitals of quantum mechanics?

The short answer is that **Spherical Harmonics are the Fourier series of the unit sphere**. Just as any periodic function on a circle decomposes into sines and cosines ordered from low to high frequency, any smooth directional function on a sphere decomposes into orthogonal harmonic bands $l = 0, 1, 2, 3, \dots$

Below, explore the 3D basis lobes and watch real HDR environments project onto Spherical Harmonics band by band before we derive the mathematics underneath.

## The interactive Spherical Harmonics lab

Start in **Basis lobes** mode (drag anywhere on the viewport to orbit in 3D). Click any `(l, m)` cell in the pyramid to inspect its shape — teal marks positive lobes ($Y_{lm} > 0$), coral marks negative lobes ($Y_{lm} < 0$), and the red, green, and blue axes mark $+x$, $+y$, and $+z$. Slide **Lobe morph** down to `0.00` to map the exact same function onto the unit sphere. Then switch to **Radiance $L_i(\omega)$** and **Diffuse irradiance $E(\mathbf{n})$** to compare band-by-band SH reconstructions against exact ground truth.

<link rel="stylesheet" href="{{ '/assets/css/sh-lab.css' | relative_url }}">
<div id="sh-lab" class="sh-lab">
  <fieldset class="sh-lab__modes">
    <legend>Lab view</legend>
    <label><input type="radio" name="sh-mode" value="basis" checked> Basis lobes Y(l, m)</label>
    <label><input type="radio" name="sh-mode" value="radiance"> Radiance L(ω) reconstruction</label>
    <label><input type="radio" name="sh-mode" value="irradiance"> Diffuse irradiance E(n)</label>
  </fieldset>

  <div class="sh-lab__viewport" aria-label="Interactive 3D Spherical Harmonics viewport">
    <p class="sh-lab__status" role="status">Loading 3D Spherical Harmonics lab...</p>
    <p class="sh-lab__hint">Drag to orbit · X red · Y green · Z blue</p>
  </div>

  <div id="sh-basis-panel" class="sh-lab__panel">
    <div class="sh-lab__controls-row">
      <strong>Select harmonic (l, m)</strong>
      <span class="sh-lab__legend-dots">
        <span><span class="sh-lab__dot sh-lab__dot--pos"></span>Positive</span>
        <span><span class="sh-lab__dot sh-lab__dot--neg"></span>Negative</span>
      </span>
    </div>
    <div class="sh-lab__pyramid" role="group" aria-label="Spherical Harmonics basis pyramid for bands l = 0 to 3"></div>
    <label class="sh-lab__slider-label" for="sh-morph">Lobe morph (0 = unit sphere · 1 = 3D lobes) <output id="sh-morph-value">1.00</output></label>
    <input id="sh-morph" type="range" min="0" max="1" step="0.01" value="1">
  </div>

  <div id="sh-signal-panel" class="sh-lab__panel" hidden>
    <div class="sh-lab__grid">
      <div>
        <div style="font-size:0.85rem;font-weight:700;margin-bottom:0.4rem;">Target environment</div>
        <div class="sh-lab__pills" role="group" aria-label="Target lighting signal">
          <button type="button" class="sh-lab__pill" data-sh-signal="studio" aria-pressed="true">Studio Softboxes</button>
          <button type="button" class="sh-lab__pill" data-sh-signal="sunset" aria-pressed="false">Golden Sunset</button>
          <button type="button" class="sh-lab__pill" data-sh-signal="neon" aria-pressed="false">Neon Alley</button>
          <button type="button" class="sh-lab__pill" data-sh-signal="spotlight" aria-pressed="false">Single Spotlight</button>
        </div>
      </div>
      <div>
        <label class="sh-lab__slider-label" for="sh-band">Max SH band <output id="sh-band-value">L = 2 (9 coeffs)</output></label>
        <input id="sh-band" type="range" min="0" max="3" step="1" value="2">
        <label class="sh-lab__toggle"><input id="sh-exact-toggle" type="checkbox"> Show exact ground-truth target on 3D sphere</label>
      </div>
    </div>

    <div class="sh-lab__charts">
      <div class="sh-lab__chart-card">
        <div class="sh-lab__chart-header">
          <span class="sh-lab__chart-title">SH coefficient spectrum (16 harmonics)</span>
          <span class="sh-lab__chart-sub">Magnitude per (l, m)</span>
        </div>
        <canvas class="sh-lab__spectrum-canvas" width="320" height="128" aria-label="Bar chart of projected Spherical Harmonics coefficients across bands 0 to 3"></canvas>
      </div>
      <div class="sh-lab__chart-card">
        <div class="sh-lab__chart-header">
          <span class="sh-lab__chart-title">Equirectangular comparison</span>
          <span class="sh-lab__chart-sub">Top: exact · Bottom: SH</span>
        </div>
        <canvas class="sh-lab__compare-canvas" width="240" height="128" aria-label="Top and bottom equirectangular comparison between exact target and Spherical Harmonics reconstruction"></canvas>
      </div>
    </div>
  </div>

  <dl class="sh-lab__readout" aria-label="Spherical Harmonics numerical readout"></dl>
  <noscript>JavaScript and WebGL are required for the interactive 3D Spherical Harmonics lab. All equations and worked tables below remain available.</noscript>
</div>
<script type="module" src="{{ '/assets/js/sh-lab.js' | relative_url }}"></script>

## 1. Why Fourier series need a spherical cousin

On the unit circle $S^1$ (a 1D periodic domain parameterized by angle $\phi \in [0, 2\pi)$), Fourier analysis builds every smooth function out of sines and cosines:

$$
f(\phi) = \frac{a_0}{2} + \sum_{k=1}^{\infty} \left(a_k \cos(k\phi) + b_k \sin(k\phi)\right).
$$

Why those specific functions? Because $\cos(k\phi)$ and $\sin(k\phi)$ are the **eigenfunctions of the 1D Laplacian** $\frac{d^2}{d\phi^2}$ on the circle:

$$
\frac{d^2}{d\phi^2} \cos(k\phi) = -k^2 \cos(k\phi).
$$

Now move from a circle $S^1$ to the surface of a 3D unit sphere $S^2$, parameterized by spherical angles $(\theta, \phi)$ or unit vectors $\omega = (x, y, z)$ with $x^2 + y^2 + z^2 = 1$. You might be tempted to apply a 2D Fourier transform directly to an equirectangular $(\theta, \phi)$ image — but that fails badly at the north and south poles, where $\theta = 0$ and $\theta = \pi$ collapse an entire row of pixels to a single point and break rotational symmetry.

Instead, we ask the exact same geometric question on $S^2$: what are the smooth, globally defined **eigenfunctions of the spherical Laplacian** $\Delta_{S^2}$?

$$
\Delta_{S^2} Y_l^m(\theta, \phi) = -l(l + 1)\, Y_l^m(\theta, \phi),
$$

where the angular Laplacian in spherical coordinates is

$$
\Delta_{S^2} = \frac{1}{\sin\theta}\frac{\partial}{\partial\theta}\left(\sin\theta\,\frac{\partial}{\partial\theta}\right) + \frac{1}{\sin^2\theta}\frac{\partial^2}{\partial\phi^2}.
$$

Its solutions are the **Spherical Harmonics** $Y_l^m(\theta, \phi)$, organized into a pyramid indexed by two integers:
- **Band (degree) $l \in \{0, 1, 2, \dots\}$:** controls overall angular frequency (higher $l$ means finer directional detail and more lobes).
- **Order $m \in \{-l, -l + 1, \dots, +l\}$:** distinguishes the $2l + 1$ independent orientations within band $l$.

Because band $l$ contributes $2l + 1$ basis functions, truncating at maximum band $L$ uses exactly

$$
\sum_{l=0}^{L} (2l + 1) = (L + 1)^2
$$

basis functions: $1$ function for $L = 0$, $4$ for $L = 1$, $9$ for $L = 2$, and $16$ for $L = 3$.

```mermaid
flowchart TD
    L0["Band l = 0 · 1 fn · (0,0)<br/>Constant ambient (s orbital)"]
    L1["Band l = 1 · 3 fns · (-1, 0, +1)<br/>Dipole / linear gradient (p orbitals)"]
    L2["Band l = 2 · 5 fns · (-2 .. +2)<br/>Quadrupole lobes (d orbitals) · 9 total"]
    L3["Band l = 3 · 7 fns · (-3 .. +3)<br/>Octupole lobes (f orbitals) · 16 total"]
    L0 --> L1 --> L2 --> L3
```

## 2. Anatomy of the real basis functions

In physics, Spherical Harmonics are often written in complex form using $e^{im\phi}$. In computer graphics and vision — where radiance, RGB color, and opacity are real-valued — we combine $+m$ and $-m$ into the **real orthonormal Spherical Harmonics**:

$$
Y_{lm}(\theta, \phi) =
\begin{cases}
\sqrt{2}\, K_l^m \cos(m\phi)\, P_l^m(\cos\theta), & m > 0, \\
K_l^0\, P_l^0(\cos\theta), & m = 0, \\
\sqrt{2}\, K_l^{\lvert m \rvert} \sin(\lvert m \rvert \phi)\, P_l^{\lvert m \rvert}(\cos\theta), & m < 0,
\end{cases}
$$

where $P_l^m$ is the associated Legendre polynomial and the normalization constant

$$
K_l^m = \sqrt{\frac{2l + 1}{4\pi}\,\frac{(l - m)!}{(l + m)!}}
$$

ensures that every basis function has unit $L^2$ norm on the sphere.

### Low-order polynomials in Cartesian coordinates

A major reason SH is so fast in GPU shaders is that you **never** need `acos`, `atan2`, or Legendre recurrences at runtime! Substituting $x = \sin\theta\cos\phi$, $y = \sin\theta\sin\phi$, and $z = \cos\theta$ collapses every real Spherical Harmonic into a tiny homogeneous polynomial of degree $l$ in $(x, y, z)$:

| Band $l$ | Order $m$ | Exact polynomial $Y_{lm}(x, y, z)$ | Numeric form | Cosine $\hat A_l$ |
| --- | --- | --- | --- | --- |
| $0$ | $0$ | $\frac{1}{2}\sqrt{\frac{1}{\pi}}$ | $0.2821$ | $\pi$ |
| $1$ | $-1$ | $\sqrt{\frac{3}{4\pi}}\, y$ | $0.4886\, y$ | $\frac{2\pi}{3}$ |
| $1$ | $0$ | $\sqrt{\frac{3}{4\pi}}\, z$ | $0.4886\, z$ | $\frac{2\pi}{3}$ |
| $1$ | $+1$ | $\sqrt{\frac{3}{4\pi}}\, x$ | $0.4886\, x$ | $\frac{2\pi}{3}$ |
| $2$ | $-2$ | $\frac{1}{2}\sqrt{\frac{15}{\pi}}\, xy$ | $1.0925\, xy$ | $\frac{\pi}{4}$ |
| $2$ | $-1$ | $\frac{1}{2}\sqrt{\frac{15}{\pi}}\, yz$ | $1.0925\, yz$ | $\frac{\pi}{4}$ |
| $2$ | $0$ | $\frac{1}{4}\sqrt{\frac{5}{\pi}}\,(3z^2 - 1)$ | $0.3154\,(3z^2 - 1)$ | $\frac{\pi}{4}$ |
| $2$ | $+1$ | $\frac{1}{2}\sqrt{\frac{15}{\pi}}\, xz$ | $1.0925\, xz$ | $\frac{\pi}{4}$ |
| $2$ | $+2$ | $\frac{1}{4}\sqrt{\frac{15}{\pi}}\,(x^2 - y^2)$ | $0.5463\,(x^2 - y^2)$ | $\frac{\pi}{4}$ |

Band $l = 3$ adds 7 cubic polynomials such as $Y_{3,0} = \frac{1}{4}\sqrt{\frac{7}{\pi}}\,z(5z^2 - 3)$ and $Y_{3,-2} = \frac{1}{2}\sqrt{\frac{105}{\pi}}\,xyz$ — click the bottom row of the pyramid in the lab above to inspect all seven 3D octupole shapes.

Notice how the $m = 0$ column ($Y_{0,0}, Y_{1,0}, Y_{2,0}, Y_{3,0}$) depends **only on $z = \cos\theta$** and is completely symmetric around the $z$ axis. Those rotationally symmetric functions are called **zonal harmonics**, and they are the key to spherical convolution in Section 4.

## 3. Orthonormality, projection, and Gibbs ringing

The real SH functions form a **complete orthonormal basis** for square-integrable functions on the sphere $L^2(S^2)$:

$$
\int_{S^2} Y_{lm}(\omega)\, Y_{l'm'}(\omega)\, d\omega = \delta_{ll'}\,\delta_{mm'},
$$

where the differential solid angle is $d\omega = \sin\theta\, d\theta\, d\phi$.

### Analysis (Projection) and Synthesis (Reconstruction)

Because the basis is orthonormal, projecting any spherical signal $f(\omega)$ onto Spherical Harmonics is just an inner product:

$$
c_{lm} = \int_{S^2} f(\omega)\, Y_{lm}(\omega)\, d\omega
\approx \sum_{x, y} f(\omega_{x,y})\, Y_{lm}(\omega_{x,y})\, \sin\theta_y\,\Delta\theta\,\Delta\phi.
$$

To reconstruct $f$ up to band $L$, we simply take the weighted sum of the basis functions:

$$
\tilde f_L(\omega) = \sum_{l=0}^{L} \sum_{m=-l}^{l} c_{lm}\, Y_{lm}(\omega).
$$

Two classical theorems from Hilbert-space analysis carry straight over from 1D Fourier series:

1. **Best $L^2$ approximation:** Among all degree-$L$ spherical polynomials, the truncated projection $\tilde f_L$ uniquely minimizes the integrated squared error $\int_{S^2} \lvert f(\omega) - g(\omega) \rvert^2\, d\omega$.
2. **Parseval's identity:** Total squared signal energy on the sphere equals the sum of squared SH coefficients:
   $$
   \int_{S^2} \lvert f(\omega) \rvert^2\, d\omega = \sum_{l=0}^{\infty} \sum_{m=-l}^{l} \lvert c_{lm} \rvert^2.
   $$
   That lets us measure the exact fraction of signal energy captured by bands $0 \dots L$ directly from the coefficient vector — which is what the lab's spectrum bar chart and readout report live.

### The price of sharp edges: Gibbs ringing

What happens when you project a **discontinuous** or razor-sharp signal (like a tiny HDR sun disc or a single spotlight) onto only $L = 2$ or $L = 3$ bands? Just like truncating a 1D Fourier series of a square wave, the reconstruction overshoots and undershoots around the bright peak, creating **negative sidelobes** (Gibbs ringing).

That is why low-order SH is a **poor** representation for mirror specular reflections or raw HDR skyboxes — in the lab's **Radiance $L(\omega)$** mode, even 16 harmonics ($L = 3$) capture less than $40\%$ of the energy of sharp studio softboxes or a spotlight.

Yet the moment you convolve that exact same environment with a diffuse Lambertian surface, everything changes.

## 4. Two superpowers: Rotation and Funk-Hecke convolution

Spherical Harmonics have two structural properties that no naive cubemap or 2D Fourier transform shares.

### Superpower 1: Rotational invariance (no cross-band aliasing)

Suppose you rotate an environment map by any 3D rotation $R \in SO(3)$ to form $f_R(\omega) = f(R^{-1}\omega)$, and then project it onto SH. Because the spherical Laplacian $\Delta_{S^2}$ is rotationally invariant, **a 3D rotation maps every band $l$ strictly onto itself**:

$$
c'_{lm} = \sum_{m'=-l}^{l} D^{(l)}_{m, m'}(R)\, c_{lm'},
$$

where $D^{(l)}(R)$ is a $(2l + 1) \times (2l + 1)$ orthogonal matrix (the Wigner $D$-matrix). Energy **never** leaks from band $l$ into band $l'$, and the band norm $\sum_m \lvert c_{lm} \rvert^2$ is strictly invariant under arbitrary 3D rotations.

In practice, this means a low-band SH lighting probe never flickers, aliases, or shifts energy as an object or environment rotates — unlike a low-resolution grid where a bright lamp hops abruptly from one texel to the next.

### Superpower 2: The Funk-Hecke theorem (convolution becomes multiplication)

Now suppose we convolve a spherical function $L_i(\omega)$ with any **rotationally symmetric (zonal) kernel** $h(\mathbf{n} \cdot \omega)$:

$$
(L_i * h)(\mathbf{n}) = \int_{S^2} L_i(\omega)\, h(\mathbf{n} \cdot \omega)\, d\omega.
$$

Evaluating that integral directly at every normal $\mathbf{n}$ is $O(N_{\text{texels}})$ per surface point. The **Funk-Hecke theorem** turns spherical convolution into a single scalar multiplication per band $l$:

$$
(L_i * h)_{lm} = \hat h_l\, L_{lm},
\qquad
\hat h_l = 2\pi \int_{-1}^{1} h(u)\, P_l(u)\, du,
$$

where $P_l(u)$ is the ordinary degree-$l$ Legendre polynomial!

### Why diffuse irradiance vanishes at $l = 3$ (a two-line proof)

For diffuse Lambertian IBL, the convolution kernel is the clamped cosine $h(u) = \max(0, u)$. Plugging $h(u) = \max(0, u)$ into the Funk-Hecke integral gives the Ramamoorthi & Hanrahan (2001) eigenvalues:

$$
\hat A_l = 2\pi \int_0^1 u\, P_l(u)\, du \implies
\hat A_0 = \pi,\quad
\hat A_1 = \frac{2\pi}{3},\quad
\hat A_2 = \frac{\pi}{4},\quad
\hat A_3 = 0,\quad
\hat A_4 = -\frac{\pi}{24}.
$$

Why does $\hat A_3$ — and in fact **every odd band $l = 3, 5, 7, \dots$** — vanish identically? Write the clamped cosine as a sum of an odd linear term and an even absolute-value term:

$$
\max(0, u) = \frac{u + \lvert u \rvert}{2}.
$$

Now multiply by $P_l(u)$ for any odd $l \ge 3$ and integrate over $[-1, 1]$:
1. $P_l(u)$ is orthogonal to $u = P_1(u)$, so $\int_{-1}^{1} u\, P_l(u)\, du = 0$.
2. Because $\lvert u \rvert$ is **even** and $P_l(u)$ is **odd**, their product $\lvert u \rvert P_l(u)$ is an odd function on $[-1, 1]$, so $\int_{-1}^{1} \lvert u \rvert P_l(u)\, du = 0$!

Therefore $\hat A_l = 0$ for every odd $l \ge 3$. Adding the 7 functions of band $l = 3$ to a diffuse irradiance probe contributes **literally zero**!

### Verified numbers from the lab: Radiance vs. Irradiance

Compare the lab's exact numerical $L^2$ energy capture and RMS error across bands $L = 0, 1, 2, 3$ for two contrasting scenes — **Studio Softboxes** (three sharp HDR area lights) and **Single Spotlight** (a single tight cone):

| Max band $L$ (coeffs) | Studio: Raw $L_i$ energy (RMSE) | Studio: Diffuse $E$ energy (RMSE) | Spotlight: Raw $L_i$ energy (RMSE) | Spotlight: Diffuse $E$ energy (RMSE) |
| --- | --- | --- | --- | --- |
| $L = 0$ ($1$) | $10.47\%$ ($1.3085$) | $73.38\%$ ($0.8573$) | $3.73\%$ ($0.9723$) | $51.39\%$ ($0.5844$) |
| $L = 1$ ($4$) | $18.86\%$ ($1.2456$) | $98.05\%$ ($0.2322$) | $10.22\%$ ($0.9389$) | $91.14\%$ ($0.2495$) |
| $L = 2$ ($9$) | $22.77\%$ ($1.2153$) | **$99.66\%$ ($0.0967$)** | $20.10\%$ ($0.8858$) | **$99.64\%$ ($0.0500$)** |
| $L = 3$ ($16$) | $38.08\%$ ($1.0882$) | **$99.66\%$ ($0.0967$)** | $32.17\%$ ($0.8161$) | **$99.64\%$ ($0.0500$)** |

Notice two things immediately:
- On **raw radiance**, 9 coefficients capture barely $20\text{–}23\%$ of the energy because the softboxes and spotlight have sharp high-frequency edges.
- On **diffuse irradiance**, those exact same 9 coefficients ($L = 2$) capture **$99.64\text{–}99.66\%$** of the exact hemisphere integral — and moving to $L = 3$ leaves both energy and RMSE unchanged to the last digit because $\hat A_3 = 0$.

## 5. Where Spherical Harmonics show up today

Once you recognize SH as "compact, rotation-friendly Fourier series on directions," you start seeing it everywhere in modern graphics, vision, and physics:

- **Real-time diffuse IBL & light-probe grids:** Game engines store 9 RGB SH coefficients at sparse 3D probe points throughout a level and trilinearly interpolate those 27 floats to light dynamic characters smoothly as they walk from a sunlit doorway into a shadow.
- **Precomputed Radiance Transfer (PRT):** Sloan, Kautz, and Snyder (2002) projected *both* the incoming environment and a mesh's self-shadowing / interreflection transfer function into SH, turning global illumination under dynamic distant lighting into a simple dot product of two SH coefficient vectors per vertex.
- **3D Gaussian Splatting (3DGS):** In Kerbl et al. (2023), every 3D Gaussian primitive stores **degree-3 SH coefficients** ($16$ RGB coeffs $= 48$ floats) to model view-dependent appearance — metallic glints, specular sheen, and directional shading — as a lightweight function of viewing direction $\omega_o$, without running an MLP per ray.
- **Neural radiance fields & voxel grids:** PlenOctrees and Plenoxels represent directional radiance at each voxel directly with SH coefficients for real-time view synthesis.
- **Medical imaging & quantum physics:** Diffusion MRI fits high-angular-resolution white-matter fiber orientation distributions (ODFs) in even-band SH, while the angular wavefunctions of hydrogen's $s$ ($l = 0$), $p$ ($l = 1$), $d$ ($l = 2$), and $f$ ($l = 3$) atomic orbitals are literally the exact 3D lobes you just orbited in the lab above!

## 6. Experiments worth trying

1. **See atomic orbitals in 3D:** in **Basis lobes**, click across each row of the pyramid — `l = 0` (sphere, $s$), `l = 1` (dumbbells along $x, y, z$, $p$), `l = 2` (cloverleafs + hourglass ring, $d$), and `l = 3` (8-lobe octupoles, $f$). Drag **Lobe morph** from `1.00` to `0.00` to see how each 3D lobe is just a signed pattern painted onto the unit sphere.
2. **Watch Gibbs ringing on a sharp light:** switch to **Radiance $L(\omega)$ reconstruction**, pick **Single Spotlight**, and compare `L = 2` against **Show exact ground-truth target**. Look at the faint glowing ring on the opposite side of the sphere and in the bottom equirectangular strip — classic spherical Gibbs ringing.
3. **Witness $\hat A_3 = 0$ live:** switch to **Diffuse irradiance $E(\mathbf{n})$** on **Studio Softboxes** or **Neon Alley**. Look at the **SH coefficient spectrum** bar chart: the entire `l = 3` band is flat zero! Drag **Max SH band** back and forth between `L = 2` and `L = 3` and watch the 3D sphere, equirectangular strip, energy percentage, and RMSE stay **completely frozen**.
4. **Compare $L = 2$ irradiance against exact ground truth:** stay in **Diffuse irradiance $E(\mathbf{n})$** at `L = 2` on **Golden Sunset**, then toggle **Show exact ground-truth target** on and off. Even with a blazing HDR sun disc, 9 numbers match the exact hemisphere integral to **$99.90\%$** energy accuracy (`RMSE = 0.0423`).
5. **Contrast $L = 0$ vs. $L = 1$ vs. $L = 2$ on Neon Alley:** in **Diffuse irradiance $E(\mathbf{n})$**, drag **Max SH band** from `0` to `1` to `2`. At `L = 0` you get flat muddy ambient; `L = 1` separates left cyan from right magenta along one dipole axis (`96.41%`); `L = 2` adds the overhead amber streetlight and quadratic curvature (`99.54%`).

## Further reading

- [Image-Based Lighting: From a Single Point Light to Real-Time PBR Environments]({{ site.baseurl }}{% link _posts/2026-12-14-image-based-lighting-from-environment-maps-to-split-sum-pbr.md %}) — where L2 Spherical Harmonics diffuse irradiance combines with Epic's split-sum specular pipeline.
- [From a Red Circle to a Sphere: Depth, Surface Normals, and Light]({{ site.baseurl }}{% link _posts/2026-11-05-from-red-circle-to-sphere-depth-normals-lighting.md %}) — where this lighting journey began, deriving normals and single-light Lambertian shading from scratch.
- Ravi Ramamoorthi and Pat Hanrahan, [*An Efficient Representation for Irradiance Environment Maps*](https://cseweb.ucsd.edu/~ravir/papers/envmap/envmap.pdf) (SIGGRAPH 2001) — the classic paper proving the 9-coefficient diffuse IBL result.
- Robin Green, [*Spherical Harmonic Lighting: The Gritty Details*](https://www.cse.chalmers.se/~uffe/xjobb/Readings/GlobalIllumination/Spherical%20Harmonic%20Lighting%20-%20the%20gritty%20details.pdf) (GDC 2003) — the most approachable programmer's derivation of SH projection, rotation, and PRT.
- Peter-Pike Sloan, [*Stupid Spherical Harmonics (SH) Tricks*](https://www.ppsloan.org/publications/StupidSH36.pdf) (GDC 2008) — practical production tricks: windowing against ringing, zonal harmonics, and fast GPU evaluation.
- Bernhard Kerbl et al., [*3D Gaussian Splatting for Real-Time Radiance Field Rendering*](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) (SIGGRAPH 2023) — how degree-3 SH encodes view-dependent color across millions of Gaussians.
