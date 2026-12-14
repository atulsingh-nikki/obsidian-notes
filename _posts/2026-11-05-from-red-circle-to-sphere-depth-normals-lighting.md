---
layout: post
title: "From a Red Circle to a Sphere: Depth, Surface Normals, and Light"
description: "An interactive journey from a flat red disk to a shaded sphere: recover surface height from a sphere model, derive per-point normals, and move a light to inspect the numbers."
tags: [computer-vision, graphics, geometry, lighting, depth, interactive]
---

A flat red circle and a red sphere can occupy exactly the same circular region of an image. What makes one look like a ball? Often, it is the way brightness changes across its surface.

But there are three different ingredients underneath that appearance:

1. **Geometry:** where each visible surface point sits in three dimensions.
2. **Surface orientation:** which direction the surface faces at that point.
3. **Illumination:** where light comes from and how the material reflects it.

We will build these ingredients separately, then combine them in an interactive renderer. The starting object is a **filled disk**, not just the circular outline. A circle can lie in a 3D plane and still have no thickness; becoming a sphere requires an additional geometric assumption.

## The interactive lab

Start with **Flat color**, then increase **Sphere amount**. The geometry changes, but the front-view silhouette and uniform color do not. Switch to **Depth**, **Normals**, and finally **Lit** to reveal different properties of the same surface. Select a point on the object, or adjust its coordinates, and move the light to follow the numerical calculation below the image.

<link rel="stylesheet" href="{{ '/assets/css/sphere-lab.css' | relative_url }}">
<div id="sphere-lab" class="sphere-lab">
  <fieldset class="sphere-lab__modes">
    <legend>Surface view</legend>
    <label><input type="radio" name="sphere-view" value="color" checked> Flat color</label>
    <label><input type="radio" name="sphere-view" value="depth"> Depth</label>
    <label><input type="radio" name="sphere-view" value="normals"> Normals</label>
    <label><input type="radio" name="sphere-view" value="lit"> Lit</label>
  </fieldset>
  <div class="sphere-lab__viewport" aria-label="Interactive red sphere">
    <p class="sphere-lab__status" role="status">Loading 3D renderer...</p>
  </div>
  <div class="sphere-lab__controls">
    <fieldset>
      <legend>Geometry</legend>
      <label for="sphere-amount">Sphere amount <output id="sphere-amount-value">0.00</output></label>
      <input id="sphere-amount" type="range" min="0" max="1" step="0.01" value="0">
      <label for="sphere-probe-x">Point x <output id="sphere-probe-x-value">0.00</output></label>
      <input id="sphere-probe-x" type="range" min="-0.99" max="0.99" step="0.01" value="0">
      <label for="sphere-probe-y">Point y <output id="sphere-probe-y-value">0.00</output></label>
      <input id="sphere-probe-y" type="range" min="-0.99" max="0.99" step="0.01" value="0">
    </fieldset>
    <fieldset>
      <legend>Point light</legend>
      <label for="sphere-light-x">Light x <output id="sphere-light-x-value">-2.00</output></label>
      <input id="sphere-light-x" type="range" min="-4" max="4" step="0.05" value="-2">
      <label for="sphere-light-y">Light y <output id="sphere-light-y-value">2.00</output></label>
      <input id="sphere-light-y" type="range" min="-4" max="4" step="0.05" value="2">
      <label for="sphere-light-z">Light z <output id="sphere-light-z-value">3.00</output></label>
      <input id="sphere-light-z" type="range" min="1.25" max="5" step="0.05" value="3">
      <label for="sphere-ambient">Ambient floor <output id="sphere-ambient-value">0.08</output></label>
      <input id="sphere-ambient" type="range" min="0" max="0.4" step="0.01" value="0.08">
    </fieldset>
  </div>
  <dl class="sphere-lab__readout" aria-label="Selected surface point values"></dl>
  <noscript>JavaScript and WebGL are needed for the interactive lab. The equations and worked examples below remain available.</noscript>
</div>
<script type="module" src="{{ '/assets/js/sphere-lab.js' | relative_url }}"></script>

The small ring marks the selected point. The yellow arrow is its **outward normal**; the cyan arrow points **toward the light**. Their agreement, not the point's depth by itself, controls diffuse brightness. Everything uses a unit radius and an orthographic camera at $(0,0,4)$ looking toward the origin. The arrows are projected into that front view, so a vector pointing directly toward the camera appears very short.

## 1. A red circle does not determine depth

A uniformly colored disk does **not** contain enough information to uniquely reconstruct a sphere. It could be a painted disk, the front of a cylinder, an unlit ball, or many other objects. Even a shaded image generally has ambiguous shape, material, and lighting explanations.

Here we are doing **forward graphics**, not discovering an unknown shape from an image. We explicitly assume a sphere of radius $R$, centered at the origin, and calculate the depth implied by that model. A learned monocular depth estimator instead uses image evidence and learned priors; it does not make the ambiguity disappear.

Under orthographic projection, all camera rays are parallel. Image-plane coordinates $(x,y)$ correspond directly to world-space coordinates, up to scale and the screen's vertical-axis convention. There is no perspective foreshortening in this lab.

## 2. Lift every disk point onto a sphere

A sphere satisfies

$$
x^2+y^2+z^2=R^2.
$$

For a point inside the disk, $x^2+y^2\le R^2$. Solving for $z$ gives two intersections:

$$
z=\pm\sqrt{R^2-x^2-y^2}.
$$

Our camera is on the positive $z$ side. The **visible front surface** is therefore

$$
P(x,y)=\left(x,y,\sqrt{R^2-x^2-y^2}\right).
$$

The negative root is the back surface, hidden in this view. Points outside the disk have no real intersection with the sphere.

For $R=1$:

| Image-plane point | Surface height $z$ | Camera-space depth $d=4-z$ |
| --- | --- | --- |
| $(0,0)$ | $1$ | $3$ |
| $(0.6,0)$ | $0.8$ | $3.2$ |
| $(0.8,0)$ | $0.6$ | $3.4$ |
| $(1,0)$ | $0$ | $4$ |

**Surface height and camera depth are not the same quantity.** Larger $z$ means closer to this camera, hence smaller positive camera-space depth. The lab's Depth mode shows normalized **height** as grayscale: the center becomes white and the rim stays black. Its readout also reports actual camera-space depth. This is not a GPU depth-buffer visualization, nor the oblique Euclidean distance to the camera position.

### A continuous disk-to-sphere transition

Let $h\in[0,1]$ be the Sphere amount:

$$
z_h(x,y)=h\sqrt{R^2-x^2-y^2}.
$$

At $h=0$ we have a flat disk. At $h=1$ we have the visible hemisphere of a sphere. Intermediate values are flattened ellipsoidal caps, **not smaller spheres**. We render only the front surface because the back half cannot be seen by the fixed camera.

The silhouette remains circular throughout. With Flat color selected, even a genuinely curved surface still looks flat: geometry alone does not force a shading cue into the image.

## 3. A normal tells us which way the surface faces

A surface normal is a unit vector perpendicular to the local tangent plane. It describes **orientation**, not position or brightness.

For the sphere's implicit function

$$
F(x,y,z)=x^2+y^2+z^2-R^2,
$$

the gradient points outward:

$$
\nabla F=(2x,2y,2z).
$$

After normalization, the sphere normal is simply

$$
N=\frac{(x,y,z)}{R}.
$$

At the center of the image, $N=(0,0,1)$: the surface faces the camera. Near the right edge, $N$ approaches $(1,0,0)$: the surface faces sideways. At $P=(0.6,0,0.8)$, the outward normal is $(0.6,0,0.8)$.

### Normals from a depth surface

For a general height field $P(x,y)=(x,y,z(x,y))$, two tangent vectors are

$$
P_x=(1,0,z_x),\qquad P_y=(0,1,z_y).
$$

Taking their cross product and normalizing gives

$$
N=\frac{(-z_x,-z_y,1)}{\sqrt{z_x^2+z_y^2+1}}.
$$

For our transition surface, let $s=\sqrt{R^2-x^2-y^2}$. Away from the rim,

$$
z_x=-\frac{hx}{s},\qquad z_y=-\frac{hy}{s},\qquad
N_h=\frac{(hx,hy,s)}{\sqrt{h^2x^2+h^2y^2+s^2}}.
$$

This yields the front-facing normal for the disk and the radial normal for the sphere. The disk is handled separately at $h=0$ to avoid a zero vector at the exact rim. The curved surface's height derivatives become unbounded there, although the limiting normal remains well defined. The point selector stays slightly inside the boundary for stable inspection.

For sampled depth maps, derivatives can be approximated with finite differences, but pixel spacing, noise, and the camera model matter. Under perspective projection, first back-project depth using camera intrinsics and form tangents from neighboring **3D points**; image-coordinate depth differences alone are insufficient.

Normals mode displays an orientation as RGB using

$$
C_N=\frac{N+(1,1,1)}{2}.
$$

These are vector-encoding channels, not a material's color. A front-facing normal maps to $(0.5,0.5,1)$.

## 4. Add a light: orientation becomes brightness

Let the point light be at $Q$. Its direction **from the surface toward the light** is

$$
L=\frac{Q-P}{\lVert Q-P\rVert}.
$$

The Lambertian cosine factor is

$$
q=\max(0,N\cdot L)=\max(0,\cos\theta).
$$

When $N$ and $L$ align, $q=1$. At a right angle, $q=0$. Negative dot products describe light arriving from behind the surface and are clamped to zero.

The lab uses a deliberately simple, bounded diffuse model:

$$
I=a+(1-a)q,\qquad C_{\mathrm{linear}}=C_{\mathrm{red}}I,
$$

where $a$ is the Ambient floor and $C_{\mathrm{red}}=(0.8,0.025,0.035)$ is the linear-light material color. The renderer then converts linear RGB to sRGB for display. It does **not** multiply already gamma-encoded display values.

This is an instructional lighting model, not a full radiometric renderer. The ambient floor is an artistic approximation; there are no specular reflections, cast shadows, indirect illumination, or inverse-square distance attenuation. A physically based point light would additionally account for source intensity, distance, and the Lambertian reflectance factor. Here, moving the lamp changes its **direction** at every surface point, isolating the cosine effect.

### A worked point

Set Sphere amount to $1$, select $(x,y)=(0.6,0)$, and place the light at $(0,0,3)$. Then

$$
P=(0.6,0,0.8),\qquad N=(0.6,0,0.8),
$$

$$
L=\frac{(-0.6,0,2.2)}{\sqrt{5.2}},\qquad
N\cdot L=\frac{1.4}{\sqrt{5.2}}\approx0.614.
$$

With $a=0.08$, the intensity multiplier is approximately $0.645$. The linear red channel is approximately $0.516$; after sRGB encoding it is approximately $0.746$. The other two channels are scaled by the same intensity multiplier.

Notice that $z=0.8$ did not directly produce the brightness. Depth supplied the position; geometry supplied the normal; the dot product supplied the lighting response.

## 5. Experiments worth trying

1. **Geometry without shading:** keep Flat color selected while moving Sphere amount from $0$ to $1$. The numerical depth changes, but the red silhouette does not reveal the curvature.
2. **Same geometry, different light:** select Lit, keep Sphere amount at $1$, and sweep Light x from $-4$ to $4$. The bright region moves while depth and normals remain unchanged.
3. **Same depth, different brightness:** compare points $(0.6,0)$ and $(-0.6,0)$ with an off-center light. They have equal height but different normals and diffuse responses.
4. **No ambient rescue:** set Ambient floor to zero and move the light sideways. Where $N\cdot L\le0$, the diffuse surface becomes black.
5. **Depth is not a normal:** compare Depth and Normals. One scalar describes height; three vector components describe orientation. Normals depend on local variation of the surface, not just an isolated depth value.

The central chain is **shape assumption → per-point position → surface normal → light direction → reflected intensity**. Graphics evaluates this chain forward. Shape-from-shading and inverse rendering try to reason backward, where multiple shapes, materials, and lights can explain the same image.

## Further reading

- [Depth maps in computer vision]({{ site.baseurl }}{% post_url 2026-01-15-depth-maps-computer-vision %}) for the distinction between scene geometry and image-space depth representations.
- [Physically Based Rendering: Diffuse Reflection](https://pbr-book.org/4ed/Reflection_Models/Diffuse_Reflection) for Lambertian reflection and radiometric conventions.
- [Three.js ShaderMaterial](https://threejs.org/docs/#api/en/materials/ShaderMaterial) for the rendering mechanism used by this lab.