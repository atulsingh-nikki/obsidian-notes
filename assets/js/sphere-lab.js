const root = document.getElementById('sphere-lab');

if (root) {
  initialize().catch((error) => {
    root.querySelector('[role="status"]').textContent =
      'The 3D lab could not load. WebGL and access to the Three.js CDN are required. The article remains available below.';
    console.error('Sphere lab:', error);
  });
}

async function initialize() {
  const THREE = await import('https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js');
  const viewport = root.querySelector('.sphere-lab__viewport');
  const status = root.querySelector('[role="status"]');
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.domElement.setAttribute('aria-label', 'Surface point selector; point coordinate sliders are also available below');
  renderer.domElement.setAttribute('role', 'img');
  viewport.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1.7, 1.7, 1.275, -1.275, 0.1, 10);
  camera.position.set(0, 0, 4);
  camera.lookAt(0, 0, 0);
  const state = { amount: 0, probeX: 0, probeY: 0, lightX: -2, lightY: 2, lightZ: 3, ambient: 0.08, mode: 0 };
  const uniforms = {
    amount: { value: state.amount },
    lightPosition: { value: new THREE.Vector3(-2, 2, 3) },
    ambientFloor: { value: state.ambient },
    viewMode: { value: state.mode }
  };
  const material = new THREE.ShaderMaterial({
    uniforms,
    side: THREE.DoubleSide,
    vertexShader: `
      uniform float amount;
      varying vec2 planePoint;
      void main() {
        planePoint = position.xy;
        vec3 surface = vec3(position.xy, amount * position.z);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(surface, 1.0);
      }
    `,
    fragmentShader: `
      precision highp float;
      uniform float amount;
      uniform vec3 lightPosition;
      uniform float ambientFloor;
      uniform int viewMode;
      varying vec2 planePoint;
      vec3 encodeSRGB(vec3 linearColor) {
        vec3 low = linearColor * 12.92;
        vec3 high = 1.055 * pow(linearColor, vec3(1.0 / 2.4)) - 0.055;
        return mix(low, high, step(vec3(0.0031308), linearColor));
      }
      void main() {
        float squaredRadius = dot(planePoint, planePoint);
        if (squaredRadius > 1.0) discard;
        float sphereHeight = sqrt(max(0.0, 1.0 - squaredRadius));
        vec3 point = vec3(planePoint, amount * sphereHeight);
        vec3 normal = amount < 0.00001 ? vec3(0.0, 0.0, 1.0)
          : normalize(vec3(amount * planePoint, max(sphereHeight, 0.000001)));
        vec3 lightDirection = normalize(lightPosition - point);
        float diffuse = max(0.0, dot(normal, lightDirection));
        float intensity = ambientFloor + (1.0 - ambientFloor) * diffuse;
        vec3 color = vec3(0.8, 0.025, 0.035);
        if (viewMode == 1) color = vec3(point.z);
        else if (viewMode == 2) color = 0.5 * (normal + 1.0);
        else if (viewMode == 3) color *= intensity;
        if (viewMode == 0 || viewMode == 3) color = encodeSRGB(color);
        gl_FragColor = vec4(color, 1.0);
      }
    `
  });
  const geometry = new THREE.SphereGeometry(1, 160, 96, 0, Math.PI);
  scene.add(new THREE.Mesh(geometry, material));

  const marker = new THREE.Mesh(
    new THREE.RingGeometry(0.025, 0.037, 32),
    new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false, transparent: true })
  );
  marker.renderOrder = 3;
  scene.add(marker);
  const normalArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 0.4, 0xc98b00, 0.09, 0.055);
  const lightArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 0.5, 0x008d9f, 0.09, 0.055);
  for (const arrow of [normalArrow, lightArrow]) {
    arrow.line.material.depthTest = false;
    arrow.cone.material.depthTest = false;
    arrow.line.renderOrder = 2;
    arrow.cone.renderOrder = 2;
    scene.add(arrow);
  }

  const fields = [
    ['sphere-amount', 'amount'], ['sphere-probe-x', 'probeX'], ['sphere-probe-y', 'probeY'],
    ['sphere-light-x', 'lightX'], ['sphere-light-y', 'lightY'], ['sphere-light-z', 'lightZ'],
    ['sphere-ambient', 'ambient']
  ];
  const labels = ['Position P', 'Surface height z', 'Camera depth 4 - z', 'Unit normal N', 'Unit light direction L', 'N dot L', 'Diffuse max(0, N dot L)', 'Intensity multiplier', 'Linear RGB', 'Display sRGB'];
  const readout = root.querySelector('.sphere-lab__readout');
  const values = labels.map((label) => {
    const term = document.createElement('dt');
    const value = document.createElement('dd');
    term.textContent = label;
    readout.append(term, value);
    return value;
  });
  const encode = (value) => value <= 0.0031308 ? 12.92 * value : 1.055 * value ** (1 / 2.4) - 0.055;
  const tuple = (vector) => `(${vector.map((value) => value.toFixed(3)).join(', ')})`;

  function update() {
    const radius = Math.hypot(state.probeX, state.probeY);
    if (radius > 0.995) {
      state.probeX *= 0.995 / radius;
      state.probeY *= 0.995 / radius;
    }
    for (const [id, key] of fields) {
      root.querySelector(`#${id}`).value = state[key];
      root.querySelector(`#${id}-value`).textContent = state[key].toFixed(2);
    }
    const sphereHeight = Math.sqrt(Math.max(0, 1 - state.probeX ** 2 - state.probeY ** 2));
    const point = new THREE.Vector3(state.probeX, state.probeY, state.amount * sphereHeight);
    const normal = state.amount === 0 ? new THREE.Vector3(0, 0, 1)
      : new THREE.Vector3(state.amount * state.probeX, state.amount * state.probeY, sphereHeight).normalize();
    const lightPosition = new THREE.Vector3(state.lightX, state.lightY, state.lightZ);
    const lightDirection = lightPosition.clone().sub(point).normalize();
    const dot = normal.dot(lightDirection);
    const diffuse = Math.max(0, dot);
    const intensity = state.ambient + (1 - state.ambient) * diffuse;
    let linear = [0.8, 0.025, 0.035];
    if (state.mode === 1) linear = [point.z, point.z, point.z];
    else if (state.mode === 2) linear = normal.toArray().map((value) => 0.5 * (value + 1));
    else if (state.mode === 3) linear = linear.map((value) => value * intensity);
    const display = state.mode === 1 || state.mode === 2 ? linear : linear.map(encode);
    const readings = [tuple(point.toArray()), point.z.toFixed(3), (4 - point.z).toFixed(3),
      tuple(normal.toArray()), tuple(lightDirection.toArray()), dot.toFixed(3), diffuse.toFixed(3),
      intensity.toFixed(3), tuple(linear), tuple(display)];
    readings.forEach((value, index) => { values[index].textContent = value; });
    values[8].previousElementSibling.textContent = state.mode === 1 || state.mode === 2 ? 'Encoded data RGB' : 'Linear RGB';
    uniforms.amount.value = state.amount;
    uniforms.lightPosition.value.copy(lightPosition);
    uniforms.ambientFloor.value = state.ambient;
    uniforms.viewMode.value = state.mode;
    marker.position.set(point.x, point.y, point.z + 0.01);
    normalArrow.position.copy(point);
    normalArrow.setDirection(normal);
    lightArrow.position.copy(point);
    lightArrow.setDirection(lightDirection);
    renderer.render(scene, camera);
  }

  fields.forEach(([id, key]) => {
    root.querySelector(`#${id}`).addEventListener('input', (event) => {
      state[key] = Number(event.target.value);
      update();
    });
  });
  root.querySelectorAll('input[name="sphere-view"]').forEach((input) => {
    input.addEventListener('change', () => {
      state.mode = ['color', 'depth', 'normals', 'lit'].indexOf(input.value);
      update();
    });
  });
  renderer.domElement.addEventListener('pointerdown', (event) => {
    const bounds = renderer.domElement.getBoundingClientRect();
    const planeX = camera.left + (event.clientX - bounds.left) / bounds.width * (camera.right - camera.left);
    const planeY = camera.top - (event.clientY - bounds.top) / bounds.height * (camera.top - camera.bottom);
    if (Math.hypot(planeX, planeY) > 1) return;
    state.probeX = planeX;
    state.probeY = planeY;
    update();
  });
  new ResizeObserver(() => {
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    if (!width || !height) return;
    const aspect = width / height;
    camera.left = -1.275 * aspect;
    camera.right = 1.275 * aspect;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
    update();
  }).observe(viewport);
  renderer.domElement.addEventListener('webglcontextlost', (event) => {
    event.preventDefault();
    status.hidden = false;
    status.textContent = 'The graphics context was lost. Reload the page to restart the lab.';
  });
  update();
  status.hidden = true;
}