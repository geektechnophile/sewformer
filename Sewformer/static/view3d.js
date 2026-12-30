/* SEWFORMER//CAD-90 — Three.js 3D viewport.
   Three.js r160 is vendored locally (/ui/vendor/, MIT) via the importmap in
   index.html, so no CDN/network is needed. If WebGL itself is unavailable
   (old GPU, blocked context), this pane fails over to the server-rendered
   preview image managed by app.js ('sew3d-failed' event). */
(async () => {
  const container = document.getElementById('glContainer');
  if (!container) return;
  const fail = (msg) => {
    container.innerHTML = '<div class="gl-error">WEBGL UNAVAILABLE<small>' +
      msg + '<br>Showing the server-rendered 3D preview instead. 2D pattern · console · exports unaffected.</small></div>';
    document.dispatchEvent(new Event('sew3d-failed'));
  };
  let THREE, OrbitControls;
  try {
    THREE = await import('three');
    ({ OrbitControls } = await import('three/addons/controls/OrbitControls.js'));
  } catch (e) {
    fail('Local Three.js failed to load: ' + e.message);
    return;
  }

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  } catch (e) {
    fail('WebGL context creation failed: ' + e.message);
    return;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 8000);
  camera.position.set(130, 90, 170);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.autoRotateSpeed = 2.0;

  scene.add(new THREE.AmbientLight(0xbfd8c4, 0.9));
  const key = new THREE.DirectionalLight(0xffffff, 1.7);
  key.position.set(120, 190, 150);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xffb000, 0.55);
  rim.position.set(-150, 40, -130);
  scene.add(rim);

  const grid = new THREE.GridHelper(480, 48, 0x2e9e52, 0x14241a);
  grid.material.transparent = true;
  grid.material.opacity = 0.45;
  scene.add(grid);

  const garmentMat = new THREE.MeshStandardMaterial({
    vertexColors: true, side: THREE.DoubleSide, roughness: 0.92, metalness: 0.0,
  });
  const garment = new THREE.Group();
  scene.add(garment);

  const PALETTE = ['#ffd9c2', '#bfe3ff', '#d7ffd9', '#ffe9a8', '#e2c9ff', '#ffc2d4',
    '#c2fff2', '#d9e2c2', '#ffc9a8', '#b8c9ff', '#e8ffb8', '#ffb8e8', '#a8ffd0', '#c9d9ff']
    .map((h) => new THREE.Color(h));

  let curGeo = null;
  let baseColors = null;
  let vertPanel = [];
  let currentHighlight = null;
  let bodyGroup = null;

  function frameObject(obj) {
    const box = new THREE.Box3().setFromObject(obj);
    if (box.isEmpty()) return;
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    const center = sphere.center;
    const dist = Math.max(sphere.radius * 2.3, 12);
    const dir = new THREE.Vector3(0.85, 0.42, 1.0).normalize();
    camera.position.copy(center).add(dir.multiplyScalar(dist));
    controls.target.copy(center);
    grid.position.y = box.min.y - 2;
    controls.update();
  }

  function applyHighlight() {
    if (!curGeo || !baseColors) return;
    const attr = curGeo.getAttribute('color');
    const arr = attr.array;
    for (let v = 0; v < vertPanel.length; v++) {
      let r = baseColors[v * 3], gcol = baseColors[v * 3 + 1], b = baseColors[v * 3 + 2];
      if (currentHighlight) {
        if (vertPanel[v] === currentHighlight) {
          r = Math.min(1, r * 1.25); gcol = Math.min(1, gcol * 1.15); b = b * 0.55;
        } else {
          r *= 0.30; gcol *= 0.30; b *= 0.30;
        }
      }
      arr[v * 3] = r; arr[v * 3 + 1] = gcol; arr[v * 3 + 2] = b;
    }
    attr.needsUpdate = true;
  }

  function setMesh(mesh) {
    while (garment.children.length) {
      const c = garment.children[garment.children.length - 1];
      garment.remove(c);
      if (c.geometry) c.geometry.dispose();
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(mesh.positions.flat(), 3));
    geo.setAttribute('normal', new THREE.Float32BufferAttribute(mesh.normals.flat(), 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(mesh.uvs.flat(), 2));
    geo.setIndex(mesh.indices);

    const nVerts = mesh.positions.length;
    baseColors = new Float32Array(nVerts * 3);
    vertPanel = new Array(nVerts).fill(null);
    Object.entries(mesh.panel_ranges || {}).forEach(([name, r], pi) => {
      const col = PALETTE[pi % PALETTE.length];
      for (let v = r.vertex_start; v < r.vertex_start + r.vertex_count && v < nVerts; v++) {
        baseColors[v * 3] = col.r; baseColors[v * 3 + 1] = col.g; baseColors[v * 3 + 2] = col.b;
        vertPanel[v] = name;
      }
    });
    geo.setAttribute('color', new THREE.BufferAttribute(baseColors.slice(), 3));
    curGeo = geo;
    const m = new THREE.Mesh(geo, garmentMat);
    garment.add(m);
    frameObject(garment);
    applyHighlight();
  }

  const texLoader = new THREE.TextureLoader();
  function setTexture(url) {
    if (!url) {
      garmentMat.map = null;
      garmentMat.needsUpdate = true;
      return;
    }
    texLoader.load(url, (tex) => {
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      garmentMat.map = tex;
      garmentMat.needsUpdate = true;
    });
  }

  function setBody(body) {
    if (bodyGroup) {
      scene.remove(bodyGroup);
      bodyGroup.traverse((c) => { if (c.geometry) c.geometry.dispose(); });
      bodyGroup = null;
    }
    if (!body || !body.positions) return;
    // SMPL space is metres, Y-up, pelvis ~1m high; garment space is cm
    // around the pelvis -> scale x100 and recentre pelvis at origin.
    const pos = [];
    body.positions.forEach((p) => pos.push(p[0] * 100, p[1] * 100 - 100, p[2] * 100));
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setIndex(body.faces.flat());
    geo.computeVertexNormals();
    bodyGroup = new THREE.Group();
    const solid = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      color: 0x9db8c8, transparent: true, opacity: 0.16, depthWrite: false, side: THREE.DoubleSide,
    }));
    const wire = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
      color: 0xffb000, wireframe: true, transparent: true, opacity: 0.30,
    }));
    bodyGroup.add(solid); bodyGroup.add(wire);
    scene.add(bodyGroup);
  }

  function resize() {
    const w = container.clientWidth, h = container.clientHeight;
    if (w < 2 || h < 2) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(container);
  resize();

  (function loop() {
    requestAnimationFrame(loop);
    if (container.clientWidth > 0) {
      controls.update();
      renderer.render(scene, camera);
    }
  })();

  window.Sew3D = {
    setMesh,
    setBody,
    setBodyVisible: (b) => { if (bodyGroup) bodyGroup.visible = !!b; },
    setTexture,
    setWireframe: (b) => { garmentMat.wireframe = !!b; },
    setSpin: (b) => { controls.autoRotate = !!b; },
    setHighlight: (name) => { currentHighlight = name || null; applyHighlight(); },
    resize,
  };
  document.dispatchEvent(new Event('sew3d-ready'));
})();
