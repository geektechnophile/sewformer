/* SEWFORMER//CAD-90 front-end logic (classic script; 3D lives in view3d.js).
   Talks to service.py: jobs, pattern layout/export, mesh, texture, body. */
(function () {
  'use strict';
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  const S = {
    file: null, jobId: null, result: null, spec: null,
    layout: null, mesh: null,
    offsets: {}, hidden: new Set(), gap: 5,
    selected: null, dragDelta: null,
    textureSpec: null, texCustomB64: null,
    sew3dReady: false, previewUrl: null,
    cam: { s: 2, ox: 40, oy: 40 }, cw: 800, ch: 600,
  };

  /* ------------------------------------------------------------ console */
  const logBox = $('#logBox');
  function stamp() {
    const d = new Date();
    return [d.getHours(), d.getMinutes(), d.getSeconds()].map((v) => String(v).padStart(2, '0')).join(':');
  }
  function log(msg, cls) {
    const div = document.createElement('div');
    div.className = 'log-line' + (cls ? ' ' + cls : '');
    const ts = document.createElement('span'); ts.className = 'ts'; ts.textContent = stamp();
    div.appendChild(ts);
    div.appendChild(document.createTextNode(String(msg)));
    logBox.appendChild(div);
    while (logBox.children.length > 500) logBox.removeChild(logBox.firstChild);
    logBox.scrollTop = logBox.scrollHeight;
  }
  function setState(txt, busy, err) {
    const el = $('#sbState');
    el.textContent = txt;
    el.className = err ? 'err' : (busy ? 'busy' : '');
  }
  $('#btnClearLogs').onclick = () => { logBox.innerHTML = ''; };
  $('#btnCopyLogs').onclick = async () => {
    const text = Array.from(logBox.querySelectorAll('.log-line')).map((el) => el.textContent.trim()).join('\n');
    const btn = $('#btnCopyLogs');
    try {
      await navigator.clipboard.writeText(text);
    } catch (e) {
      const ta = document.createElement('textarea');
      ta.value = text; document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); } catch (_) { /* ignore */ }
      ta.remove();
    }
    const old = btn.textContent; btn.textContent = '✓ COPIED';
    setTimeout(() => { btn.textContent = old; }, 1200);
  };

  /* -------------------------------------------------------------- clock */
  setInterval(() => { $('#clock').textContent = stamp(); }, 1000);
  $('#clock').textContent = stamp();

  /* --------------------------------------------------------- capabilities */
  fetch('/api/capabilities').then((r) => r.json()).then((c) => {
    $('#lampModel').className = 'led ' + (c.model_ready ? 'on' : 'amber');
    $('#lampDevice').className = 'led ' + (c.device ? 'on' : 'off');
    $('#deviceName').textContent = 'DEVICE: ' + (c.device || '—');
    $('#lampSmpl').className = 'led ' + (c.smpl_available ? 'on' : 'off');
    const msg = c.smpl_available
      ? 'SMPL MODEL LOADED: ' + c.smpl_path
      : 'NO SMPL WEIGHTS FOUND. Set SEWFORMER_SMPL_PATH=/path/to/SMPL_NEUTRAL.npz and restart the service (see docs/CAPABILITIES.md). Body/pose buttons will report this until then.';
    ['#smplStatusShape', '#smplStatusPose'].forEach((sel) => {
      const el = $(sel); if (el) { el.textContent = msg; el.className = 'smpl-status ' + (c.smpl_available ? 'ok' : 'missing'); }
    });
    log(`service ready · device=${c.device} · model=${c.model_ready ? 'loaded' : 'NOT loaded'} · smpl=${c.smpl_available ? 'yes' : 'no'}`, c.model_ready ? 'ok' : 'warn');
  }).catch((e) => log('capabilities check failed: ' + e.message, 'err'));

  /* ---------------------------------------------------------------- tabs */
  $$('#tabs button').forEach((b) => {
    b.onclick = () => {
      document.body.dataset.tab = b.dataset.tab;
      $$('#tabs button').forEach((x) => x.classList.toggle('active', x === b));
      requestAnimationFrame(() => { fitCanvas(); draw2D(); if (window.Sew3D) Sew3D.resize(); });
    };
  });

  /* -------------------------------------------------------- beta sliders */
  const betaBox = $('#betaSliders');
  for (let i = 0; i < 6; i++) {
    const row = document.createElement('div');
    row.className = 'beta-row';
    row.innerHTML = `<label>β${i + 1}</label><input type="range" id="beta${i}" min="-3" max="3" step="0.1" value="0"><span id="betaVal${i}">0.0</span>`;
    betaBox.appendChild(row);
    const sl = row.querySelector('input');
    sl.oninput = () => { row.querySelector('span').textContent = parseFloat(sl.value).toFixed(1); };
  }
  function betaValues() {
    return [0, 1, 2, 3, 4, 5].map((i) => parseFloat(document.getElementById('beta' + i).value));
  }
  function garmentScale() {
    const g = parseFloat($('#girthScale').value), h = parseFloat($('#heightScale').value);
    return (Math.abs(g - 1) > 1e-9 || Math.abs(h - 1) > 1e-9) ? [g, h, g] : null;
  }
  [['#heightScale', '#heightVal'], ['#girthScale', '#girthVal']].forEach(([a, b]) => {
    $(a).oninput = () => { $(b).textContent = parseFloat($(a).value).toFixed(2); };
    $(a).onchange = () => { if (S.spec) { log('garment panels rescaled (approx. global scale)'); refreshMesh(); } };
  });
  $('#shoulderRange').oninput = () => { $('#shoulderVal').textContent = $('#shoulderRange').value; };

  /* --------------------------------------------------------------- files */
  $('#fileInput').onchange = (e) => {
    S.file = e.target.files[0] || null;
    $('#fileName').textContent = S.file ? S.file.name : 'no file loaded';
    if (S.file) log('image loaded: ' + S.file.name);
  };

  /* ----------------------------------------------------------- api helpers */
  async function apiJson(path, body) {
    const r = await fetch(path, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    if (!r.ok) {
      let detail = 'HTTP ' + r.status;
      try { detail = (await r.json()).detail || detail; } catch (_) { /* keep */ }
      throw new Error(detail);
    }
    return r.json();
  }
  async function downloadPost(path, body, fallbackName) {
    const r = await fetch(path, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    if (!r.ok) {
      let detail = 'HTTP ' + r.status;
      try { detail = (await r.json()).detail || detail; } catch (_) { /* keep */ }
      throw new Error(detail);
    }
    const blob = await r.blob();
    const m = (r.headers.get('Content-Disposition') || '').match(/filename="([^"]+)"/);
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = m ? m[1] : fallbackName;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }

  /* ------------------------------------------------------- predict (job) */
  $('#btnPredict').onclick = runPredict;
  async function runPredict() {
    if (!S.file) { log('LOAD an image first (INPUT IMAGE box).', 'warn'); return; }
    const btn = $('#btnPredict'); btn.disabled = true;
    setState('RUNNING…', true);
    const fd = new FormData();
    fd.append('image', S.file, S.file.name);
    try {
      log(`submitting prediction job for ${S.file.name} …`);
      const r = await fetch('/api/jobs/predict', { method: 'POST', body: fd });
      if (!r.ok) throw new Error('submit HTTP ' + r.status);
      const { job_id } = await r.json();
      S.jobId = job_id;
      $('#jobLine').textContent = 'job: ' + job_id;
      $('#sbJob').textContent = 'JOB: ' + job_id;
      $('#consoleJob').textContent = 'job ' + job_id;
      log('job ' + job_id + ' queued — streaming logs:');
      await pollJob(job_id);
    } catch (e) {
      log('prediction failed: ' + e.message, 'err');
      setState('ERROR', false, true);
    } finally {
      btn.disabled = false;
    }
  }
  async function pollJob(job_id) {
    let after = 0;
    const t0 = Date.now();
    while (Date.now() - t0 < 240000) {
      let lj;
      try { lj = await (await fetch(`/api/jobs/${job_id}/logs?after=${after}`)).json(); }
      catch (e) { log('log poll failed: ' + e.message, 'err'); break; }
      (lj.logs || []).forEach((m) => log(m));
      after = lj.next;
      let job;
      try { job = await (await fetch(`/api/jobs/${job_id}`)).json(); }
      catch (e) { log('job poll failed: ' + e.message, 'err'); break; }
      if (job.status === 'done') {
        S.result = job.result;
        S.spec = job.result.specification;
        log(`prediction complete: ${job.result.num_panels} panels, ${job.result.num_stitches} stitches`, 'ok');
        setState('READY');
        onPredictionDone();
        return;
      }
      if (job.status === 'error') {
        log('job failed: ' + job.error, 'err');
        setState('ERROR', false, true);
        return;
      }
      await sleep(600);
    }
    log('job polling timed out after 240s', 'err');
    setState('ERROR', false, true);
  }
  function onPredictionDone() {
    S.offsets = {}; S.hidden = new Set(); S.selected = null; S.textureSpec = null;
    $('#selName').textContent = '—';
    const r = S.result;
    $('#sbCounts').textContent = `PANELS: ${r.num_panels} · STITCHES: ${r.num_stitches}`;
    $('#exportHint').textContent = 'ready — exports enabled';
    $('#pipeStats').textContent =
      `panels:      ${r.num_panels}\nstitches:    ${r.num_stitches}\nsmpl pose:   ${r.smpl_pose_6d ? r.smpl_pose_6d.length + ' joints × 6D' : '—'}\njob:         ${S.jobId}`;
    const pj = $('#poseJoints');
    if (r.smpl_pose_6d && r.smpl_pose_6d.length) {
      const rows = r.smpl_pose_6d.slice(0, 6).map((j, i) =>
        `J${i}: [${j.map((v) => (+v).toFixed(2)).join(', ')}]`);
      pj.textContent = `predicted pose: ${r.smpl_pose_6d.length} joints × 6D (first 6)\n` + rows.join('\n');
    } else {
      pj.textContent = '(model returned no SMPL pose for this image)';
    }
    const sn = $('#stageNotice'); if (sn) sn.hidden = true;
    refreshLayout();
    refreshMesh();
  }

  /* ---------------------------------------------------------- layout/2D */
  async function refreshLayout() {
    if (!S.spec) return;
    try {
      const lay = await apiJson('/api/pattern/layout', {
        specification: S.spec, offsets: S.offsets, hidden: Array.from(S.hidden), gap: S.gap,
      });
      S.layout = lay;
      buildPanelList();
      syncHighlightOptions();
      fitCamera();
      draw2D();
      $('#tag2d').textContent = `FLAT PATTERN — ${lay.panels.length} PANELS · ${lay.width.toFixed(0)}×${lay.height.toFixed(0)} CM`;
      $('#tag2d').classList.add('ok');
    } catch (e) { log('layout failed: ' + e.message, 'err'); }
  }

  function buildPanelList() {
    const box = $('#panelList');
    box.innerHTML = '';
    if (!S.spec) { box.textContent = '(no pattern yet)'; return; }
    const names = Object.keys(S.spec.pattern.panels || {});
    names.forEach((name) => {
      const row = document.createElement('div');
      row.className = 'prow' + (S.selected === name ? ' sel' : '') + (S.hidden.has(name) ? ' off' : '');
      const cb = document.createElement('input');
      cb.type = 'checkbox'; cb.checked = !S.hidden.has(name); cb.title = 'show/hide panel';
      cb.onchange = () => {
        if (cb.checked) S.hidden.delete(name); else S.hidden.add(name);
        log(`${cb.checked ? 'show' : 'hide'} panel: ${name}`);
        refreshLayout();
      };
      const nm = document.createElement('span');
      nm.className = 'pname'; nm.textContent = name;
      row.appendChild(cb); row.appendChild(nm);
      row.onclick = () => selectPanel(name);
      box.appendChild(row);
    });
  }

  function selectPanel(name) {
    S.selected = name;
    $('#selName').textContent = name || '—';
    const off = (name && S.offsets[name]) || [0, 0];
    $('#offX').value = off[0]; $('#offY').value = off[1];
    buildPanelList();
    if (window.Sew3D) Sew3D.setHighlight(name);
    draw2D();
  }

  let offTimer = null;
  function offsetsChanged() {
    if (!S.selected) return;
    S.offsets[S.selected] = [parseFloat($('#offX').value) || 0, parseFloat($('#offY').value) || 0];
    clearTimeout(offTimer);
    offTimer = setTimeout(refreshLayout, 250);
  }
  $('#offX').onchange = offsetsChanged;
  $('#offY').onchange = offsetsChanged;
  function nudge(dx, dy) {
    if (!S.selected) { log('select a panel first', 'warn'); return; }
    const cur = S.offsets[S.selected] || [0, 0];
    S.offsets[S.selected] = [cur[0] + dx, cur[1] + dy];
    $('#offX').value = S.offsets[S.selected][0];
    $('#offY').value = S.offsets[S.selected][1];
    refreshLayout();
  }
  $('#nudgeL').onclick = () => nudge(-2, 0);
  $('#nudgeR').onclick = () => nudge(2, 0);
  $('#nudgeU').onclick = () => nudge(0, 2);
  $('#nudgeD').onclick = () => nudge(0, -2);
  $('#btnResetLayout').onclick = () => {
    S.offsets = {}; S.hidden = new Set(); S.gap = 5;
    $('#gapRange').value = 5; $('#gapVal').textContent = '5';
    log('layout reset');
    refreshLayout();
  };
  $('#gapRange').oninput = () => { $('#gapVal').textContent = $('#gapRange').value; };
  $('#gapRange').onchange = () => { S.gap = parseFloat($('#gapRange').value); refreshLayout(); };

  /* --------------------------------------------------------- 2D canvas */
  const cv = $('#patCanvas');
  const g = cv.getContext('2d');
  const FILL = ['#ffd9c2', '#bfe3ff', '#d7ffd9', '#ffe9a8', '#e2c9ff', '#ffc2d4', '#c2fff2', '#d9e2c2', '#ffc9a8', '#b8c9ff', '#e8ffb8', '#ffb8e8', '#a8ffd0', '#c9d9ff'];
  function fitCanvas() {
    const r = cv.parentElement.getBoundingClientRect();
    if (r.width < 10 || r.height < 10) return;
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    S.cw = r.width; S.ch = r.height;
  }
  new ResizeObserver(() => { fitCanvas(); draw2D(); }).observe(cv.parentElement);
  function fitCamera() {
    if (!S.layout) return;
    const W = Math.max(S.layout.width, 1), H = Math.max(S.layout.height, 1);
    const s = Math.min(S.cw / W, S.ch / H) * 0.92;
    S.cam = { s, ox: (S.cw - W * s) / 2, oy: (S.ch - H * s) / 2 };
  }
  function toScreen(x, y) {
    const H = S.layout ? S.layout.height : 100;
    return [x * S.cam.s + S.cam.ox, (H - y) * S.cam.s + S.cam.oy];
  }
  function toPattern(sx, sy) {
    const H = S.layout ? S.layout.height : 100;
    return [(sx - S.cam.ox) / S.cam.s, H - (sy - S.cam.oy) / S.cam.s];
  }
  function drawGrid() {
    const steps = [1, 2, 5, 10, 20, 25, 50, 100, 200];
    let step = 10;
    for (const st of steps) { step = st; if (st * S.cam.s >= 26) break; }
    const [x0, y1] = toPattern(0, 0), [x1, y0] = toPattern(S.cw, S.ch);
    g.lineWidth = 1;
    for (let x = Math.floor(x0 / step) * step; x <= x1; x += step) {
      const major = Math.abs(x) % (step * 5) === 0;
      g.strokeStyle = major ? 'rgba(77,255,122,0.20)' : 'rgba(77,255,122,0.07)';
      const [sx] = toScreen(x, 0);
      g.beginPath(); g.moveTo(sx, 0); g.lineTo(sx, S.ch); g.stroke();
    }
    for (let y = Math.floor(y0 / step) * step; y <= y1; y += step) {
      const major = Math.abs(y) % (step * 5) === 0;
      g.strokeStyle = major ? 'rgba(77,255,122,0.20)' : 'rgba(77,255,122,0.07)';
      const [, sy] = toScreen(0, y);
      g.beginPath(); g.moveTo(0, sy); g.lineTo(S.cw, sy); g.stroke();
    }
  }
  function draw2D() {
    if (!S.cw) fitCanvas();
    g.fillStyle = '#050705'; g.fillRect(0, 0, S.cw, S.ch);
    drawGrid();
    if (!S.layout) {
      g.fillStyle = '#2e9e52'; g.font = '20px "VT323", monospace'; g.textAlign = 'center';
      g.fillText('NO PATTERN LOADED — RUN PREDICTION', S.cw / 2, S.ch / 2);
      g.textAlign = 'left';
      return;
    }
    const panels = S.layout.panels;
    panels.forEach((p, i) => {
      const isSel = S.selected === p.name;
      const drag = (S.drag && S.drag.mode === 'panel' && S.drag.name === p.name) ? S.dragDelta : null;
      g.beginPath();
      p.points.forEach((pt, k) => {
        const [sx, sy] = toScreen(pt[0] + (drag ? drag[0] : 0), pt[1] + (drag ? drag[1] : 0));
        if (k === 0) g.moveTo(sx, sy); else g.lineTo(sx, sy);
      });
      g.closePath();
      g.fillStyle = FILL[i % FILL.length];
      g.globalAlpha = isSel ? 0.75 : 0.42;
      g.fill();
      g.globalAlpha = 1;
      g.strokeStyle = isSel ? '#ffb000' : '#cfd8cf';
      g.lineWidth = isSel ? 2 : 1;
      g.stroke();
      const [lx, ly] = toScreen(p.bbox[0] + (drag ? drag[0] : 0), p.bbox[3] + (drag ? drag[1] : 0));
      g.fillStyle = isSel ? '#ffb000' : '#9fb8a4';
      g.font = '11px "IBM Plex Mono", monospace';
      g.fillText(p.name, lx + 2, ly + 11);
    });
    g.strokeStyle = 'rgba(255,83,64,0.85)';
    g.lineWidth = 1;
    g.setLineDash([5, 4]);
    (S.layout.stitches || []).forEach((pair) => {
      const a = toScreen(pair[0].mid[0], pair[0].mid[1]);
      const b = toScreen(pair[1].mid[0], pair[1].mid[1]);
      g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke();
    });
    g.setLineDash([]);
  }
  function pointInPoly(x, y, pts) {
    let inside = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const xi = pts[i][0], yi = pts[i][1], xj = pts[j][0], yj = pts[j][1];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }
  function hitPanel(sx, sy) {
    if (!S.layout) return null;
    const [px, py] = toPattern(sx, sy);
    for (let i = S.layout.panels.length - 1; i >= 0; i--) {
      if (pointInPoly(px, py, S.layout.panels[i].points)) return S.layout.panels[i].name;
    }
    return null;
  }
  let drag = null;
  cv.addEventListener('pointerdown', (e) => {
    cv.setPointerCapture(e.pointerId);
    const r = cv.getBoundingClientRect();
    const sx = e.clientX - r.left, sy = e.clientY - r.top;
    const hit = hitPanel(sx, sy);
    if (hit) {
      selectPanel(hit);
      drag = { mode: 'panel', name: hit, sx, sy, base: (S.offsets[hit] || [0, 0]).slice(), moved: false };
    } else {
      drag = { mode: 'pan', sx, sy, ox: S.cam.ox, oy: S.cam.oy };
    }
    S.drag = drag; S.dragDelta = [0, 0];
  });
  cv.addEventListener('pointermove', (e) => {
    const r = cv.getBoundingClientRect();
    const sx = e.clientX - r.left, sy = e.clientY - r.top;
    const [px, py] = toPattern(sx, sy);
    $('#sbPos').textContent = `X:${px.toFixed(1)} Y:${py.toFixed(1)} CM`;
    if (!drag) return;
    if (drag.mode === 'pan') {
      S.cam.ox = drag.ox + (sx - drag.sx);
      S.cam.oy = drag.oy + (sy - drag.sy);
    } else {
      S.dragDelta = [(sx - drag.sx) / S.cam.s, -(sy - drag.sy) / S.cam.s];
      if (Math.abs(S.dragDelta[0]) + Math.abs(S.dragDelta[1]) > 0.05) drag.moved = true;
    }
    draw2D();
  });
  cv.addEventListener('pointerup', () => {
    if (drag && drag.mode === 'panel' && drag.moved) {
      S.offsets[drag.name] = [drag.base[0] + S.dragDelta[0], drag.base[1] + S.dragDelta[1]];
      $('#offX').value = Math.round(S.offsets[drag.name][0] * 10) / 10;
      $('#offY').value = Math.round(S.offsets[drag.name][1] * 10) / 10;
      log(`panel ${drag.name} offset → [${S.offsets[drag.name].map((v) => v.toFixed(1)).join(', ')}] cm`);
      drag = null; S.drag = null; S.dragDelta = null;
      refreshLayout();
      return;
    }
    drag = null; S.drag = null; S.dragDelta = null;
    draw2D();
  });
  cv.addEventListener('wheel', (e) => {
    e.preventDefault();
    if (!S.layout) return;
    const r = cv.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const [px, py] = toPattern(mx, my);
    const H = S.layout.height;
    S.cam.s = Math.min(400, Math.max(0.02, S.cam.s * (e.deltaY < 0 ? 1.12 : 1 / 1.12)));
    S.cam.ox = mx - px * S.cam.s;
    S.cam.oy = my - (H - py) * S.cam.s;
    draw2D();
  }, { passive: false });

  /* ----------------------------------------------------------- mesh/3D */
  async function refreshMesh() {
    if (!S.spec) return;
    try {
      const mesh = await apiJson('/api/mesh/json', { specification: S.spec, scale: garmentScale() });
      S.mesh = mesh;
      if (window.Sew3D) {
        Sew3D.setMesh(mesh);
        Sew3D.setHighlight(S.selected);
        if (S.textureSpec) applyTextureToViewer(S.textureSpec, true);
      }
      const st = mesh.stats;
      $('#meshStats').textContent =
        `verts: ${st.vertices} · faces: ${st.faces} · panels: ${st.panels}\nbounds: [${st.bounds_min}] → [${st.bounds_max}]\nsize:   [${st.size}] cm`;
      $('#tag3d').textContent = `3D — ${st.vertices} VERTS · ${st.faces} TRIS · ${st.panels} PANELS`;
      $('#tag3d').classList.add('ok');
      refreshPreview();
    } catch (e) { log('mesh build failed: ' + e.message, 'err'); }
  }
  /* Server-rendered 3D preview: always kept current; displayed whenever the
     browser-side WebGL viewport is unavailable (see sew3d-failed). */
  async function refreshPreview() {
    if (!S.spec) return;
    try {
      const r = await fetch('/api/mesh/preview', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ specification: S.spec, scale: garmentScale(), texture: S.textureSpec }),
      });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const blob = await r.blob();
      const img = $('#meshPreviewImg');
      if (S.previewUrl) URL.revokeObjectURL(S.previewUrl);
      S.previewUrl = URL.createObjectURL(blob);
      img.src = S.previewUrl;
      if (!S.sew3dReady) {
        img.hidden = false;
        $('#tag3d').textContent = '3D — SERVER PREVIEW (browser WebGL unavailable)';
      }
    } catch (e) { log('3D preview render failed: ' + e.message, 'err'); }
  }
  document.addEventListener('sew3d-ready', () => {
    S.sew3dReady = true;
    $('#meshPreviewImg').hidden = true;
    log('3D engine ready (Three.js, vendored locally).', 'ok');
    if (S.mesh) { window.Sew3D.setMesh(S.mesh); window.Sew3D.setHighlight(S.selected); }
  });
  document.addEventListener('sew3d-failed', () => {
    S.sew3dReady = false;
    log('WebGL viewport unavailable — showing server-rendered 3D preview.', 'warn');
    if (S.spec) refreshPreview();
  });
  function syncHighlightOptions() {
    const sel = $('#selHighlight');
    const cur = sel.value;
    sel.innerHTML = '<option value="">— none —</option>';
    if (S.spec) {
      Object.keys(S.spec.pattern.panels || {}).forEach((n) => {
        const o = document.createElement('option'); o.value = n; o.textContent = n; sel.appendChild(o);
      });
    }
    sel.value = cur || '';
  }
  $('#selHighlight').onchange = (e) => {
    const v = e.target.value || null;
    S.selected = v;
    if (v) { $('#selName').textContent = v; const off = S.offsets[v] || [0, 0]; $('#offX').value = off[0]; $('#offY').value = off[1]; }
    buildPanelList();
    if (window.Sew3D) Sew3D.setHighlight(v);
    draw2D();
  };
  $('#chkWire').onchange = (e) => { if (window.Sew3D) Sew3D.setWireframe(e.target.checked); };
  $('#chkSpin').onchange = (e) => { if (window.Sew3D) Sew3D.setSpin(e.target.checked); };
  $('#chkBody').onchange = (e) => { if (window.Sew3D) Sew3D.setBodyVisible(e.target.checked); };

  /* ------------------------------------------------------------ texture */
  function textureSpecFromUI() {
    const spec = {
      kind: $('#texKind').value,
      color: $('#texColor').value,
      color2: $('#texColor2').value,
      scale: parseInt($('#texScale').value),
    };
    if (spec.kind === 'custom') spec.image_b64 = S.texCustomB64 || null;
    return spec;
  }
  let texTimer = null;
  async function refreshTexPreview() {
    const spec = textureSpecFromUI();
    if (spec.kind === 'custom' && !spec.image_b64) { $('#texPreview').removeAttribute('src'); return; }
    try {
      const r = await fetch('/api/texture', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(spec),
      });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const blob = await r.blob();
      $('#texPreview').src = URL.createObjectURL(blob);
    } catch (e) { log('texture preview failed: ' + e.message, 'err'); }
  }
  function texChanged() { clearTimeout(texTimer); texTimer = setTimeout(refreshTexPreview, 250); }
  ['#texKind', '#texScale'].forEach((s) => { $(s).oninput = texChanged; });
  $('#texScale').oninput = () => { $('#texScaleVal').textContent = $('#texScale').value; texChanged(); };
  $('#texColor').oninput = (e) => { $('#texColorHex').value = e.target.value; texChanged(); };
  $('#texColor2').oninput = (e) => { $('#texColor2Hex').value = e.target.value; texChanged(); };
  $('#texColorHex').onchange = (e) => { if (/^#[0-9a-f]{6}$/i.test(e.target.value)) { $('#texColor').value = e.target.value; texChanged(); } };
  $('#texColor2Hex').onchange = (e) => { if (/^#[0-9a-f]{6}$/i.test(e.target.value)) { $('#texColor2').value = e.target.value; texChanged(); } };
  $('#texFile').onchange = (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const rd = new FileReader();
    rd.onload = () => {
      S.texCustomB64 = String(rd.result).split(',')[1] || null;
      $('#texKind').value = 'custom';
      log('custom texture image loaded: ' + f.name);
      texChanged();
    };
    rd.readAsDataURL(f);
  };
  async function applyTextureToViewer(spec, silent) {
    try {
      const r = await fetch('/api/texture', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(spec),
      });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const blob = await r.blob();
      const url = URL.createObjectURL(blob);
      if (window.Sew3D && S.sew3dReady) {
        Sew3D.setTexture(url);
        if (!silent) log(`texture applied to 3D mesh: ${spec.kind} ×${spec.scale}`, 'ok');
      } else if (!silent) {
        log('WebGL viewport unavailable — texture applied to server preview', 'warn');
      }
      refreshPreview();
      return true;
    } catch (e) {
      if (!silent) log('texture apply failed: ' + e.message, 'err');
      return false;
    }
  }
  $('#btnTexApply').onclick = async () => {
    const spec = textureSpecFromUI();
    if (spec.kind === 'custom' && !spec.image_b64) { log('CUSTOM kind needs an image file first', 'warn'); return; }
    if (await applyTextureToViewer(spec, false)) S.textureSpec = spec;
  };

  /* ------------------------------------------------------------- exports */
  $$('[data-pe]').forEach((b) => {
    b.onclick = async () => {
      if (!S.spec) { log('no prediction yet — exports unavailable', 'warn'); return; }
      const fmt = b.dataset.pe;
      log('exporting pattern: ' + fmt.toUpperCase() + ' …');
      try {
        await downloadPost('/api/pattern/export', {
          specification: S.spec, offsets: S.offsets, hidden: Array.from(S.hidden),
          gap: S.gap, format: fmt,
        }, 'sewformer_pattern.' + fmt);
        log('export done: ' + fmt.toUpperCase(), 'ok');
      } catch (e) { log('pattern export failed: ' + e.message, 'err'); }
    };
  });
  $$('[data-me]').forEach((b) => {
    b.onclick = async () => {
      if (!S.spec) { log('no prediction yet — exports unavailable', 'warn'); return; }
      const fmt = b.dataset.me;
      log('exporting mesh: ' + fmt.toUpperCase() + (S.textureSpec ? ' (with texture)' : '') + ' …');
      try {
        await downloadPost('/api/mesh/export', {
          specification: S.spec, format: fmt, scale: garmentScale(), texture: S.textureSpec,
        }, 'sewformer_garment.' + fmt);
        log('export done: ' + fmt.toUpperCase(), 'ok');
      } catch (e) { log('mesh export failed: ' + e.message, 'err'); }
    };
  });

  /* ---------------------------------------------------------- body / pose */
  async function buildBody(fromPoseTab) {
    const payload = {
      betas: betaValues(),
      pose_mode: fromPoseTab ? $('#poseMode').value : 'zero',
      job_id: S.jobId,
      shoulder_abduction_deg: fromPoseTab ? parseFloat($('#shoulderRange').value) : 0,
      height_scale: parseFloat($('#heightScale').value),
    };
    log('building SMPL body mesh (' + payload.pose_mode + ') …');
    try {
      const r = await fetch('/api/body/mesh', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
      });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) {
        const detail = j.detail || ('HTTP ' + r.status);
        log('BODY UNAVAILABLE: ' + detail, 'warn');
        setState('SMPL REQUIRED', false, true);
        const sn = $('#stageNotice');
        if (sn) {
          sn.textContent = 'BODY: SMPL WEIGHTS NOT CONFIGURED — set SEWFORMER_SMPL_PATH (see docs/CAPABILITIES.md). Garment preview remains visible.';
          sn.hidden = false;
        }
        if (!S.sew3dReady && S.spec) refreshPreview();
        return;
      }
      const snOk = $('#stageNotice'); if (snOk) snOk.hidden = true;
      if (window.Sew3D) {
        Sew3D.setBody(j);
        Sew3D.setBodyVisible(true);
        $('#chkBody').checked = true;
      }
      log(`body mesh built: ${j.stats.vertices} verts, ${j.stats.faces} faces (${j.stats.model_type})`, 'ok');
      setState('READY');
    } catch (e) { log('body build failed: ' + e.message, 'err'); }
  }
  $('#btnBodyMesh').onclick = () => buildBody(false);
  $('#btnPoseMesh').onclick = () => buildBody(true);

  /* ---------------------------------------------------------------- init */
  fitCanvas();
  draw2D();
  log('SEWFORMER//CAD-90 terminal online.');
  log('1) LOAD IMAGE   2) RUN PREDICTION   3) inspect 2D/3D, edit panels, apply textures, export.');
  texChanged();
})();
