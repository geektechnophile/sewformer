# Capabilities audit, API schema & Retro UI

What this repository can actually do (features **b–f**), what was wired up
behind backend APIs, and what is honestly unavailable. Guiding rule: every
endpoint runs real repo code/weights — no stubbed or faked outputs. Where
the repo cannot do something, the API says so (HTTP 503 with instructions)
instead of pretending.

## 1. Audit: entry points found for (b)–(f)

### (b) 2D sewing pattern — ✅ fully supported by the repo
- `Sewformer/inference.py -t deepfashion|real|sewfactory` (CLI) and
  `Sewformer/service.py` `POST /predict` (sync) generate the pattern.
- Conversion/saving: `GarmentDetrDataset.save_prediction_single/batch` →
  `_pred_to_pattern` (`Sewformer/data/dataset.py`) → `NNSewingPattern`
  (`Sewformer/data/pattern_converter.py`).
- Serialization: `pattern.serialize()` (`SewFactory/packages/pattern/core.py`)
  + `VisPattern` (`wrappers.py`): specification JSON always; SVG→PNG only
  with the optional svgwrite/cairosvg stack; matplotlib PNG fallback.
- **Gaps in repo:** no DXF exporter, no PDF exporter, no pattern-editing UI/API
  (the specification JSON was the only editable artefact).

### (c) 3D garment mesh — ⚠️ partial (no cloth simulation in repo)
- The model predicts per-panel 3D placement (`rotations`, `translations`)
  plus SMPL joint rotations (`models/garment_detr_2d.py`, `smpl_joints`).
  Placement convention: `pattern.core._point_in_3D` —
  `p3d = R @ [x, y, 0] + t`, R from Maya-XYZ Euler degrees
  (`pattern.rotation.euler_xyz_to_R` = Rz·Ry·Rx).
- **Gap:** there is *no* mesh builder and *no* cloth drape/simulation in
  runnable code. Dataset garments were draped in Maya/Qualoth
  (`SewFactory/data_generator`, `mayaqltools` — Windows + Maya only).
- **Implemented instead (honest):** predicted flat panels triangulated and
  placed in 3D exactly per the repo's placement math — labelled everywhere
  as “flat panels, no draping”. This is a true visualisation of model
  output, not a simulated garment.

### (d) Texture editing — ⚠️ no learned texture model in repo
- Only Maya-side material code exists (`mayaqltools/materials.py`,
  texture-file swapping inside Maya scenes). The paper's texture-synthesis
  network was used to *generate the dataset*; it is not part of inference
  and its weights are not in this repo.
- **Implemented instead (honest):** procedural fabric textures
  (solid/checker/stripes/dots) and user-uploaded images, generated with
  Pillow and mapped onto the 3D panels via panel UVs (UV = panel-local 2D
  coordinates, a natural mapping for sewing panels). Applied live in the
  3D view and baked into OBJ(+MTL+PNG)/GLB exports; sampled to vertex
  colors for PLY.

### (e) Human shape editing — ⚠️ code present, weights missing
- `Sewformer/data/human_body_prior/body_model.py` (`BodyModel`, SMPL/
  SMPL-H/SMPL-X loader + LBS in `lbs.py`) exists and is imported by
  `dataset.py`, but is **never instantiated** on any running path.
- It requires an external SMPL model file (`.npz`; MPI-licensed, free
  research download). **No SMPL weights exist anywhere in this repo**
  (checked: no `.npz`/`.pkl` files). Without them, no body mesh — real or
  faked — can be produced. The network does predict SMPL joint *rotations*
  (`smpl_joints`, 22×6D), but joint *positions* need the SMPL template.
- **Implemented:** `/api/body/mesh` wired to the real `BodyModel`
  (β shape components, height scale). Until `SEWFORMER_SMPL_PATH` points
  to a model file it returns **503** with setup instructions. The UI also
  offers garment global-scale sliders (height/girth), explicitly labelled
  as an approximation — true re-fitting needs cloth simulation (absent).

### (f) Human pose editing — ⚠️ same SMPL gate as (e)
- Pose comes from the model's predicted joint rotations; presets
  (rest/T-pose = zero rotations, “predicted”) and an approximate
  shoulder-abduction (A-pose direction) control are wired into the same
  `/api/body/mesh` endpoint behind the SMPL-file 503 gate.
- **Gap:** garment panels are *not* re-draped to a new pose (no cloth sim);
  the body mesh is shown alongside the flat panels for inspection.

### VRAM (8 GB card)
All new stages are CPU-only (NumPy/Pillow/matplotlib). The only GPU work
remains the single prediction model (~46M params; batch-1 inference
~1–2 GB), serialised through the existing inference lock — jobs included.
Nothing extra is loaded onto the GPU, sequentially or otherwise.

## 2. Backend endpoint schema (`Sewformer/service.py` + `mesh_tools.py`)

Existing (unchanged): `GET /health`, `GET /`, `POST /predict`,
`POST /predict-base64` (now also returns `smpl_pose_6d` when available).

New:

| Endpoint | Purpose |
|---|---|
| `POST /api/jobs/predict` (multipart `image`) | Async prediction → `{job_id}` (202) |
| `GET /api/jobs/{id}` | Job status + result (specification, panels, pose) |
| `GET /api/jobs/{id}/logs?after=N` | Incremental log lines for live console |
| `GET /api/jobs` | Recent job summaries |
| `GET /api/capabilities` | Model/device/SMPL availability for the UI |
| `POST /api/pattern/layout` `{specification, offsets, hidden, gap}` | Shelf-packed 2D layout: sampled Bézier panel outlines, bboxes, edge midpoints, stitch connectors |
| `POST /api/pattern/export` `{..., format}` | File download: **SVG** (hand-written, true-scale cm→mm), **DXF** (R12, one layer/panel), **PDF/PNG** (matplotlib), **JSON** (spec) |
| `POST /api/mesh/json` `{specification, scale?}` | Viewer mesh: positions/normals/UVs/indices/panel ranges/stats |
| `POST /api/mesh/export` `{..., format, texture?}` | **OBJ** (plain or ZIP with `.mtl`+`texture.png`), **PLY** (optional vertex colors sampled from texture), **GLB** (binary glTF, texture embedded) |
| `POST /api/mesh/preview` `{specification, scale?, texture?}` | Server-rendered 3D preview PNG (matplotlib, Y-up remapped, lambert shading; texture-tinted via UVs) — UI fallback when browser WebGL is unavailable |
| `POST /api/texture` `{kind, color, color2, scale, image_b64?}` | Procedural/uploaded fabric PNG (preview; same generator feeds exports) |
| `POST /api/body/mesh` `{betas, pose_mode, job_id, shoulder_abduction_deg, height_scale}` | Real SMPL body mesh JSON — or **503** until `SEWFORMER_SMPL_PATH` is set |

Async jobs run in worker threads but GPU inference itself stays serialised
via the existing `_lock` (the model instance is shared). Jobs keep the last
20 results in memory.

## 3. Retro UI layout (`Sewformer/static/`, served at `/ui/`)

90s CAD-workstation / CRT-terminal styling: phosphor-green + amber on dark
slate, VT323 display type with IBM Plex Mono body text, beveled (outset/
inset) panels, scanline+vignette overlay, LED status lamps, grid viewports,
classic status bar. Clean single-screen layout:

- **Top bar:** brand `SEWFORMER//CAD-90`, lamps (MODEL / DEVICE / SMPL BODY), clock.
- **Tabs:** PIPELINE · 2D PATTERN · 3D MESH · TEXTURE LAB · BODY SHAPE · POSE CTRL.
- **Viewports:** 2D canvas (grid, pan/zoom, drag panels to edit layout
  offsets, click-select, stitch connectors) and Three.js WebGL (orbit/
  zoom, wireframe, turntable, per-panel highlight, texture mapping, SMPL
  body overlay when available). PIPELINE shows both side by side.
- **Controls column:** image load + RUN PREDICTION; per-tab panels for
  layout editing (visibility, offsets, nudges, gap), mesh stats, texture
  kind/colors/repeat/custom upload + preview, SMPL β sliders + height/
  girth scales, pose mode + shoulder abduction.
- **Console:** timestamped colour-coded log stream (job logs forwarded
  live), **COPY LOGS** button, clear button.
- **Export bar:** one-click downloads — pattern SVG/DXF/PDF/PNG/JSON,
  mesh OBJ/PLY/GLB/ZIP(+texture).
- **Status bar:** state, job id, panel/stitch counts, cursor coordinates.

Three.js r160 is **vendored locally** (`static/vendor/`, MIT — see
`THREE-LICENSE.txt`) and loaded via an importmap to `/ui/vendor/...`, so the
3D viewport works with no internet/CDN access (LAN, Docker Desktop, offline).
If the browser still cannot create a WebGL context, the 3D pane falls back
to a **server-rendered preview** (`POST /api/mesh/preview`, matplotlib 3D
render of the placed panels, texture-tinted via panel UVs when a texture is
applied) — every tab then still shows the real reconstruction instead of the
2D pattern. The POSE CTRL tab also lists the model's predicted SMPL pose
(22 joints × 6D from the last predict job) as a readout.

Mapping to the project-page figure (Input → Sewing Pattern → Reconstruction
→ Editing): 2D PATTERN = predicted sewing pattern; 3D MESH = reconstruction
as **flat panels placed in 3D** by the predicted rotation/translation (the
paper's column renders a *cloth-simulated* drape — this repo has no simulator,
so panels are not draped on the body); TEXTURE LAB / BODY SHAPE / POSE CTRL =
the paper's "Editing" column (fabric texture, SMPL shape β, pose). Body mesh
overlay requires SMPL weights (§4); without them those tabs show an explicit
"SMPL not configured" notice over the garment preview — never the 2D pattern.

## 4. Enabling real body/pose (e/f)

1. Download the SMPL model from MPI (registration required), convert to
   `.npz` (e.g. with `smplx` tooling; this repo's `BodyModel` loads `.npz`).
2. Restart the service with e.g.
   `SEWFORMER_SMPL_PATH=/path/to/SMPL_NEUTRAL.npz python service.py ...`
   (or add the env var to your Compose service).
3. The BODY SHAPE / POSE CTRL tabs then build real SMPL meshes from β
   sliders, predicted pose (from the last predict job), rest pose and
   shoulder abduction. Note: `pose_body` width/model-type must match your
   SMPL flavour (SMPL-H/X differ); mismatches return a JSON 500 with the
   real error — check server logs.

Still unavailable regardless of SMPL weights: cloth draping/re-fitting of
the garment to a new body/pose (needs an external simulator such as
Marvelous Designer/CLO3D/Qualoth — feed it the exported DXF/SVG panels).

## 5. Launch

```bash
# native (from repo root, venv active):
cd Sewformer && python service.py --host 0.0.0.0 --port 8000
# open http://localhost:8000/ui/

# docker (CPU/GPU): unchanged commands — UI is inside the image
docker compose up -d --build
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```
