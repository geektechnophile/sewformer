# garment_pipeline — unified garment-pattern pipeline

A modular, open-source Python pipeline unifying four codebases — **SewFormer**
(single image → 2D pattern, arXiv:2311.04218), **SewFactory** (synthetic data +
Maya simulation bridge), **Garment-Pattern-Generator** (parametric templates),
and **NeuralTailor** (3D point cloud → 2D pattern, arXiv:2109.05633) — behind
one **canonical pattern schema** and one validation/evaluation suite.

Target environment: Ubuntu 24.04, single 8 GB GPU (RTX 4070). Every module is
independently importable and testable; CPU execution works for all smoke paths.

```
garment_pipeline/
├── schema/        canonical schema + computational geometry (Module 1a)
│   ├── geometry.py      Bézier math, loop gates, 3D placement (Maya-XYZ Euler)
│   └── canonical.py     Edge / Panel / Stitch / Pattern dataclasses
├── generator/     parametric templates + SewFactory adapter (Module 1b)
│   └── templates.py     top/skirt/dress/pants/sleeve/collar, seam allowances
├── dataset/       synthetic data & simulation bridge (Module 2)
│   └── generate.py      patterns+images+meshes+point clouds+manifests
├── models/
│   ├── sewformer/       image → pattern, real repo model (Module 3)
│   │   └── adapter.py   checkpoint loading, spec→canonical, post-processing
│   └── neuraltailor/    point cloud → pattern (Module 4, from-scratch)
│       ├── model.py     PointNet encoder + autoregressive GRU + stitch head
│       ├── train.py     on-the-fly synthetic training
│       └── predict.py   .npz/.npy/.ply → canonical JSON
├── exporters/     SVG / DXF (AAMA-style) / PNG / JSON (Module 1c)
├── eval/          unified metrics (Module 5): closure error, seam L1/L2,
│                  edge chamfer, stitch F1, Pattern Accuracy Score, validity ≥95%
├── tests/         geometric-invariant unit tests (27 tests)
└── cli.py         unified CLI (`python -m garment_pipeline ...`)
```

## Canonical schema

One JSON format for every producer/consumer (generator, Sewformer predictions,
NeuralTailor predictions):

* panels: `id`, ordered `edges` (`start`, `end`, `type` line/quad/cubic,
  absolute `control_points`), 3D `placement`
  (`translation` cm + `rotation_euler_deg`, Maya XYZ convention matching
  `SewFactory/packages/pattern/rotation.py`);
* stitches: explicit pairs `{"a": {"panel", "edge"}, "b": {...}}`;
* units cm, y-up panel-local 2D coordinates.

Bidirectional conversion to the repo's Sewformer spec format
(`Pattern.from_sewformer_spec` / `to_sewformer_spec`) round-trips, including
converting Sewformer's relative Bézier curvature to/from absolute control
points. The repo's SewFactory template JSONs load directly.

Validation gates (`Pattern.validate`): closed panel loops, no self-intersecting
edges, matched seam lengths, plus structural schema checks. Generator templates
pass by construction (curve-length-tuned seams); predicted patterns go through
post-processing (loop snapping, stitch repair, optional L/R symmetrisation).

## Quickstart

```bash
# Module 1 — parametric pattern (+ validation report)
python -m garment_pipeline generate-pattern --category dress --random --seed 3 --out dress.json
python -m garment_pipeline validate dress.json
python -m garment_pipeline export dress.json --format svg --out dress.svg
python -m garment_pipeline export dress.json --format dxf --out dress.dxf

# Module 2 — synthetic dataset (patterns, renders, meshes, point clouds, split manifests)
python -m garment_pipeline generate-dataset --out data/synth --n 500 --points 4096

# Module 3 — image → pattern with the real trained Sewformer checkpoint
python -m garment_pipeline predict-image photo.jpg --out photo.pattern.json \
    --checkpoint ~/ai-space/my-sewformer/hugging-asset/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth
# (or set SEWFORMER_CHECKPOINT; --device cpu|cuda:0; FP16/BF16 autocast by default)

# Module 4 — train the NeuralTailor-style model on synthetic data, then predict
python -m garment_pipeline train-neuraltailor --steps 2000 --batch 8 --points 2048 \
    --device cuda:0 --out outputs/neuraltailor/ckpt.pth
python -m garment_pipeline predict-points garment.npz --checkpoint outputs/neuraltailor/ckpt.pth --out pred.json

# Module 5 — evaluate a prediction against ground truth
python -m garment_pipeline evaluate pred.json dress.json
```

Docker (same image as the HTTP service; see `docs/DOCKER.md`):

```bash
docker compose run --rm pipeline generate-pattern --category dress --random --out /app/outputs/dress.json
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm pipeline \
  train-neuraltailor --steps 2000 --batch 8 --points 2048 --device cuda:0 --out /app/outputs/nt/ckpt.pth
```

Host `./outputs` is bind-mounted at `/app/outputs`; the Sewformer checkpoint
is mounted read-only via `SEWFORMER_CKPT_HOST` / `SEWFORMER_CHECKPOINT`.

Python API:

```python
from garment_pipeline.generator import make_pattern
from garment_pipeline.schema import Pattern, validate_dict
from garment_pipeline.eval import evaluate

pat = make_pattern("dress", rng=__import__("numpy").random.default_rng(0))
assert pat.validate()["valid"]
metrics = evaluate(pred, pat)   # score, validity rate, closure, chamfer, stitch F1
```

## Module notes & honest limitations

* **Module 3** reuses the repo's real GarmentDETR weights and serialisation
  path (same code as the HTTP service in `Sewformer/service.py`). Post-processing
  repairs dangling stitch references that occur when the serialiser emits
  fewer edges than the template stitch map expects.
* **Module 4** is a from-scratch implementation of the NeuralTailor *design*
  (point encoder + autoregressive edge decoder + stitch head), trained on
  Module-1/2 synthetic flat-panel data. **No pretrained NeuralTailor weights
  exist in this repo.** Verified on CPU: teacher-forced losses collapse
  (vertex L1 0.62→0.04, edge-type CE 1.39→0.01, stitch BCE 1.39→0.03 over
  200 steps) and greedy inference emits schema-valid canonical JSON through
  the shared post-processing. Known weakness after short training: slot
  presence confuses geometrically similar taxonomy entries (`front` vs
  `bodice_front`) and greedy EOS length is unreliable — Module 5's F1/chamfer
  metrics expose this honestly. Production quality needs longer GPU training
  and/or draped-garment data (SewFactory + Maya).
* **Module 2 images/point clouds** are renders/samples of *flat placed panels*
  (matplotlib), not cloth simulation — there is no Maya/Qualoth in this
  environment. Manifests label this explicitly (`render_note`).
* **SMPL body meshes** still require user-supplied SMPL/SMPL-X weights
  (`SEWFORMER_SMPL_PATH`); dataset body parameters are synthetic measurements.
* Geometry gates target: loop gaps ≤ 0.5 cm, seam-length mismatch ≤ 1.5 cm,
  geometric validity rate ≥ 95%.

## VRAM / batch flags

* Module 3: `--device`, `--no-amp` (FP16/BF16 autocast on by default);
  inference ≈ 1–2 GB VRAM at batch 1.
* Module 4: `--batch`, `--points`, `--hidden` (default 256; 0.37–2 M params).
* Module 2: `--points` per cloud, `--n` samples.

## Tests

```bash
pytest garment_pipeline/tests/ -q        # 27 tests, CPU, <30 s
pytest Sewformer/tests/ -q               # repo service/model regression suite
```
