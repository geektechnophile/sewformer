# Sewformer

Official implementation of [Towards Garment Sewing Pattern Reconstruction from a Single Image](https://arxiv.org/abs/2311.04218v1) (ACM Transactions on Graphics / SIGGRAPH Asia 2023).

[Lijuan Liu](https://scholar.google.com/citations?user=nANxp5wAAAAJ&hl=en)<sup> *</sup>,
[Xiangyu Xu](https://xuxy09.github.io/)<sup> *</sup>,
[Zhijie Lin](https://scholar.google.com/citations?user=xXMj6_EAAAAJ&hl=zh-CN)<sup> *</sup>,
[Jiabing Liang]()<sup> *</sup>,
[Shuicheng Yan](https://yanshuicheng.info/)<sup>&dagger;</sup>

### [Project](https://sewformer.github.io/) | [Paper](https://arxiv.org/abs/2311.04218v1) | [Dataset](https://huggingface.co/datasets/liulj/sewfactory) | [Pre-trained model](https://huggingface.co/liulj/sewformer)

<img src="SewFactory/assets/representative.jpg">

Sewformer recovers a garment's sewing pattern (2D panels, their 3D placement, and which panel edges are stitched together) from a single image. It is a two-level Transformer (panel-level, then edge-level) on a ResNet-50 backbone, trained on the synthetic [SewFactory](https://huggingface.co/datasets/liulj/sewfactory) dataset.

> **Local deployment:** this repository has been audited and fixed so that inference and training run locally (CPU or GPU, no Weights & Biases account, no Maya). See [docs/LOCAL_AUDIT.md](docs/LOCAL_AUDIT.md) for the full list of issues found and fixed.

---

## 1. Installation

Requirements: Python 3.10 or 3.11. A GPU is recommended for training; inference also works on CPU.

```bash
git clone https://github.com/geektechnophile/sewformer.git
cd sewformer/Sewformer

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# PyTorch + torchvision first (pick the build matching your machine):
#   CPU only:   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
#   CUDA 12.x:  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

(Conda users can use `conda env create -f environment.yaml && conda activate garment` instead.)

## 2. Pre-trained checkpoint (needed for inference)

The checkpoint (~551 MB, includes optimizer state; only the weights are used
for inference) is not in git. Point the code at your **local copy** in any of
these configurable ways (first existing file wins, `~` is expanded):

1. `--checkpoint PATH` CLI flag (highest priority)
2. `SEWFORMER_CHECKPOINT=PATH` environment variable
3. `"checkpoint": "PATH"` in `Sewformer/system.json` (machine-local config) — already set to:

   ```json
   "checkpoint": "~/ai-space/my-sewformer/hugging-asset/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth"
   ```

   Change it to wherever your file lives.
4. `NN.pre-trained` in `configs/test.yaml` (fallback: `assets/ckpts/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth`)

No local copy yet? Download the official one into `assets/ckpts/`:

```bash
mkdir -p assets/ckpts
curl -L -o assets/ckpts/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth \
  https://huggingface.co/liulj/sewformer/resolve/main/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth
```

## 3. Inference (works with just the checkpoint — no dataset needed)

```bash
cd Sewformer

# bundled sample photos (DeepFashion-style):
python inference.py -c configs/test.yaml -d assets/data/deepfashion -t deepfashion -o outputs/deepfashion

# your own folder of garment photos:
python inference.py -c configs/test.yaml -d path/to/my_images -t real -o outputs/mine

# force CPU / limit images:
python inference.py -c configs/test.yaml -d assets/data/synth_images -t real -o outputs/synth --device cpu --max-images 2
```

Each input image produces `outputs/<...>/<image_name>/` containing:

- `_predicted_single_specification.json` — panels (vertices/edges), 3D rotation/translation per panel, and stitches;
- `<image_name>_predicted_single__pattern.png` — a visualisation of the predicted panels;
- a copy of the input image.

On a GPU each image takes well under a second; on CPU expect a few seconds per image.

### Run as a local HTTP service (for other services to call)

```bash
cd Sewformer
pip install -r requirements-service.txt
python service.py --host 0.0.0.0 --port 8000     # 0.0.0.0 = reachable from LAN/other services

curl http://localhost:8000/health
curl -F image=@photo.jpg http://localhost:8000/predict
# from another machine/service use this host's LAN IP, e.g. http://192.168.1.50:8000/predict
```

See [docs/SERVICE.md](docs/SERVICE.md) for base64/JSON calls, firewall and background-service setup.

### Docker

```bash
docker compose up -d --build                                   # CPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build   # GPU (needs NVIDIA Container Toolkit)
curl -F image=@photo.jpg http://localhost:8000/predict
```

The checkpoint is mounted from your local file (by default
`../hugging-asset/Detr2d-..._checkpoint_37.pth` next to this repo; override
with `SEWFORMER_CKPT_HOST=/path/to/checkpoint.pth`). See
[docs/DOCKER.md](docs/DOCKER.md).

### Web UI (Retro CAD dashboard)

With the service running (above or via Docker), open <http://localhost:8000/ui/>:

- Run predictions as async jobs with a live log console (Copy Logs button)
- Tabs for **2D pattern** (pan/zoom, drag panels to edit layout), **3D mesh**
  (Three.js viewport: orbit, wireframe, panel highlight), **texture lab**
  (procedural/custom fabrics mapped via panel UVs), **body shape** and
  **pose** (SMPL — needs your own SMPL `.npz`, see below)
- One-click exports: pattern **SVG/DXF/PDF/PNG/JSON**, mesh **OBJ/PLY/GLB/ZIP**

Honest scope note: meshes are the predicted flat panels placed in 3D (this
repo has no cloth simulator), textures are procedural/uploaded (no learned
texture model), and body/pose editing needs SMPL weights that are not in
this repo. Full audit, endpoint schema and how to enable SMPL:
[docs/CAPABILITIES.md](docs/CAPABILITIES.md).

### Evaluating on SewFactory

Requires the dataset configured in `system.json` (see §4):

```bash
python inference.py -c configs/test.yaml -t sewfactory            # test split
python inference.py -c configs/test.yaml -t sewfactory --unseen   # whole dataset
```

## 4. Training

### Dataset layout

Download [SewFactory](https://huggingface.co/datasets/liulj/sewfactory) (~290 GB) and unpack it so that each garment instance is a folder containing `renders/` (render filenames), `static/` (`spec_config.json`, `static__body_info.json`, `<template>_specification.json`), and optionally `poses/` + `data_props.json`; the rendered images themselves live in a parallel tree. Then edit `system.json`:

```json
{
  "output": "./outputs",
  "datasets_path": "./data/sewfactory",       /* garment-instance folders */
  "sim_root": "./data/sewfactory_sim",        /* <garment>/<render>.png images */
  "wandb_username": ""
}
```

### Run

```bash
cd Sewformer
python train.py -c configs/train.yaml                                  # single GPU / CPU
torchrun --standalone --nnodes=1 --nproc_per_node=4 train.py -c configs/train.yaml --distributed

python train.py -c configs/test.yaml -t                               # evaluate a checkpoint
```

Checkpoints and logs are written locally under `outputs/` (`<local_dir>/checkpoints/checkpoint_best.pth`). Experiment tracking is **local/offline by default**; install `wandb`, set `SEWFORMER_USE_WANDB=1`, and put your username in `system.json` to log to Weights & Biases instead.

### 30-second smoke test (no 290 GB download)

`scripts/make_smoke_dataset.py` builds a 12-sample dataset in the exact SewFactory layout from the templates shipped in this repo:

```bash
python scripts/make_smoke_dataset.py --out ./data/smoke
# set system.json: "datasets_path": "./data/smoke/garments", "sim_root": "./data/smoke/images"
python train.py -c configs/local_smoke.yaml     # 1 epoch, batch 2 (CPU-friendly)
python -m pytest tests -q                       # regression tests for the local fixes
```

## 5. Unified garment pipeline (`garment_pipeline/`)

A modular pipeline unifying SewFormer + SewFactory + Garment-Pattern-Generator + NeuralTailor behind one canonical pattern schema: parametric generator (top/skirt/dress/pants/sleeve/collar with seam allowances), synthetic dataset/bridge, real-checkpoint image→pattern adapter with post-processing, a from-scratch NeuralTailor-style point-cloud→pattern model, SVG/DXF/PNG/JSON exporters, and unified evaluation metrics (loop closure, seam L1/L2, edge chamfer, stitch F1, Pattern Accuracy Score).

```bash
python -m garment_pipeline generate-pattern --category dress --random --out dress.json
python -m garment_pipeline validate dress.json
python -m garment_pipeline export dress.json --format dxf --out dress.dxf
python -m garment_pipeline generate-dataset --out data/synth --n 500
python -m garment_pipeline predict-image photo.jpg --out photo.pattern.json   # real Sewformer checkpoint
python -m garment_pipeline train-neuraltailor --steps 2000 --batch 8 --device cuda:0
python -m garment_pipeline evaluate pred.json dress.json
pytest garment_pipeline/tests/ -q
```

See [`garment_pipeline/README.md`](garment_pipeline/README.md) for the full architecture, schema, VRAM flags, and honest limitations (synthetic renders are flat panels, not cloth simulation; NeuralTailor-style model ships without pretrained weights).

## 6. Simulating predicted patterns (optional, Windows + Maya only)

Draping predicted patterns on a body with Maya/Qualoth (`SewFactory/data_generator/deepfashion_sim.py`) requires Autodesk Maya 2020 + Arnold + Qualoth on Windows and is **not** needed for inference or training. See [SewFactory/ReadMe.md](SewFactory/ReadMe.md).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Configured checkpoint not found: ['./assets/ckpts/...']` | Download the checkpoint (§2) or pass `--checkpoint PATH`. |
| `no datapoints found under root_dir=...` | `system.json` paths don't match the layout in §4; or generate the smoke dataset. |
| `CUDA out of memory` in training | Lower `trainer.batch_size` in the config (the default 64 at 384px needs a large GPU). |
| Pattern PNG missing but JSON present | The optional SVG/cairo stack isn't installed; a matplotlib PNG is written instead — install `svgwrite cairosvg svglib reportlab` for the original rendering. |
| Slow set-up / hangs at startup | wandb is off by default; you are likely hitting data loading — set `trainer.num_workers > 0` on Linux. |

---

### BibTex

Please cite this paper if you find the code/model helpful in your research:

```
 @article{liu2023sewformer,
    author      = {Liu, Lijuan and Xu, Xiangyu and Lin, Zhijie and Liang, Jiabin and Yan, Shuicheng},
    title       = {Towards Garment Sewing Pattern Reconstruction from a Single Image},
    journal     = {ACM Transactions on Graphics (SIGGRAPH Asia)},
    year        = {2023}
  }
```
