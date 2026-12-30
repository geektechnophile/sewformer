# Docker deployment

Runs the Sewformer HTTP inference service (`Sewformer/service.py`) in a
container, so other services can call it without setting up a Python
environment on the host.

- Image: Python 3.11 + PyTorch 2.5.1 (CPU by default, optional CUDA build)
- Entry: `python service.py --host 0.0.0.0 --port 8000`
- The checkpoint (551 MB) is **not** baked into the image — your local file
  is bind-mounted read-only and selected via `SEWFORMER_CHECKPOINT`.

## Prerequisites

- Docker Engine with the Compose v2 plugin (`docker compose version`)
- Your local checkpoint file, e.g.
  `~/ai-space/my-sewformer/hugging-asset/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth`
- For the GPU variant only: NVIDIA GPU + driver and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)

## Quick start (CPU)

From the repository root:

```bash
docker compose up -d --build
docker compose logs -f sewformer        # wait for "model loaded"
curl http://localhost:8000/health       # -> {"status":"ok","model_ready":true,...}
curl -X POST http://localhost:8000/predict -F image=@photo.jpg
```

By default Compose mounts
`../hugging-asset/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth`
(the layout `<parent-of-repo>/hugging-asset/...`) read-only at
`/ckpts/checkpoint.pth` and sets `SEWFORMER_CHECKPOINT=/ckpts/checkpoint.pth`.

If your checkpoint lives somewhere else, override the host path — no file
edits needed:

```bash
SEWFORMER_CKPT_HOST=/absolute/path/to/your/checkpoint.pth docker compose up -d
```

Interactive API docs: <http://localhost:8000/docs>

Retro web UI: <http://localhost:8000/ui/> (served by the same container; the
browser needs internet for the Three.js CDN — see
[CAPABILITIES.md](CAPABILITIES.md)).

## GPU variant

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec sewformer \
  python -c "import torch; print(torch.cuda.is_available())"   # expect True
```

The GPU override rebuilds with the CUDA 12.4 torch wheel, sets
`SEWFORMER_DEVICE=cuda:0`, reserves one host GPU for the container, and
tags the image `sewformer:gpu` (so it doesn't overwrite the CPU image).
Note the first `--build` must download the larger CUDA wheels; subsequent
builds reuse the layer cache.

**VRAM sizing:** the model has ~46M parameters — about 184 MB of FP32
weights. (The 551 MB checkpoint *file* looks bigger because it also
stores Adam optimizer state, which inference discards.) The service
processes one image at a time, so inference typically uses only ~1–2 GB
of VRAM: an 8 GB card has comfortable headroom, and no FP16 or
batch-size tuning is needed. You can confirm on the host with
`nvidia-smi` while a prediction is running.

## Access from other services / the LAN

Port 8000 is published on all host interfaces (`"8000:8000"`), so other
local services and LAN machines can use `http://<host-LAN-IP>:8000`
(find the IP with `hostname -I`). If a firewall is active, open the port,
e.g. `sudo ufw allow 8000/tcp`. On Docker Desktop / WSL2 the published
port is reachable from Windows and from the WSL distro alike.

## Plain Docker (no Compose)

```bash
docker build -t sewformer:local .

docker run -d --name sewformer --restart unless-stopped \
  -p 8000:8000 \
  -e SEWFORMER_DEVICE=cpu \
  -e SEWFORMER_CHECKPOINT=/ckpts/checkpoint.pth \
  -v ~/ai-space/my-sewformer/hugging-asset/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth:/ckpts/checkpoint.pth:ro \
  sewformer:local
```

GPU equivalent: add `--gpus all`, build with
`--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124`, and
use `-e SEWFORMER_DEVICE=cuda:0`.

## Using the image for CLI inference

The image contains the full `Sewformer/` code, so you can also run the
CLI inside it (replace the service command):

```bash
docker run --rm -e SEWFORMER_CHECKPOINT=/ckpts/checkpoint.pth \
  -v ~/ai-space/my-sewformer/hugging-asset/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth:/ckpts/checkpoint.pth:ro \
  sewformer:local \
  python inference.py -t deepfashion -d assets/data/deepfashion -o outputs/deepfashion
```

Outputs land in the container's `/app/Sewformer/outputs`. To keep them on
the host, mount a volume, e.g. add `-v ./outputs:/app/Sewformer/outputs`
(a commented example is included in `docker-compose.yml`).

## Garment pipeline CLI (Compose `pipeline` service)

The same image also contains [`garment_pipeline/`](../garment_pipeline/README.md)
(canonical schema, parametric generator, synthetic dataset bridge,
Sewformer image adapter, NeuralTailor-style point-cloud model, exporters,
eval metrics). It runs as the **`pipeline`** Compose service — a batch CLI
behind the `pipeline` profile, sharing the service image, checkpoint mount,
and (with the GPU override) GPU reservation:

```bash
# CPU (mtimes/paths are container paths under /app; ./outputs is bind-mounted)
docker compose run --rm pipeline generate-pattern --category dress --random --seed 3 --out /app/outputs/dress.json
docker compose run --rm pipeline validate /app/outputs/dress.json
docker compose run --rm pipeline export /app/outputs/dress.json --format dxf --out /app/outputs/dress.dxf
docker compose run --rm pipeline generate-dataset --out /app/outputs/synth --n 200 --points 4096
docker compose run --rm pipeline predict-image /app/outputs/photo.jpg --out /app/outputs/photo.pattern.json

# GPU (RTX 4070 / 8 GB): add the GPU override file
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm pipeline \
  train-neuraltailor --steps 2000 --batch 8 --points 2048 --device cuda:0 --out /app/outputs/nt/ckpt.pth
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm pipeline \
  predict-points /app/outputs/cloud.npz --checkpoint /app/outputs/nt/ckpt.pth --device cuda:0 --out /app/outputs/pred.json
```

Notes:

- Host `./outputs` ⇄ container `/app/outputs` (read/write): put input
  photos/point clouds there and collect results/checkpoints back on the host.
  `./outputs` is excluded from the image build context (`.dockerignore`).
- The checkpoint is mounted read-only at `/ckpts/checkpoint.pth` and
  selected via `SEWFORMER_CHECKPOINT` (Module 3 `predict-image` uses it;
  override the host path with `SEWFORMER_CKPT_HOST` as for the service).
- `SEWFORMER_DEVICE` defaults to `cpu` for the pipeline service; the GPU
  override sets `cuda:0`. Module 3 inference uses ~1–2 GB VRAM; Module 4
  training flags (`--batch`, `--points`, `--hidden`) are the VRAM knobs.
- Without Compose, run the CLI directly:
  `docker run --rm -v ./outputs:/app/outputs sewformer:local python -m garment_pipeline validate /app/outputs/dress.json`
  (`PYTHONPATH=/app` is baked into the image).

## Configuration

| Variable | Meaning |
|---|---|
| `SEWFORMER_CHECKPOINT` | Checkpoint path **inside** the container (set to the mounted `/ckpts/checkpoint.pth` by Compose) |
| `SEWFORMER_CKPT_HOST` | Host path of the checkpoint file (Compose only, interpolated on the host) |
| `SEWFORMER_DEVICE` | `cpu` or `cuda:0`; unset = auto-detect (CUDA if available, else CPU) |
| `SEWFORMER_CONFIG` | YAML config inside the container (default `configs/test.yaml`) |

Full checkpoint resolution order (`--checkpoint` > `$SEWFORMER_CHECKPOINT` >
`system.json "checkpoint"` > `NN.pre-trained` > `assets/ckpts/...`) is
documented in the [ReadMe](../ReadMe.md#2-pre-trained-checkpoint-needed-for-inference);
inside the container the env var is the practical knob.

## Notes & troubleshooting

- **First start is slow**: pulling/building downloads ~1 GB (CPU image),
  and loading the 551 MB checkpoint on CPU takes up to a minute. The
  image's `HEALTHCHECK` has a 180 s start period for this reason —
  `docker compose ps` will show `(unhealthy)` only if `/health` still
  fails after that.
- **Container exits immediately**: usually the checkpoint mount path is
  wrong (Docker silently creates an empty directory/file for a missing
  host path). Check `docker compose logs sewformer` — the service prints
  every path it searched.
- **Port already in use**: change the host side of the mapping, e.g.
  `"8001:8000"` in `docker-compose.yml`, and call port 8001 on the host.
- **GPU not detected**: run `nvidia-smi` on the host, confirm
  `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`
  works, and check the Container Toolkit is installed.
- **Updating**: `git pull`, then `docker compose up -d --build` again;
  the old image is replaced and the checkpoint mount is untouched.
- **Sizes**: CPU image ≈ 1 GB, GPU image larger (CUDA wheels). Neither
  contains the checkpoint.
