# Sewformer as a local HTTP service

`Sewformer/service.py` wraps the inference code in a FastAPI service that
binds **`0.0.0.0`** by default, so other services on the same machine, other
devices on your LAN, or containers on a shared Docker network can call it.
(Do **not** bind `127.0.0.1` if other machines/services must reach it.)

## 1. One-time setup

```bash
cd sewformer/Sewformer
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # or .../whl/cpu
pip install -r requirements.txt -r requirements-service.txt

# If the checkpoint already exists locally, just point system.json at it
# ("checkpoint" key, ~ expanded) — e.g.:
#   "checkpoint": "~/ai-space/my-sewformer/hugging-asset/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth"
# Resolution order: --checkpoint > $SEWFORMER_CHECKPOINT > system.json "checkpoint" > NN.pre-trained > assets/ckpts/
# Otherwise download it into assets/ckpts/:
mkdir -p assets/ckpts
curl -L -o assets/ckpts/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth \
  https://huggingface.co/liulj/sewformer/resolve/main/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth
```

## 2. Start the service

```bash
# from Sewformer/ — GPU auto-used if available:
python service.py --host 0.0.0.0 --port 8000

# force CPU / different checkpoint / port:
python service.py --host 0.0.0.0 --port 8000 --device cpu \
  --checkpoint /path/to/checkpoint.pth
```

Equivalent uvicorn form:

```bash
SEWFORMER_CHECKPOINT=assets/ckpts/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth \
  uvicorn service:app --host 0.0.0.0 --port 8000
```

Find this machine's LAN IP (use it from other services/devices):
`hostname -I` (Linux) · `ipconfig` (Windows) · `ipconfig getifaddr en0` (macOS)

Allow port 8000 through the firewall once, e.g. Ubuntu:
`sudo ufw allow 8000/tcp`; Windows: allow Python/`8000` inbound in Defender Firewall.

## 3. Call it

Health check (from the same machine `localhost`, from another service/machine use the LAN IP):

```bash
curl http://localhost:8000/health
curl http://192.168.1.50:8000/health        # other device/service on the LAN
```

Predict from an image file (multipart):

```bash
curl -F image=@photo.jpg http://localhost:8000/predict
curl -F image=@photo.jpg "http://192.168.1.50:8000/predict?return_png=true"
```

Predict with JSON/base64 (handy for service-to-service calls):

```bash
python - <<'PY'
import base64, requests
b64 = base64.b64encode(open("photo.jpg", "rb").read()).decode()
r = requests.post("http://192.168.1.50:8000/predict-base64?return_png=true",
                  json={"image_b64": b64, "filename": "photo.jpg"}, timeout=120)
d = r.json()
print(d["num_panels"], d["num_stitches"])
spec = d["specification"]      # panels + stitches + 3D placement
if d.get("pattern_png_b64"):   # visualisation, base64 PNG
    open("pattern.png", "wb").write(base64.b64decode(d["pattern_png_b64"]))
PY
```

Interactive API docs (Swagger): `http://<host>:8000/docs`

## 4. Endpoints

| Method & path | Body | Returns |
|---|---|---|
| `GET /health` | – | `{status, model_ready, device, error, config}` (`503` semantics via `model_ready:false` + reason if the checkpoint failed to load) |
| `POST /predict` | multipart field `image` (+ optional `?return_png=true`) | `{filename, num_panels, panel_names, num_stitches, specification, pattern_png_b64?}` |
| `POST /predict-base64` | JSON `{"image_b64": "...", "filename": "x.jpg"}` (+ optional `?return_png=true`) | same as above |
| `GET /docs` | – | Swagger UI |

Notes: inference requests are serialised through one model instance
(single GPU/CPU process) — throughput is one image at a time per worker.
Run multiple processes on different ports (`--port 8000`, `8001`, …) each
bound to its own GPU if you need parallelism. There is no auth — keep it on
a trusted LAN/VPN; put it behind a reverse proxy if you expose it further.

## 5. Run it as a background service (examples)

Linux (systemd user service): create `~/.config/systemd/user/sewformer.service`:

```ini
[Unit]
Description=Sewformer inference service
After=network.target

[Service]
WorkingDirectory=/path/to/sewformer/Sewformer
ExecStart=/path/to/sewformer/Sewformer/.venv/bin/python service.py --host 0.0.0.0 --port 8000
Restart=on-failure

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload && systemctl --user enable --now sewformer
journalctl --user -u sewformer -f
```

Windows: run `pythonw service.py ...` from a script/task-scheduler job, or
use `nssm`/Windows Service wrapper around the same command. macOS: a
`launchd` plist with the same command works analogously.
