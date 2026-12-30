"""Sewformer HTTP inference service.

Run it (binds 0.0.0.0 by default so other services on this host / LAN can
reach it)::

    cd Sewformer
    pip install -r requirements-service.txt
    python service.py --host 0.0.0.0 --port 8000 --checkpoint assets/ckpts/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth

Endpoints
---------
GET  /health          -> {"status": ..., "model_ready": bool, "device": ...}
POST /predict         -> multipart upload:  curl -F image=@photo.jpg http://localhost:8000/predict
POST /predict-base64  -> JSON {"image_b64": "<base64 image>", "filename": "x.jpg"}

Both return JSON with the full predicted sewing-pattern specification
(panels, 3D placement, stitches).  Add ``?return_png=true`` to also get
``pattern_png_b64`` (visualisation of the predicted panels).

Configuration via environment variables:
    SEWFORMER_CONFIG      path to yaml config   (default: configs/test.yaml)
    SEWFORMER_CHECKPOINT  checkpoint path       (overrides NN.pre-trained)
    SEWFORMER_DEVICE      cpu | cuda:0          (default: cuda if available)

Checkpoint resolution order: --checkpoint > $SEWFORMER_CHECKPOINT >
"checkpoint" in system.json (machine-local config, ~ expanded, e.g.
~/ai-space/my-sewformer/hugging-asset/Detr2d-..._checkpoint_37.pth) >
NN.pre-trained in the yaml > assets/ckpts/<default filename>.
"""
import argparse
import base64
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import traceback
import uuid
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
for _p in (os.path.join(_REPO_ROOT, "SewFactory", "packages"), _HERE):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import yaml  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from fastapi import FastAPI, File, HTTPException, Query, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import customconfig  # noqa: E402
from data.dataset import GarmentDetrDataset  # noqa: E402
from inference import load_source_appearance  # noqa: E402
from experiment import ExperimentWrappper, pick_device  # noqa: E402

app = FastAPI(title="Sewformer inference service", version="1.0")

# permissive CORS so browser-based/other local services can call it too
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_state = {"model": None, "converter": None, "device": None, "error": None, "config": None}
_lock = threading.Lock()  # serialize inference (single model instance)


def _resolve(path):
    if path and not os.path.isabs(path) and not os.path.exists(path):
        cand = os.path.join(_HERE, path)
        if os.path.exists(cand):
            return cand
    return path


def load_model():
    """Load model+converter once.  Returns True on success."""
    if _state["model"] is not None:
        return True
    with _lock:
        if _state["model"] is not None:
            return True
        try:
            config_path = _resolve(os.environ.get("SEWFORMER_CONFIG", "configs/test.yaml"))
            with open(config_path) as f:
                config = yaml.safe_load(f)
            ckpt = os.environ.get("SEWFORMER_CHECKPOINT")
            if ckpt:
                config.setdefault("NN", {})["pre-trained"] = _resolve(ckpt)
            else:
                preset = config.get("NN", {}).get("pre-trained")
                if preset:
                    config["NN"]["pre-trained"] = _resolve(preset)

            system_path = _resolve("system.json") or os.path.join(_HERE, "system.json")
            wandb_user = ""
            try:
                wandb_user = customconfig.Properties(system_path)["wandb_username"]
            except Exception:
                pass

            converter = GarmentDetrDataset.for_inference(config["dataset"])
            config["dataset"]["max_pattern_len"] = converter.config["max_pattern_len"]

            experiment = ExperimentWrappper(config, wandb_user)
            model, _criterion, _dev = experiment.load_detr_model(config["dataset"])
            device = torch.device(os.environ.get("SEWFORMER_DEVICE") or "") if os.environ.get("SEWFORMER_DEVICE") else pick_device()
            model = model.to(device)
            model.eval()

            _state.update({"model": model, "converter": converter, "device": str(device),
                           "config": config_path, "error": None})
            print(f"service::model loaded on {device} (config={config_path})", flush=True)
            return True
        except Exception as e:
            _state["error"] = f"{type(e).__name__}: {e}"
            print(f"service::model load FAILED: {_state['error']}", flush=True)
            traceback.print_exc()
            return False


@app.on_event("startup")
def _startup():
    # listen on SEWFORMER_PRELOAD=0 to defer loading until first request
    if os.environ.get("SEWFORMER_PRELOAD", "1") != "0":
        load_model()


@app.get("/health")
def health():
    ready = _state["model"] is not None
    return {
        "status": "ok" if ready else "degraded",
        "model_ready": ready,
        "device": _state["device"],
        "error": _state["error"],
        "config": _state["config"],
    }


@app.get("/")
def root():
    return {
        "service": "Sewformer inference service",
        "docs": "/docs",
        "health": "/health",
        "predict": "POST /predict  (multipart field: image)  |  POST /predict-base64 (JSON image_b64)",
    }


class Base64Request(BaseModel):
    image_b64: str
    filename: str = "image.jpg"


def _predict_from_bytes(image_bytes: bytes, filename: str, return_png: bool):
    if not load_model():
        raise HTTPException(status_code=503, detail=f"model not loaded: {_state['error']}")
    # validate it's really an image
    try:
        Image.open(io.BytesIO(image_bytes)).verify()
    except Exception:
        raise HTTPException(status_code=400, detail="uploaded data is not a valid image")

    workdir = Path(tempfile.mkdtemp(prefix="sewformer_"))
    try:
        ext = os.path.splitext(filename)[1].lower() if "." in filename else ".jpg"
        if ext not in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
            ext = ".jpg"
        img_path = workdir / f"input{ext}"
        img_path.write_bytes(image_bytes)

        img_tensor, _ = load_source_appearance(str(img_path))
        model, converter, device = _state["model"], _state["converter"], torch.device(_state["device"])
        with _lock, torch.no_grad():
            output = model(img_tensor.to(device))
            dataname = f"req_{uuid.uuid4().hex[:8]}"
            os.makedirs(workdir / "out", exist_ok=True)
            _order, _ids, prediction_img = converter.save_prediction_single(
                output, dataname=dataname, save_to=str(workdir / "out"), return_stitches=False)

        pred_dir = Path(prediction_img).parent
        spec_files = sorted(pred_dir.glob("*_predicted_single_specification.json")) or sorted(
            pred_dir.glob("*specification.json"))
        if not spec_files:
            raise HTTPException(status_code=500, detail="pattern serialisation produced no specification")
        specification = json.loads(spec_files[0].read_text())

        panels = specification.get("pattern", {}).get("panels", {})
        result = {
            "filename": filename,
            "num_panels": len(panels),
            "panel_names": sorted(panels.keys()),
            "num_stitches": len(specification.get("pattern", {}).get("stitches", [])),
            "specification": specification,
        }
        if return_png:
            # serialize() names the file <name><tag>_pattern.png with
            # tag='_predicted_single_', so glob rather than reconstruct it
            png_candidates = sorted(pred_dir.glob("*_pattern.png"))
            if png_candidates:
                result["pattern_png_b64"] = base64.b64encode(png_candidates[0].read_bytes()).decode()
        return result
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _run_prediction(data: bytes, filename: str, return_png: bool):
    """Run a prediction, converting unexpected failures into a JSON 500
    carrying the error message (instead of a bare 'Internal Server Error'),
    so API callers can see what went wrong. The full traceback is still
    logged server-side."""
    try:
        return _predict_from_bytes(data, filename, return_png)
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"prediction failed: {type(e).__name__}: {e}")


@app.post("/predict")
async def predict(image: UploadFile = File(...), return_png: bool = Query(False)):
    data = await image.read()
    return _run_prediction(data, image.filename or "image.jpg", return_png)


@app.post("/predict-base64")
def predict_base64(req: Base64Request, return_png: bool = Query(False)):
    try:
        data = base64.b64decode(req.image_b64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="image_b64 is not valid base64")
    return _run_prediction(data, req.filename, return_png)


def main():
    parser = argparse.ArgumentParser(description="Sewformer inference service")
    parser.add_argument("--host", default="0.0.0.0", help="bind address (0.0.0.0 = reachable from other services/LAN)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default=None, help="cpu | cuda:0")
    args = parser.parse_args()

    if args.config:
        os.environ["SEWFORMER_CONFIG"] = args.config
    if args.checkpoint:
        os.environ["SEWFORMER_CHECKPOINT"] = args.checkpoint
    if args.device:
        os.environ["SEWFORMER_DEVICE"] = args.device

    import uvicorn

    print(f"service::starting on http://{args.host}:{args.port}  (docs at /docs)", flush=True)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
