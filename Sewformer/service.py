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

from typing import Optional  # noqa: E402

from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import time  # noqa: E402

import numpy as np  # noqa: E402

import customconfig  # noqa: E402
import mesh_tools  # noqa: E402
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
    smpl = _smpl_path()
    return {
        "status": "ok" if ready else "degraded",
        "model_ready": ready,
        "device": _state["device"],
        "error": _state["error"],
        "config": _state["config"],
        "smpl_available": bool(smpl and os.path.isfile(smpl)),
        "ui": "/ui/",
    }


@app.get("/")
def root():
    return {
        "service": "Sewformer inference service",
        "ui": "/ui/",
        "docs": "/docs",
        "health": "/health",
        "predict": "POST /predict  (multipart field: image)  |  POST /predict-base64 (JSON image_b64)",
    }


class Base64Request(BaseModel):
    image_b64: str
    filename: str = "image.jpg"


def _predict_from_bytes(image_bytes: bytes, filename: str, return_png: bool, log=None):
    _log = log or (lambda _msg: None)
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
        _log(f"image ready: {filename} ({len(image_bytes) / 1024:.0f} KB); running model on {device} ...")
        smpl_pose = None
        with _lock, torch.no_grad():
            output = model(img_tensor.to(device))
            try:
                raw_pose = output.get("smpl_joints") if isinstance(output, dict) else None
                if raw_pose is not None:
                    smpl_pose = raw_pose.detach().cpu().reshape(-1, 6).tolist()
            except Exception:
                smpl_pose = None
            _log("model forward done; converting prediction to sewing pattern ...")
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
        if smpl_pose is not None:
            # predicted SMPL body-joint rotations (22 joints x 6D), consumed
            # by the body/pose endpoints when an SMPL model file is present
            result["smpl_pose_6d"] = smpl_pose
        if return_png:
            # serialize() names the file <name><tag>_pattern.png with
            # tag='_predicted_single_', so glob rather than reconstruct it
            png_candidates = sorted(pred_dir.glob("*_pattern.png"))
            if png_candidates:
                result["pattern_png_b64"] = base64.b64encode(png_candidates[0].read_bytes()).decode()
        _log(f"done: {result['num_panels']} panels, {result['num_stitches']} stitches")
        _log(f"done: {result['num_panels']} panels, {result['num_stitches']} stitches")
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


# ------------------------------------------------------------- async jobs
# Prediction jobs with log streaming. Model/converter are shared with the
# synchronous endpoints; _predict_from_bytes serialises GPU work through
# _lock, so plain worker threads are safe.

_JOBS = {}
_JOBS_ORDER = []
_JOBS_MAX = 20


def _job_log(job_id, message):
    job = _JOBS.get(job_id)
    if job is not None:
        job["logs"].append(str(message))


def _job_new(job_type):
    job_id = uuid.uuid4().hex[:12]
    job = {"job_id": job_id, "type": job_type, "status": "queued", "logs": [],
           "created": time.time(), "error": None, "result": None}
    _JOBS[job_id] = job
    _JOBS_ORDER.append(job_id)
    while len(_JOBS_ORDER) > _JOBS_MAX:
        _JOBS.pop(_JOBS_ORDER.pop(0), None)
    return job


def _predict_job(job_id, data, filename, return_png):
    job = _JOBS[job_id]
    job["status"] = "running"
    _job_log(job_id, f"job {job_id} started ({filename})")
    try:
        result = _predict_from_bytes(data, filename, return_png,
                                     log=lambda m: _job_log(job_id, m))
        job["result"] = result
        job["status"] = "done"
        _job_log(job_id, "job done")
    except HTTPException as e:
        job["status"] = "error"
        job["error"] = e.detail
        _job_log(job_id, f"error: {e.detail}")
    except Exception as e:
        traceback.print_exc()
        job["status"] = "error"
        job["error"] = f"{type(e).__name__}: {e}"
        _job_log(job_id, f"error: {job['error']}")


@app.post("/api/jobs/predict", status_code=202)
async def create_predict_job(image: UploadFile = File(...), return_png: bool = Query(False)):
    data = await image.read()
    job = _job_new("predict")
    threading.Thread(target=_predict_job, daemon=True,
                     args=(job["job_id"], data, image.filename or "image.jpg", return_png)).start()
    return {"job_id": job["job_id"], "status": job["status"]}


@app.get("/api/jobs")
def list_jobs():
    return [{"job_id": _JOBS[j]["job_id"], "type": _JOBS[j]["type"], "status": _JOBS[j]["status"],
             "created": _JOBS[j]["created"], "error": _JOBS[j]["error"]}
            for j in reversed(_JOBS_ORDER) if j in _JOBS]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job: {job_id}")
    return job


@app.get("/api/jobs/{job_id}/logs")
def get_job_logs(job_id: str, after: int = Query(0)):
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job: {job_id}")
    after = max(0, after)
    return {"status": job["status"], "logs": job["logs"][after:], "next": len(job["logs"])}


@app.get("/api/capabilities")
def capabilities():
    smpl = _smpl_path()
    return {
        "model_ready": _state["model"] is not None,
        "device": _state["device"],
        "smpl_available": bool(smpl and os.path.isfile(smpl)),
        "smpl_path": smpl or None,
        "ui": "/ui/",
        "pattern_formats": ["svg", "dxf", "pdf", "png", "json"],
        "mesh_formats": ["json", "obj", "ply", "glb", "zip"],
        "texture_kinds": ["solid", "checker", "stripes", "dots", "custom"],
    }


# ------------------------------------------------------- pattern / mesh API
class TextureSpec(BaseModel):
    kind: str = "solid"  # solid | checker | stripes | dots | custom
    color: str = "#4477aa"
    color2: str = "#dddddd"
    scale: int = 4
    image_b64: Optional[str] = None  # for kind="custom" (uploaded image)


class PatternLayoutRequest(BaseModel):
    specification: dict
    offsets: Optional[dict] = None  # {panel: [dx, dy]} cm (user edits)
    hidden: Optional[list] = None   # panel names to exclude
    gap: float = 5.0


class PatternExportRequest(PatternLayoutRequest):
    format: str = "svg"  # svg | dxf | pdf | png | json


class MeshRequest(BaseModel):
    specification: dict
    scale: Optional[list] = None  # [sx, sy, sz] preview transform on 3D positions


class MeshExportRequest(MeshRequest):
    format: str = "obj"  # obj | ply | glb | zip (obj+mtl+texture)
    texture: Optional[TextureSpec] = None


class BodyRequest(BaseModel):
    betas: Optional[list] = None                # SMPL shape components (len<=10)
    pose_mode: str = "zero"                     # zero (T-pose rest) | predicted
    job_id: Optional[str] = None                # predict job with smpl_pose_6d
    shoulder_abduction_deg: float = 0.0         # approximate A-pose adjustment
    height_scale: float = 1.0                   # uniform Y scale on body verts


def _file_response(data: bytes, media_type: str, filename: str):
    return Response(content=data, media_type=media_type,
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


def _texture_png(spec: Optional[TextureSpec]):
    if spec is None:
        return None
    custom = mesh_tools.texture_png_from_b64(spec.image_b64) if spec.image_b64 else None
    return mesh_tools.make_texture(kind=spec.kind, color=spec.color, color2=spec.color2,
                                   scale=spec.scale, image_bytes=custom)


@app.post("/api/pattern/layout")
def pattern_layout(req: PatternLayoutRequest):
    """2D layout (sampled panel outlines + layout offsets) for canvas preview."""
    return mesh_tools.layout_to_json(req.specification, offsets=req.offsets,
                                     hidden=req.hidden, gap=req.gap)


@app.post("/api/pattern/export")
def pattern_export(req: PatternExportRequest):
    try:
        data, media_type, filename = mesh_tools.export_pattern(
            req.specification, fmt=req.format, offsets=req.offsets,
            hidden=req.hidden, gap=req.gap)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _file_response(data, media_type, filename)


@app.post("/api/mesh/json")
def mesh_json(req: MeshRequest):
    """Viewer-ready mesh (positions/normals/uvs/indices/panel ranges/stats)."""
    return mesh_tools.build_mesh(req.specification, scale=req.scale)


@app.post("/api/mesh/preview")
def mesh_preview(req: MeshExportRequest):
    """Server-rendered 3D preview PNG (fallback when browser WebGL/Three.js
    is unavailable). Optional texture spec tints faces via panel UVs."""
    try:
        tex_png = _texture_png(req.texture) if req.texture else None
        png = mesh_tools.render_mesh_preview(req.specification, texture_png=tex_png,
                                             scale=req.scale)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"mesh preview failed: {e}")
    return Response(content=png, media_type="image/png")


@app.post("/api/mesh/export")
def mesh_export(req: MeshExportRequest):
    fmt = (req.format or "obj").lower()
    mesh = mesh_tools.build_mesh(req.specification, scale=req.scale)
    tex_png = _texture_png(req.texture)
    if fmt == "obj" and tex_png is None:
        return _file_response(mesh_tools.mesh_to_obj(mesh).encode("utf-8"),
                              "text/plain", "sewformer_garment.obj")
    if fmt in ("obj", "zip"):
        return _file_response(mesh_tools.mesh_zip_bundle(mesh, tex_png),
                              "application/zip", "sewformer_garment.zip")
    if fmt == "ply":
        colors = mesh_tools.sample_texture_colors(mesh, tex_png) if tex_png else None
        return _file_response(mesh_tools.mesh_to_ply(mesh, colors).encode("utf-8"),
                              "text/plain", "sewformer_garment.ply")
    if fmt == "glb":
        return _file_response(mesh_tools.mesh_to_glb(mesh, tex_png),
                              "model/gltf-binary", "sewformer_garment.glb")
    raise HTTPException(status_code=400, detail=f"unsupported mesh format: {fmt}")


@app.post("/api/texture")
def texture_preview(spec: TextureSpec):
    """Procedural/uploaded fabric texture as PNG (preview + export reuse)."""
    try:
        png = _texture_png(spec)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"texture generation failed: {type(e).__name__}: {e}")
    return Response(content=png, media_type="image/png")


# ------------------------------------------------------------ SMPL body/pose
# The repo ships SMPL code (data/human_body_prior: BodyModel + LBS) but no
# SMPL weights (MPI-licensed download). Body/pose endpoints therefore run
# only when SEWFORMER_SMPL_PATH points at a valid .npz model; otherwise
# they answer 503 with these instructions instead of faking a body mesh.

_SMPL_STATE = {"model": None}


def _smpl_path():
    p = os.environ.get("SEWFORMER_SMPL_PATH", "")
    if not p:
        return ""
    p = os.path.expanduser(p)
    if not os.path.isabs(p) and not os.path.exists(p):
        cand = os.path.join(_HERE, p)
        if os.path.exists(cand):
            p = cand
    return p


def _load_smpl():
    if _SMPL_STATE["model"] is not None:
        return _SMPL_STATE["model"], None
    path = _smpl_path()
    if not path or not os.path.isfile(path):
        return None, ("SMPL model file not found. Body-shape/pose editing needs the official "
                      "SMPL model (MPI-licensed, free for research), converted to .npz; set "
                      "SEWFORMER_SMPL_PATH=/path/to/SMPL_NEUTRAL.npz and restart the service. "
                      "This repo ships the SMPL implementation (data/human_body_prior) but "
                      "no weights, so no body mesh can be built (or faked) without it.")
    try:
        from data.human_body_prior.body_model import BodyModel
        device = torch.device(_state["device"]) if _state["device"] else torch.device("cpu")
        bm = BodyModel(path, num_betas=10).to(device)
        bm.eval()
        _SMPL_STATE["model"] = bm
        return bm, None
    except Exception as e:
        traceback.print_exc()
        return None, f"failed to load SMPL model from {path}: {type(e).__name__}: {e}"


def _rotation_log(R):
    """(..., 3, 3) rotation matrices -> (..., 3) axis-angle vectors."""
    R = np.asarray(R, dtype=np.float64)
    cos_t = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_t)
    w = np.stack([R[..., 2, 1] - R[..., 1, 2],
                  R[..., 0, 2] - R[..., 2, 0],
                  R[..., 1, 0] - R[..., 0, 1]], axis=-1)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t ** 2))
    scale = np.where(sin_t > 1e-6, theta / np.maximum(sin_t, 1e-8), 0.5)
    return w * scale[..., None]


def _sixd_to_axis_angle(sixd):
    """(..., 6) Zhou-et-al. 6D rotations -> (..., 3) axis-angle."""
    sixd = np.asarray(sixd, dtype=np.float64)
    a1, a2 = sixd[..., :3], sixd[..., 3:]
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-8)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / (np.linalg.norm(b2, axis=-1, keepdims=True) + 1e-8)
    b3 = np.cross(b1, b2)
    R = np.stack([b1, b2, b3], axis=-1)  # columns = basis vectors
    return _rotation_log(R)


def _axis_angle_to_matrix(aa):
    """(3,) axis-angle -> (3, 3) rotation matrix (Rodrigues)."""
    aa = np.asarray(aa, dtype=np.float64)
    theta = float(np.linalg.norm(aa))
    if theta < 1e-8:
        return np.eye(3)
    k = aa / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


@app.post("/api/body/mesh")
def body_mesh(req: BodyRequest):
    """Real SMPL body mesh (requires SEWFORMER_SMPL_PATH; else HTTP 503)."""
    bm, err = _load_smpl()
    if bm is None:
        raise HTTPException(status_code=503, detail=err)
    try:
        device = next(bm.parameters()).device
        betas = torch.zeros(1, 10, device=device)
        if req.betas:
            vals = (list(req.betas) + [0.0] * 10)[:10]
            betas[0] = torch.tensor(vals, dtype=torch.float32, device=device)

        root_orient = torch.zeros(1, 3, device=device)
        pose_body = torch.zeros(1, 63, device=device)
        if (req.pose_mode or "zero").lower() == "predicted":
            job = _JOBS.get(req.job_id or "")
            pose6 = (job or {}).get("result", {}).get("smpl_pose_6d") if job else None
            if pose6:
                # predicted rotations cover SMPL joints 1..22; pose_body holds
                # joints 1..21 (root excluded) -> first 21 entries
                aa = _sixd_to_axis_angle(np.asarray(pose6, dtype=np.float64))
                n = min(21, len(aa))
                pose_body[0, :3 * n] = torch.tensor(aa[:n].reshape(-1),
                                                    dtype=torch.float32, device=device)
        if req.shoulder_abduction_deg:
            # approximate A-pose: rotate shoulders (pose_body idx 15=L, 16=R)
            # about the frontal (Z) axis, opposite signs per side
            deg = float(req.shoulder_abduction_deg)
            for pidx, sgn in ((15, -1.0), (16, 1.0)):
                cur = pose_body[0, 3 * pidx:3 * pidx + 3].detach().cpu().numpy()
                Rz = _axis_angle_to_matrix(np.array([0.0, 0.0, np.deg2rad(sgn * deg)]))
                new = _rotation_log(Rz @ _axis_angle_to_matrix(cur))
                pose_body[0, 3 * pidx:3 * pidx + 3] = torch.tensor(
                    new, dtype=torch.float32, device=device)

        with torch.no_grad():
            out = bm(root_orient=root_orient, pose_body=pose_body,
                     betas=betas, return_dict=True)
        verts = out["v"] if isinstance(out, dict) else getattr(out, "v")
        joints = out.get("J") if isinstance(out, dict) else getattr(out, "J", None)
        verts_np = verts.detach().cpu().numpy()[0].astype(np.float64)
        if req.height_scale and abs(float(req.height_scale) - 1.0) > 1e-6:
            verts_np[:, 1] *= float(req.height_scale)  # SMPL is Y-up: uniform height scale
        faces = bm.f.detach().cpu().numpy()
        return {
            "positions": [[round(float(v), 5) for v in p] for p in verts_np],
            "faces": [[int(v) for v in f] for f in faces],
            "joints": ([[round(float(v), 5) for v in p]
                        for p in joints.detach().cpu().numpy()[0]] if joints is not None else None),
            "stats": {"vertices": int(len(verts_np)), "faces": int(len(faces)),
                      "model_type": getattr(bm, "model_type", "?"), "units": "m (SMPL space)"},
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500,
                            detail=f"SMPL forward failed: {type(e).__name__}: {e} "
                                   f"(model loaded from {_smpl_path()}; pose_body width/model "
                                   f"type may differ — see server logs)")


# --------------------------------------------------------------- static UI
_STATIC_DIR = Path(__file__).resolve().parent / "static"
if _STATIC_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=str(_STATIC_DIR), html=True), name="ui")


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
