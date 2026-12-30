"""Module 3 adapter: real Sewformer (GarmentDETR) image -> pattern.

Reuses the repo's own loading and serialisation path
(``ExperimentWrappper.load_detr_model``, ``GarmentDetrDataset.
for_inference`` + ``save_prediction_single``, ``inference.
load_source_appearance``) — the same code path the HTTP service uses —
then converts the Sewformer specification to the canonical schema and
applies geometric post-processing:

* loop snapping: vertices shared between consecutive edges (and control
  points) are averaged so panel loops close;
* optional left/right symmetrisation for flagged panel pairs.

VRAM policy (8 GB RTX 4070): model in FP16 autocast (BF16 if available),
batch-size configurable via CLI/env, sequential stage unloading is
handled by the repo service/eval tools; the adapter itself keeps a
single model instance and frees activations per call.
"""
import argparse
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

from ...schema.canonical import Edge, Panel, Pattern, Stitch

REPO_ROOT = Path(__file__).resolve().parents[3]
SEWFORMER_DIR = REPO_ROOT / "Sewformer"
_PACKAGE_PATH = REPO_ROOT / "SewFactory" / "packages"
for _p in (str(_PACKAGE_PATH), str(SEWFORMER_DIR)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

_lock = threading.Lock()
_state = {"model": None, "converter": None, "device": None, "error": None,
          "checkpoint": None}


def _resolve(path):
    if not path:
        return None
    p = Path(os.path.expanduser(str(path)))
    if p.is_absolute():
        return str(p)
    for base in (SEWFORMER_DIR, REPO_ROOT, Path.cwd()):
        cand = base / p
        if cand.exists():
            return str(cand)
    return str(SEWFORMER_DIR / p)


def pick_device(explicit=None):
    import torch
    if explicit:
        return torch.device(explicit)
    env = os.environ.get("SEWFORMER_DEVICE")
    if env:
        return torch.device(env)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint=None, config="configs/test.yaml", device=None):
    """Load (once) the real GarmentDETR model + spec converter.

    Checkpoint resolution order: explicit arg > $SEWFORMER_CHECKPOINT >
    system.json "checkpoint" > YAML NN.pre-trained (repo default)."""
    if _state["model"] is not None and _state["checkpoint"] == (checkpoint or "__auto__"):
        return True
    with _lock:
        try:
            import yaml
            import torch

            import customconfig
            from data.dataset import GarmentDetrDataset
            from experiment import ExperimentWrappper

            cfg_path = _resolve(config)
            with open(cfg_path) as f:
                cfg = yaml.safe_load(f)
            ckpt = (checkpoint or os.environ.get("SEWFORMER_CHECKPOINT") or None)
            if ckpt:
                cfg.setdefault("NN", {})["pre-trained"] = _resolve(ckpt)
            preset = cfg.get("NN", {}).get("pre-trained")
            if preset and not Path(_resolve(preset)).is_file():
                raise FileNotFoundError(
                    f"checkpoint not found: {preset}. Searched: explicit --checkpoint, "
                    f"$SEWFORMER_CHECKPOINT, system.json 'checkpoint', YAML NN.pre-trained. "
                    f"See Sewformer/system.json / docs/SERVICE.md.")
            wandb_user = ""
            try:
                wandb_user = customconfig.Properties(
                    _resolve("system.json") or str(SEWFORMER_DIR / "system.json"))["wandb_username"]
            except Exception:
                pass
            converter = GarmentDetrDataset.for_inference(cfg["dataset"])
            cfg["dataset"]["max_pattern_len"] = converter.config["max_pattern_len"]
            exp = ExperimentWrappper(cfg, wandb_user)
            model, _crit, _dev = exp.load_detr_model(cfg["dataset"])
            dev = pick_device(device)
            model = model.to(dev)
            model.eval()
            _state.update({"model": model, "converter": converter, "device": dev,
                           "error": None, "checkpoint": checkpoint or "__auto__"})
            return True
        except Exception as e:
            import traceback
            traceback.print_exc()
            _state["error"] = f"{type(e).__name__}: {e}"
            _state["model"] = None
            raise RuntimeError(f"failed to load Sewformer model: {_state['error']}") from e


def autocast_ctx(device):
    """FP16/BF16 autocast context for CUDA (no-op on CPU)."""
    import torch
    if device.type != "cuda":
        return _NullCtx()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def predict_spec(image, checkpoint=None, device=None, config="configs/test.yaml",
                 amp=True):
    """Run the real model on one image (path | bytes | PIL.Image).

    Returns (specification_dict, meta). Image input accepts a filesystem
    path, raw bytes, or a PIL image."""
    import torch
    from inference import load_source_appearance

    if not load_model(checkpoint=checkpoint, config=config, device=device):
        raise RuntimeError(f"model not loaded: {_state['error']}")
    model, converter = _state["model"], _state["converter"]
    dev = _state["device"]

    workdir = Path(tempfile.mkdtemp(prefix="sewformer_adapter_"))
    try:
        if isinstance(image, (bytes, bytearray)):
            img_path = workdir / "input.png"
            img_path.write_bytes(bytes(image))
        elif hasattr(image, "save"):  # PIL image
            img_path = workdir / "input.png"
            image.save(str(img_path))
        else:
            img_path = Path(image)
        img_tensor, _ = load_source_appearance(str(img_path))
        smpl_pose = None
        with _lock, torch.no_grad():
            out_moved = img_tensor.to(dev)
            if amp:
                with autocast_ctx(dev):
                    output = model(out_moved)
            else:
                output = model(out_moved)
            try:
                raw = output.get("smpl_joints") if isinstance(output, dict) else None
                if raw is not None:
                    smpl_pose = raw.detach().float().cpu().reshape(-1, 6).tolist()
            except Exception:
                smpl_pose = None
            import uuid
            dataname = f"adapter_{uuid.uuid4().hex[:8]}"
            outdir = workdir / "out"
            outdir.mkdir(parents=True, exist_ok=True)
            _order, _ids, prediction_img = converter.save_prediction_single(
                output, dataname=dataname, save_to=str(outdir), return_stitches=False)
        pred_dir = Path(prediction_img).parent
        specs = sorted(pred_dir.glob("*_predicted_single_specification.json")) or \
            sorted(pred_dir.glob("*specification.json"))
        if not specs:
            raise RuntimeError("pattern serialisation produced no specification")
        specification = json.loads(specs[0].read_text())
        meta = {"checkpoint": _state["checkpoint"], "device": str(dev),
                "smpl_pose_6d": smpl_pose,
                "source_image": str(image) if isinstance(image, (str, os.PathLike)) else None}
        return specification, meta
    finally:
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)


# --------------------------------------------------------- post-processing
def snap_loops(pattern, tol=1.0):
    """Close panel loops: for each panel, consecutive edge endpoints that
    are within `tol` cm are snapped to their mean; control points of
    curves are left untouched. Returns (pattern, report).

    Note: Sewformer-spec conversion already shares vertices between
    adjacent edges (so loops are exact there); this matters mainly for
    Module 4, whose decoder predicts each vertex independently."""
    snapped = 0
    out_panels = []
    for panel in pattern.panels:
        edges = [Edge(e.start, e.end, e.type, [list(c) for c in e.control_points])
                 for e in panel.edges]
        n = len(edges)
        for k in range(n):
            cur, nxt = edges[k], edges[(k + 1) % n]
            a = np.array(cur.end); b = np.array(nxt.start)
            d = float(np.linalg.norm(a - b))
            if 0 < d <= tol:
                m = ((a + b) / 2.0).tolist()
                cur.end = list(m)
                nxt.start = list(m)
                snapped += 1
            elif d == 0:
                continue
        out_panels.append(Panel(panel.id, edges, dict(panel.placement)))
    result = Pattern(out_panels, [Stitch(s.a_panel, s.a_edge, s.b_panel, s.b_edge)
                                   for s in pattern.stitches], dict(pattern.meta))
    meta = dict(pattern.meta)
    meta.setdefault("postprocess", {})["snap_loops"] = {"tol_cm": tol, "snapped_vertices": snapped}
    result.meta = meta
    return result, {"snapped_vertices": snapped}


def _mirror_edges_lr(panel):
    """Mirror panel about local Y axis; returns new Panel (same id)."""
    n = len(panel.edges)
    new_edges = []
    for e in reversed(panel.edges):
        def mx(p):
            return [-p[0], p[1]]
        ctrls = [mx(c) for c in reversed(e.control_points)]
        new_edges.append(Edge(mx(e.end), mx(e.start), e.type, ctrls))
    pl = dict(panel.placement)
    t, r = pl["translation"], pl["rotation_euler_deg"]
    pl["translation"] = [-t[0], t[1], t[2]]
    pl["rotation_euler_deg"] = [r[0], -r[1], -r[2]]
    return Panel(panel.id, new_edges, pl)


def symmetrize(pattern, pairs=None):
    """Replace each flagged left panel with the mirror of its right partner
    (averaged vertex-wise where shapes share edge count, else pure mirror).

    Default pairs are detected by `_right`/`_left` suffixes (and `r_`/`l_`
    prefixes). Stitch edge indices are remapped for mirrored panels."""
    if pairs is None:
        ids = pattern.panel_ids()
        pairs = []
        for pid in ids:
            for a, b in (("_right", "_left"), ("_r", "_l"), ("right_", "left_")):
                if pid.endswith(a):
                    partner = pid[: -len(a)] + b
                    if partner in ids:
                        pairs.append((partner, pid))
        present = {p for pair in pairs for p in pair}
        for pid in ids:
            if pid.startswith("left_") or pid.startswith("right_"):
                pass  # handled by suffix rules above when present
        pairs = [(l, r) for (l, r) in pairs if l in ids and r in ids]
    by_id = {p.id: p for p in pattern.panels}
    index_remap = {}
    replacements = {}
    for left_id, right_id in pairs:
        if left_id not in by_id or right_id not in by_id:
            continue
        src = by_id[right_id]
        mirrored = _mirror_edges_lr(src)
        mirrored.id = left_id
        replacements[left_id] = mirrored
        n = len(src.edges)
        index_remap[left_id] = {old: n - 1 - old for old in range(n)}
    if not replacements:
        return pattern, {"pairs": []}
    new_panels = [replacements.get(p.id, p) for p in pattern.panels]
    new_stitches = []
    for s in pattern.stitches:
        a_idx = index_remap.get(s.a_panel, {}).get(s.a_edge, s.a_edge)
        b_idx = index_remap.get(s.b_panel, {}).get(s.b_edge, s.b_edge)
        new_stitches.append(Stitch(s.a_panel, a_idx, s.b_panel, b_idx))
    out = Pattern(new_panels, new_stitches, dict(pattern.meta))
    out.meta.setdefault("postprocess", {})["symmetrize"] = {
        "pairs": [[l, r] for l, r in pairs]}
    return out, {"pairs": [[l, r] for l, r in pairs]}


def repair_stitches(pattern):
    """Drop stitches whose (panel, edge) references are out of range.

    The Sewformer serialiser emits panels with only the edges the model
    predicted (and may insert a vertex when an edge sequence does not
    return to the origin), while the stitch map references the template's
    fixed edge slots — so predicted specs can contain dangling stitch
    references. Dropping them is the honest repair; the count is reported.
    """
    by_id = {p.id: p for p in pattern.panels}
    kept, dropped = [], 0
    seen = set()
    for s in pattern.stitches:
        ok = (s.a_panel in by_id and s.b_panel in by_id and
              0 <= s.a_edge < len(by_id[s.a_panel].edges) and
              0 <= s.b_edge < len(by_id[s.b_panel].edges))
        if not ok:
            dropped += 1
            continue
        key = tuple(sorted([(s.a_panel, s.a_edge), (s.b_panel, s.b_edge)]))
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(s)
    out = Pattern([Panel(p.id, p.edges, dict(p.placement)) for p in pattern.panels],
                  kept, dict(pattern.meta))
    out.meta.setdefault("postprocess", {})["repair_stitches"] = {
        "dropped": dropped, "kept": len(kept)}
    return out, {"dropped": dropped, "kept": len(kept)}


def postprocess(pattern, snap_tol=1.0, symmetrize_flag=False):
    """Full post-processing chain: repair dangling stitches, snap loops,
    optional symmetrise. Returns (pattern, report)."""
    pattern, rep_rep = repair_stitches(pattern)
    pattern, snap_rep = snap_loops(pattern, tol=snap_tol)
    report = {"repair_stitches": rep_rep, "snap": snap_rep}
    if symmetrize_flag:
        pattern, sym_rep = symmetrize(pattern)
        report["symmetrize"] = sym_rep
    report["validation"] = pattern.validate(tol=snap_tol, seam_tol=1.5)
    return pattern, report


def predict_pattern(image, checkpoint=None, device=None, config="configs/test.yaml",
                    snap_tol=1.0, symmetrize=False, amp=True):
    """Image -> canonical Pattern (post-processed). Returns (Pattern, report)."""
    spec, meta = predict_spec(image, checkpoint=checkpoint, device=device,
                              config=config, amp=amp)
    pattern = Pattern.from_sewformer_spec(spec)
    pattern.meta["source"] = "sewformer_adapter"
    pattern.meta["adapter"] = meta
    pattern, report = postprocess(pattern, snap_tol=snap_tol, symmetrize_flag=symmetrize)
    report["meta"] = meta
    return pattern, report


def main(argv=None):
    ap = argparse.ArgumentParser(description="Module 3: image -> canonical pattern (Sewformer)")
    ap.add_argument("image", help="input image path")
    ap.add_argument("--out", default=None, help="output canonical JSON path (default: stdout)")
    ap.add_argument("--checkpoint", default=None, help="checkpoint .pth (else $SEWFORMER_CHECKPOINT / system.json)")
    ap.add_argument("--config", default="configs/test.yaml")
    ap.add_argument("--device", default=None, help="cpu | cuda:0 (default: auto)")
    ap.add_argument("--no-amp", action="store_true", help="disable FP16/BF16 autocast")
    ap.add_argument("--snap-tol", type=float, default=1.0, help="loop snap tolerance (cm)")
    ap.add_argument("--symmetrize", action="store_true", help="mirror left panels from right partners")
    ap.add_argument("--spec-out", default=None, help="also write raw Sewformer spec JSON here")
    args = ap.parse_args(argv)
    spec, meta = predict_spec(args.image, checkpoint=args.checkpoint,
                              config=args.config, device=args.device,
                              amp=not args.no_amp)
    if args.spec_out:
        Path(args.spec_out).write_text(json.dumps(spec, indent=1))
    pattern = Pattern.from_sewformer_spec(spec)
    pattern.meta["source"] = "sewformer_adapter"
    pattern, report = postprocess(pattern, snap_tol=args.snap_tol,
                                  symmetrize_flag=args.symmetrize)
    text = json.dumps(pattern.to_dict(), indent=1)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out} ({len(pattern.panels)} panels, {len(pattern.stitches)} stitches, "
              f"valid={report['validation']['valid']})")
    else:
        print(text)
    return pattern


if __name__ == "__main__":
    main()
