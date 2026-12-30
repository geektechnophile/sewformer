"""Module 4 inference: 3D point cloud -> canonical Pattern JSON.

Loads a trained NeuralTailorNet checkpoint (train.py output), greedily
decodes panel slots, converts placements from the 6D rotation head to
Maya-XYZ Euler degrees, and runs the shared post-processing (loop snap +
stitch repair) so the output satisfies the same gates as Modules 1/3.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ...schema.canonical import Edge, Panel, Pattern
from ..sewformer.adapter import postprocess
from .model import (EDGE_CLASSES, MAX_EDGES, NeuralTailorNet,
                    rotation6d_to_matrix)

PRESENCE_THRESHOLD = 0.5


def load_point_cloud(path):
    """Load .npz (points[,normals]), .npy, .ply (ascii), or demo pattern."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".npz":
        d = np.load(p, allow_pickle=True)
        pts = np.asarray(d["points"], dtype=np.float64)
        nrm = np.asarray(d["normals"], dtype=np.float64) if "normals" in d else None
        return pts, nrm
    if suffix == ".npy":
        arr = np.load(p)
        pts = arr[:, :3]
        nrm = arr[:, 3:6] if arr.shape[1] >= 6 else None
        return pts, nrm
    if suffix == ".ply":
        lines = p.read_text().splitlines()
        hdr_end = next(i for i, l in enumerate(lines) if l.startswith("end_header"))
        rows = []
        for l in lines[hdr_end + 1:]:
            parts = l.split()
            if len(parts) >= 3:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
        return np.array(rows), None
    raise ValueError(f"unsupported point cloud format: {path} (expected .npz/.npy/.ply)")


def estimate_normals(points, k=8):
    """kNN PCA normals without scipy dependency guarantees (uses scipy if
    present, else brute force for small clouds)."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(pts)
        _, idx = tree.query(pts, k=min(k + 1, n))
    except Exception:
        d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        idx = np.argsort(d, axis=1)[:, :min(k + 1, n)]
    normals = np.zeros_like(pts)
    for i in range(n):
        nb = pts[idx[i]] - pts[i]
        cov = nb.T @ nb
        w, v = np.linalg.eigh(cov)
        normals[i] = v[:, 0]
    return normals


def load_model(checkpoint, device):
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    hidden = int(ck.get("hidden", 256))
    model = NeuralTailorNet(taxonomy=ck.get("taxonomy", None) or
                            __import__("garment_pipeline.models.neuraltailor.model",
                                       fromlist=["PANEL_TAXONOMY"]).PANEL_TAXONOMY,
                            max_edges=int(ck.get("max_edges", MAX_EDGES)),
                            hidden=hidden).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


@torch.no_grad()
def predict_from_points(model, points, normals=None, device="cpu",
                        presence_threshold=PRESENCE_THRESHOLD,
                        snap_tol=1.0):
    device = torch.device(device)
    centre = points.mean(axis=0, keepdims=True)
    scale = max(float(np.abs(points - centre).max()), 1e-6)
    if normals is None:
        normals = estimate_normals(points)
    feats = np.concatenate([(points - centre) / scale, normals], axis=1).astype(np.float32)
    feats_t = torch.tensor(feats, device=device).unsqueeze(0)
    results, _g, node_feats = model.decode_greedy(feats_t)
    # stitch pairwise probabilities from the trained stitch head
    slogits = model.stitch_logits(node_feats)[0]  # (S*T, S*T)
    sprobs = torch.sigmoid(slogits).cpu().numpy()
    S, T = len(model.taxonomy), model.max_edges
    panels = []
    EDGE_LIST = EDGE_CLASSES  # ["line","quad","cubic","eos"]
    for s, res in enumerate(results):
        if res["presence"] < presence_threshold:
            continue
        verts = [np.array(v) * 100.0 for v in res["vertices"]]  # un-normalise cm
        if len(verts) < 3:
            continue
        edges = []
        n = len(verts)
        for k in range(n):
            a = verts[k]
            b = verts[(k + 1) % n]
            ty = res["edge_types"][k] if k < len(res["edge_types"]) else 0
            tname = EDGE_LIST[ty] if ty < 3 else "line"
            if tname == "quad" and k < len(res["controls"]):
                c = np.array(res["controls"][k]) * 100.0
                edges.append(Edge.quad(a.tolist(), c.tolist(), b.tolist()))
            elif tname == "cubic" and k < len(res["controls"]):
                c = np.array(res["controls"][k]) * 100.0
                d2 = ((np.array(b) + np.array(a)) / 2.0 + (c - (np.array(a) + np.array(b)) / 2.0) * 0.25)
                edges.append(Edge.cubic(a.tolist(), c.tolist(), d2.tolist(), b.tolist()))
            else:
                edges.append(Edge.line(a.tolist(), b.tolist()))
        pl9 = np.array(res["placement9"], dtype=np.float32)
        trans = (pl9[:3] * 100.0).tolist()
        R = rotation6d_to_matrix(torch.tensor(pl9[3:])).cpu().numpy()
        from .model import matrix_to_euler_xyz_deg
        euler = matrix_to_euler_xyz_deg(R)
        panels.append(Panel(model.taxonomy[s], edges,
                            {"translation": [float(v) for v in trans],
                             "rotation_euler_deg": [float(v) for v in euler]}))
    pattern = Pattern(panels, [], {"source": "neuraltailor_predict",
                                   "checkpoint_presence_threshold": presence_threshold})
    pattern, report = postprocess(pattern, snap_tol=snap_tol)
    return pattern, report


def predict_file(cloud_path, checkpoint, device="cpu", **kw):
    model, _ck = load_model(checkpoint, device)
    pts, nrm = load_point_cloud(cloud_path)
    return predict_from_points(model, pts, nrm, device=device, **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Module 4: point cloud -> canonical pattern")
    ap.add_argument("cloud", help="point cloud .npz/.npy/.ply")
    ap.add_argument("--checkpoint", required=True, help="trained NeuralTailorNet .pth")
    ap.add_argument("--out", default=None, help="output canonical JSON (default stdout)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--presence-threshold", type=float, default=PRESENCE_THRESHOLD)
    args = ap.parse_args(argv)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    pattern, report = predict_file(
        args.cloud, args.checkpoint, device=device,
        presence_threshold=args.presence_threshold)
    text = json.dumps(pattern.to_dict(), indent=1)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}: {len(pattern.panels)} panels, "
              f"valid={report['validation']['valid']}")
    else:
        print(text)
    return pattern


if __name__ == "__main__":
    main()
