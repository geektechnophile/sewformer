"""Synthetic dataset & simulation bridge (SewFactory style).

Generates structured train/eval datasets pairing:

* canonical pattern JSON (+ Sewformer-spec twin for Module 3 training),
* flat 3D panel meshes (placement applied) and garment point clouds,
* rendered "photo" images (front view of the placed garment rendered with
  matplotlib — a stand-in visual bridge until Maya/Qualoth simulation is
  available; clearly labelled in the manifest),
* body measurement parameters (SMPL-shape-like betas + measurements),
* fabric/texture metadata, camera pose, and a stitch map.

No Maya is required. Splits are stored as structured manifests
(``manifest.jsonl`` + ``split.json``) with the exact fields downstream
trainers need: image path, 3D mesh/point-cloud path, pattern JSON,
stitch map, camera parameters.
"""
import argparse
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np

from ..generator.templates import (CATEGORIES, load_sewfatory_template,
                                   make_pattern, randomize_jitter)
from ..generator.templates import SEWFACTORY_TEMPLATES as _SF_TEMPLATES
from ..schema import geometry as geo
from ..schema.canonical import Pattern

FABRICS = ["cotton", "denim", "silk", "linen", "polyester", "wool", "velvet", "chiffon"]
COLORS = ["#c0392b", "#2980b9", "#27ae60", "#8e44ad", "#d35400", "#16a085",
          "#2c3e50", "#7f8c8d", "#f39c12", "#b03a2e", "#145a32", "#1a5276"]


def _triangulate_fan(points2d):
    n = len(points2d)
    if n < 3:
        return np.zeros((0, 3), dtype=int)
    # ear-clipping fan over the (convexity-agnostic) vertex ring: use scipy
    # Delaunay on the outline's interior-sampled hull for robustness.
    try:
        from scipy.spatial import Delaunay
        tri = Delaunay(points2d)
        return tri.simplices
    except Exception:
        return np.array([[0, i, i + 1] for i in range(1, n - 1)], dtype=int)


def panel_mesh(panel, outline_segments=10):
    """Flat panel mesh: outline points triangulated in 2D then placed in 3D."""
    ol = panel.outline(outline_segments)
    if len(ol) < 3:
        return ol, np.zeros((0, 3), dtype=int)
    tris = _triangulate_fan(ol)
    verts3d = geo.place_points(ol, panel.placement)
    return verts3d, tris


def pattern_meshes(pattern, outline_segments=10):
    meshes = {}
    all_v = []
    all_f = []
    base = 0
    for panel in pattern.panels:
        v, f = panel_mesh(panel, outline_segments)
        meshes[panel.id] = (v, f)
        if len(v):
            all_v.append(v)
            if len(f):
                all_f.append(f + base)
            base += len(v)
    verts = np.vstack(all_v) if all_v else np.zeros((0, 3))
    faces = np.vstack(all_f) if all_f else np.zeros((0, 3), dtype=int)
    return verts, faces, meshes


def write_obj(path, verts, faces, vertex_colors=None):
    lines = []
    for i, v in enumerate(verts):
        line = f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}"
        if vertex_colors is not None:
            c = vertex_colors[i]
            line += f" {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}"
        lines.append(line)
    for f in faces:
        lines.append("f " + " ".join(str(int(x) + 1) for x in f))
    Path(path).write_text("\n".join(lines) + "\n")


def sample_point_cloud(pattern, n_points=4096, rng=None, noise=0.15):
    """Sample points on the flat placed panels (area-weighted), with
    per-panel labels and normals approximated by the placement rotation."""
    rng = rng or np.random.default_rng(0)
    chunks = []  # (panel_id, pts2d, normal3d, total_area)
    for panel in pattern.panels:
        ol = panel.outline(segments=12)
        if len(ol) < 3:
            continue
        tri = _triangulate_fan(ol)
        if len(tri) == 0:
            continue
        R = geo.euler_xyz_to_R(panel.placement.get("rotation_euler_deg", [0, 0, 0]))
        nrm = R @ np.array([0.0, 0.0, 1.0])
        a = ol[tri[:, 0]]; b = ol[tri[:, 1]]; c = ol[tri[:, 2]]
        areas = 0.5 * np.abs(np.cross(b - a, c - a))
        total = float(areas.sum())
        if total <= 0:
            continue
        chunks.append((panel, a, b, c, areas, total, nrm))
    if not chunks:
        return np.zeros((0, 3)), [], np.zeros((0, 3))
    grand = sum(ch[5] for ch in chunks)
    pts_list, labels, nrm_list = [], [], []
    for panel, a, b, c, areas, total, nrm in chunks:
        want = max(8, int(round(n_points * total / grand)))
        idx = rng.choice(len(a), size=want, p=areas / total)
        r1 = rng.random(want); r2 = rng.random(want)
        sq = np.sqrt(r1)
        bary = np.stack([1 - sq, sq * (1 - r2), sq * r2], axis=1)
        pts2d = (bary[:, 0:1] * a[idx] + bary[:, 1:2] * b[idx] + bary[:, 2:3] * c[idx])
        pts_list.append(geo.place_points(pts2d, panel.placement))
        labels.extend([panel.id] * want)
        nrm_list.append(np.tile(nrm, (want, 1)))
    pts = np.vstack(pts_list)
    nrm_all = np.vstack(nrm_list)
    if len(pts) > n_points:
        sel = rng.choice(len(pts), size=n_points, replace=False)
        sel.sort()
        pts, nrm_all = pts[sel], nrm_all[sel]
        labels = [labels[i] for i in sel]
    if noise:
        pts = pts + rng.normal(0, noise, pts.shape)
    return pts, labels, nrm_all


def write_ply(path, points, colors=None):
    n = len(points)
    lines = ["ply", "format ascii 1.0", f"element vertex {n}",
             "property float x", "property float y", "property float z"]
    if colors is not None:
        lines += ["property uchar red", "property uchar green", "property uchar blue"]
    lines += ["end_header"]
    for i, p in enumerate(points):
        line = f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}"
        if colors is not None:
            c = colors[i]
            line += f" {int(np.clip(c[0], 0, 1) * 255)} {int(np.clip(c[1], 0, 1) * 255)} {int(np.clip(c[2], 0, 1) * 255)}"
        lines.append(line)
    Path(path).write_text("\n".join(lines) + "\n")


def render_image(pattern, camera, size=512, fabric_color="#7a4a2b"):
    """Matplotlib render of placed panels from the camera pose (the 'photo'
    for Module 3 training pairs). Vertices are rotated by the camera
    azimuth/elevation about the look-at point and projected
    orthographically; triangles are painter-sorted by depth."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    verts, faces, _meshes = pattern_meshes(pattern, outline_segments=14)
    fig, ax = plt.subplots(figsize=(size / 100.0, size / 100.0), dpi=100)
    bg = camera.get("background", "#20242a")
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    if len(verts) == 0 or len(faces) == 0:
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.0,
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        return buf.getvalue()

    look = np.array(camera.get("look_at", [0.0, 55.0, 0.0]), dtype=np.float64)
    az = np.deg2rad(float(camera.get("azimuth_deg", 0.0)))
    el = np.deg2rad(float(camera.get("elevation_deg", 0.0)))
    # camera-space transform: rotate world by -azimuth around Y, -el around X
    cy_, sy_ = np.cos(-az), np.sin(-az)
    Ry = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
    cx_, sx_ = np.cos(-el), np.sin(-el)
    Rx = np.array([[1, 0, 0], [0, cx_, -sx_], [0, sx_, cx_]])
    R = Rx @ Ry
    cam = (verts - look) @ R.T  # view coords: (right, up, depth)
    depth = cam[:, 2]
    order = np.argsort(cam[faces].mean(axis=1)[:, 2])
    if fabric_color.startswith("#") and len(fabric_color) == 7:
        base = np.array([int(fabric_color[i:i + 2], 16) / 255.0 for i in (1, 3, 5)])
    else:
        base = np.array([0.5, 0.3, 0.2])
    for fi in order:
        tri = cam[faces[fi]]
        shade = 0.75 + 0.25 * float(np.clip(depth[faces[fi]].mean() / 200.0 + 0.5, 0, 1))
        col = tuple(np.clip(base * shade, 0, 1))
        ax.add_patch(MplPolygon(tri[:, :2], closed=True, facecolor=col,
                                edgecolor="none", alpha=0.95))
    for panel in pattern.panels:
        placed = geo.place_points(panel.outline(14), panel.placement)
        if len(placed):
            ol_cam = (placed - look) @ R.T
            ax.plot(np.append(ol_cam[:, 0], ol_cam[0, 0]),
                    np.append(ol_cam[:, 1], ol_cam[0, 1]), color="black", lw=0.5)
    span_x = max(cam[:, 0].max() - cam[:, 0].min(), 10.0)
    span_y = max(cam[:, 1].max() - cam[:, 1].min(), 10.0)
    span = max(span_x, span_y) * 1.15
    cx_v, cy_v = cam[:, 0].mean(), cam[:, 1].mean()
    ax.set_xlim(cx_v - span / 2, cx_v + span / 2)
    ax.set_ylim(cy_v - span / 2, cy_v + span / 2)
    ax.set_aspect("equal")
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.0,
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def sample_body_measurements(rng):
    """SMPL-shape-like parameters: 10 betas + anthropometric measurements (cm)."""
    betas = (rng.normal(0, 0.8, 10)).tolist()
    height = float(rng.uniform(155, 190))
    return {
        "betas": [round(float(b), 4) for b in betas],
        "height_cm": round(height, 2),
        "chest_cm": round(float(rng.uniform(82, 108)), 2),
        "waist_cm": round(float(rng.uniform(64, 92)), 2),
        "hip_cm": round(float(rng.uniform(86, 112)), 2),
        "shoulder_width_cm": round(float(rng.uniform(38, 48)), 2),
        "arm_length_cm": round(float(rng.uniform(55, 68)), 2),
        "leg_length_cm": round(float(rng.uniform(75, 95)), 2),
        "smpl_model": "synthetic-shape-parameters (no weights required)",
    }


def sample_camera(rng):
    az = float(rng.uniform(-35, 35))
    el = float(rng.uniform(-10, 25))
    dist = float(rng.uniform(110, 170))
    azr, elr = np.deg2rad(az), np.deg2rad(el)
    pos = [float(dist * np.cos(elr) * np.sin(azr)),
           float(55 + dist * np.sin(elr)),
           float(dist * np.cos(elr) * np.cos(azr))]
    return {"position": pos, "azimuth_deg": round(az, 2), "elevation_deg": round(el, 2),
            "distance_cm": round(dist, 2), "fov_deg": 45.0,
            "look_at": [0.0, 55.0, 0.0], "background": "#20242a"}


def _safe_id(s):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(s))


def generate_sample(rng, categories=CATEGORIES, use_sewfatory=0.3, root=None):
    """Generate one synthetic sample dict (pattern + metadata + assets in
    memory). If `root` is provided, assets are written under it and the
    manifest entry points at file paths; otherwise only metadata is kept."""
    cat = str(rng.choice(list(categories)))
    if rng.random() < use_sewfatory and _SF_TEMPLATES:
        tname = str(rng.choice(list(_SF_TEMPLATES.keys())))
        try:
            pattern = load_sewfatory_template(tname)
            if rng.random() < 0.6:
                pattern = randomize_jitter(pattern, rng, amount=float(rng.uniform(0.05, 0.2)))
            source = f"sewfatory_template:{tname}"
        except Exception:
            pattern = make_pattern(cat, rng=rng)
            source = "parametric"
    else:
        pattern = make_pattern(cat, rng=rng)
        source = "parametric"
    seam_allowance = float(rng.uniform(0.0, 1.5)) if rng.random() < 0.5 else 0.0
    body = sample_body_measurements(rng)
    fabric = {"type": str(rng.choice(FABRICS)),
              "color_hex": str(rng.choice(COLORS)),
              "texture_noise": round(float(rng.uniform(0.05, 0.4)), 3),
              "thickness_mm": round(float(rng.uniform(0.3, 1.8)), 3),
              "roughness": round(float(rng.uniform(0.5, 1.0)), 3)}
    camera = sample_camera(rng)
    validation = pattern.validate()
    entry = {
        "id": f"{cat}_{hashlib.md5(str(rng.random()).encode()).hexdigest()[:8]}",
        "category": cat,
        "source": source,
        "pattern_json": None,
        "pattern_sewformer_json": None,
        "image": None,
        "mesh_obj": None,
        "pointcloud_ply": None,
        "pointcloud_npz": None,
        "stitch_map": [{"a": s.to_dict()["a"], "b": s.to_dict()["b"]} for s in pattern.stitches],
        "body": body,
        "fabric": fabric,
        "camera": camera,
        "validation": {"valid": validation["valid"],
                       "max_gap_cm": max((v["max_gap"] for v in validation["panels"].values()), default=0.0),
                       "seam_max_err_cm": validation["seams"]["max_err"]},
        "render_note": ("front-view matplotlib render of placed flat panels; "
                        "NOT a cloth simulation (no Maya/Qualoth in this environment)"),
    }
    assets = {}
    if root is not None:
        root = Path(root)
        sid = _safe_id(entry["id"])
        pdir = root / "patterns"
        idir = root / "images"
        mdir = root / "meshes"
        cdir = root / "pointclouds"
        for d in (pdir, idir, mdir, cdir):
            d.mkdir(parents=True, exist_ok=True)
        entry["pattern_json"] = str(pdir / f"{sid}.json")
        entry["pattern_sewformer_json"] = str(pdir / f"{sid}.sewformer.json")
        entry["image"] = str(idir / f"{sid}.png")
        entry["mesh_obj"] = str(mdir / f"{sid}.obj")
        entry["pointcloud_ply"] = str(cdir / f"{sid}.ply")
        entry["pointcloud_npz"] = str(cdir / f"{sid}.npz")
        assets = {"pattern": pattern, "dir": root, "id": sid,
                  "fabric_color": fabric["color_hex"], "camera": camera}
    return entry, pattern, assets


def write_sample_assets(entry, pattern, assets, rng, n_points=4096):
    root = Path(assets["dir"])
    sid = assets["id"]
    # pattern JSONs
    Path(entry["pattern_json"]).write_text(json.dumps(pattern.to_dict(), indent=1))
    Path(entry["pattern_sewformer_json"]).write_text(
        json.dumps(pattern.to_sewformer_spec(), indent=1))
    # image
    img = render_image(pattern, assets["camera"], fabric_color=assets["fabric_color"])
    Path(entry["image"]).write_bytes(img)
    # mesh OBJ (flat placed panels, vertex-colored by fabric)
    verts, faces, _ = pattern_meshes(pattern)
    hexcol = assets["fabric_color"].lstrip("#")
    rgb = tuple(int(hexcol[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    vcol = np.tile(np.array(rgb), (len(verts), 1))
    write_obj(entry["mesh_obj"], verts, faces, vertex_colors=vcol)
    # point cloud (PLY + NPZ with labels/normals)
    pts, labels, normals = sample_point_cloud(pattern, n_points=n_points, rng=rng)
    pc_colors = np.tile(np.array(rgb), (len(pts), 1)) if len(pts) else None
    write_ply(entry["pointcloud_ply"], pts, colors=pc_colors)
    np.savez_compressed(entry["pointcloud_npz"], points=pts, normals=normals,
                        labels=np.array(labels), panel_ids=np.array(pattern.panel_ids()))
    return entry


def build_dataset(out_dir, n_samples=100, seed=0, categories=None, use_sewfatory=0.3,
                  n_points=4096, train_frac=0.8, val_frac=0.1, render=True):
    """Generate a structured dataset under out_dir with manifest + splits."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    categories = categories or list(CATEGORIES)
    entries = []
    for i in range(n_samples):
        entry, pattern, assets = generate_sample(
            rng, categories=categories, use_sewfatory=use_sewfatory, root=out_dir)
        if render:
            write_sample_assets(entry, pattern, assets, rng, n_points=n_points)
        entries.append(entry)
        if (i + 1) % 20 == 0:
            print(f"  generated {i + 1}/{n_samples}")
    rng.shuffle(entries)
    n_train = int(round(n_samples * train_frac))
    n_val = int(round(n_samples * val_frac))
    splits = {"train": [e["id"] for e in entries[:n_train]],
              "val": [e["id"] for e in entries[n_train:n_train + n_val]],
              "test": [e["id"] for e in entries[n_train + n_val:]]}
    (out_dir / "split.json").write_text(json.dumps(splits, indent=1))
    with open(out_dir / "manifest.jsonl", "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    meta = {"n_samples": n_samples, "seed": seed, "categories": categories,
            "use_sewfatory_templates": use_sewfatory, "n_points": n_points,
            "splits": {k: len(v) for k, v in splits.items()},
            "rendered": bool(render),
            "note": ("Images are matplotlib renders of flat placed panels "
                     "(no cloth simulation); point clouds are sampled from the "
                     "same flat panels. Use SewFactory+Maya for draped data.")}
    (out_dir / "dataset_info.json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate synthetic garment dataset (Module 2)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--n", type=int, default=100, help="number of samples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--categories", default=None,
                    help="comma-separated subset of top,skirt,dress,pants,sleeve,collar")
    ap.add_argument("--sewfatory-frac", type=float, default=0.3)
    ap.add_argument("--points", type=int, default=4096, help="point-cloud size")
    ap.add_argument("--no-render", action="store_true",
                    help="skip image/mesh/point-cloud rendering (manifest + patterns only)")
    args = ap.parse_args(argv)
    cats = [c.strip() for c in args.categories.split(",")] if args.categories else None
    meta = build_dataset(args.out, n_samples=args.n, seed=args.seed, categories=cats,
                         use_sewfatory=args.sewfatory_frac, n_points=args.points,
                         render=not args.no_render)
    print(json.dumps(meta, indent=1))
    return meta


if __name__ == "__main__":
    main()
