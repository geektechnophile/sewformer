"""Mesh building, 2D pattern layout/export and procedural textures.

Everything here is pure NumPy/Pillow/matplotlib (CPU only, no extra VRAM):
the heavy lifting (pattern prediction) stays in the model; these helpers
turn a predicted pattern *specification* into inspectable/exportable assets.

Specification format (as produced by pattern serialization)::

    {"pattern": {"panels": {name: {"translation": [x, y, z],          # cm, 3D
                                    "rotation": [rx, ry, rz],          # deg, Maya XYZ Euler
                                    "vertices": [[x, y], ...],         # cm, panel-local 2D
                                    "edges": [{"endpoints": [i, j],
                                               "curvature": [cx, cy]}  # optional, relative coords
                                              ...]}},
                 "stitches": [[{"panel": n, "edge": i}, {...}], ...],
                 "panel_order": [...]},
     "properties": {...}}

Edge curvature is a quadratic-Bezier control point in *relative* (edge
frame) coordinates, following the repository convention
(pattern.core.BasicPattern._control_to_abs_coord):
    abs_ctrl = start + cs[0] * (end - start) + cs[1] * perp(end - start)
with perp(e) = [-e.y, e.x].

3D placement follows pattern.core._point_in_3D:  p3d = R @ [x, y, 0] + t
with R = euler_xyz_to_R(rotation) (pattern.rotation: Rz @ Ry @ Rx, degrees).

IMPORTANT (honesty note): meshes built here are the predicted *flat panels
placed in 3D* according to their predicted rotations/translations. The
repository contains no cloth simulator (dataset draping was done in
Maya/Qualoth), so garments are NOT draped/simulated onto a body.
"""
import base64
import io
import json
import struct
import zipfile

import numpy as np
from PIL import Image, ImageDraw


# ---------------------------------------------------------------- rotations
def euler_xyz_to_R(euler_deg):
    """Maya intrinsic-XYZ Euler angles (degrees) -> 3x3 rotation matrix.

    Matches SewFactory/packages/pattern/rotation.euler_xyz_to_R:
    R = Rz(rz) @ Ry(ry) @ Rx(rx)."""
    rx, ry, rz = [np.deg2rad(float(v)) for v in euler_deg]
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


# ------------------------------------------------------------------- curves
def control_point_abs(start, end, control_scale):
    """Relative->absolute Bezier control point (repo convention)."""
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    edge = end - start
    perp = np.array([-edge[1], edge[0]])
    return start + float(control_scale[0]) * edge + float(control_scale[1]) * perp


def sample_edge(p0, p1, curvature=None, segments=12):
    """Sample one panel edge (quadratic Bezier if curvature given).

    Returns an (M, 2) array including both endpoints."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    if curvature is None:
        return np.array([p0, p1])
    c = control_point_abs(p0, p1, curvature)
    t = np.linspace(0.0, 1.0, int(segments) + 1)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1


def edge_midpoint(p0, p1, curvature=None):
    """Point at t=0.5 along the edge (used for stitch connector lines)."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    if curvature is None:
        return 0.5 * (p0 + p1)
    c = control_point_abs(p0, p1, curvature)
    return 0.25 * p0 + 0.5 * c + 0.25 * p1


def panel_outline(panel, segments=12):
    """Ordered, closed outline points (N, 2) of a panel (last != first).

    Walks the panel's edges in order (serialization assumes they form a
    closed loop) and samples each Bezier edge."""
    verts = np.asarray(panel["vertices"], dtype=np.float64)
    pts = []
    for edge in panel.get("edges", []):
        i, j = edge["endpoints"]
        sampled = sample_edge(verts[i], verts[j], edge.get("curvature"), segments)
        pts.extend(sampled[:-1])  # drop end point; next edge re-adds it as start
    if not pts:  # degenerate panel without edges: fall back to raw vertices
        return verts.copy()
    return np.array(pts)


def panel_edges_info(panel):
    """Per-edge info in panel-local coords: endpoints + midpoint (t=0.5)."""
    verts = np.asarray(panel["vertices"], dtype=np.float64)
    out = []
    for edge in panel.get("edges", []):
        i, j = edge["endpoints"]
        out.append({
            "index": len(out),
            "from": verts[i].tolist(),
            "to": verts[j].tolist(),
            "mid": edge_midpoint(verts[i], verts[j], edge.get("curvature")).tolist(),
            "curved": "curvature" in edge,
        })
    return out


# ------------------------------------------------------------------- layout
def layout_panels(specification, offsets=None, hidden=None, gap=5.0):
    """Shelf-pack panels into rows (deterministic) for 2D display/export.

    offsets: {panel_name: [dx, dy]} extra translation in cm (user edits).
    hidden:  panel names to exclude.
    Returns {"width", "height", "gap", "panels": {name: {"offset", "bbox",
    "points", "edges"}}, "stitches": [...]} with all coordinates in cm,
    y-up, panel points already translated into layout space.
    """
    offsets = offsets or {}
    hidden = set(hidden or [])
    panels = (specification or {}).get("pattern", {}).get("panels", {}) or {}

    items = []
    total_area = 0.0
    max_w = 0.0
    for name, panel in panels.items():
        if name in hidden:
            continue
        outline = panel_outline(panel, segments=12)
        if len(outline) == 0:
            continue
        mn = outline.min(axis=0)
        mx = outline.max(axis=0)
        size = mx - mn
        items.append({"name": name, "panel": panel, "outline": outline,
                      "min": mn, "max": mx, "size": size})
        total_area += float(size[0] * size[1])
        max_w = max(max_w, float(size[0]))

    items.sort(key=lambda it: (-it["size"][1], it["name"]))
    target_w = max(max_w, float(np.sqrt(total_area) * 1.35)) if items else 0.0

    placed = {}
    x = y = 0.0
    row_h = 0.0
    for it in items:
        w, h = float(it["size"][0]), float(it["size"][1])
        if x > 0 and x + w > target_w:
            x = 0.0
            y += row_h + gap
            row_h = 0.0
        off = np.array([x - it["min"][0], y - it["min"][1]])
        user_off = np.asarray(offsets.get(it["name"], [0.0, 0.0]), dtype=np.float64)
        off = off + user_off
        pts = it["outline"] + off
        edges = []
        for e in panel_edges_info(it["panel"]):
            e2 = dict(e)
            e2["from"] = (np.asarray(e["from"]) + off).tolist()
            e2["to"] = (np.asarray(e["to"]) + off).tolist()
            e2["mid"] = (np.asarray(e["mid"]) + off).tolist()
            edges.append(e2)
        placed[it["name"]] = {
            "offset": off.tolist(),
            "bbox": [float(pts[:, 0].min()), float(pts[:, 1].min()),
                     float(pts[:, 0].max()), float(pts[:, 1].max())],
            "points": [[round(float(a), 4), round(float(b), 4)] for a, b in pts],
            "edges": edges,
        }
        x += w + gap
        row_h = max(row_h, h)

    width = max([p["bbox"][2] for p in placed.values()], default=0.0)
    height = max([p["bbox"][3] for p in placed.values()], default=0.0)

    stitches = []
    for pair in (specification or {}).get("pattern", {}).get("stitches", []) or []:
        entry = []
        ok = True
        for ref in pair:
            pname, eidx = ref.get("panel"), ref.get("edge")
            if pname not in placed or not (0 <= int(eidx) < len(placed[pname]["edges"])):
                ok = False
                break
            entry.append({"panel": pname, "edge": int(eidx),
                          "mid": placed[pname]["edges"][int(eidx)]["mid"]})
        if ok and len(entry) == 2:
            stitches.append(entry)

    return {"width": float(width), "height": float(height), "gap": float(gap),
            "panels": placed, "stitches": stitches}


def layout_to_json(specification, offsets=None, hidden=None, gap=5.0):
    """JSON-serialisable layout for the 2D canvas (panel order preserved)."""
    lay = layout_panels(specification, offsets=offsets, hidden=hidden, gap=gap)
    order = (specification or {}).get("pattern", {}).get("panel_order") or list(lay["panels"].keys())
    panels_out = []
    for name in order:
        if name in lay["panels"]:
            panels_out.append({"name": name, **lay["panels"][name]})
    for name, p in lay["panels"].items():
        if name not in order:
            panels_out.append({"name": name, **p})
    return {"width": lay["width"], "height": lay["height"], "gap": lay["gap"],
            "panels": panels_out, "stitches": lay["stitches"]}


# --------------------------------------------------------------------- mesh
def build_mesh(specification, scale=None, curve_segments=8):
    """Build a triangulated 3D mesh from predicted flat panels.

    Each panel outline (Bezier-sampled) is fan-triangulated around its
    centroid; vertices are placed in 3D with the panel's predicted
    rotation/translation. UVs come from panel-local 2D coordinates
    (bbox-normalised), so textures map naturally onto panels.

    scale: optional [sx, sy, sz] applied to 3D positions (preview transform).

    Returns {"positions", "normals", "uvs", "indices", "panel_ranges",
             "stats"} with plain lists (JSON-ready) for positions/uvs and
    numpy-friendly lists for indices.
    """
    panels = (specification or {}).get("pattern", {}).get("panels", {}) or {}
    order = (specification or {}).get("pattern", {}).get("panel_order") or list(panels.keys())
    scale = np.asarray(scale, dtype=np.float64) if scale is not None else np.ones(3)

    positions, uvs, indices = [], [], []
    panel_ranges = {}
    vert_offset = 0
    for name in order:
        panel = panels.get(name)
        if panel is None:
            continue
        outline = panel_outline(panel, segments=curve_segments)
        if len(outline) < 3:
            continue
        R = euler_xyz_to_R(panel.get("rotation", [0, 0, 0]))
        t = np.asarray(panel.get("translation", [0, 0, 0]), dtype=np.float64)

        mn, mx = outline.min(axis=0), outline.max(axis=0)
        span = np.maximum(mx - mn, 1e-6)
        centroid = outline.mean(axis=0)
        ring = np.vstack([centroid[None, :], outline])  # index 0 = centroid

        def to3d(p2):
            p3 = np.concatenate([p2, [0.0]])
            return (R @ p3 + t) * scale

        ring3d = np.array([to3d(p) for p in ring])
        ring_uv = (ring - mn) / span

        start_vert = vert_offset
        start_idx = len(indices)
        positions.extend(ring3d.tolist())
        uvs.extend(ring_uv.tolist())
        n = len(outline)
        for i in range(n):
            a, b, c = 0, 1 + i, 1 + (i + 1) % n
            indices.extend([a + vert_offset, b + vert_offset, c + vert_offset])
        panel_ranges[name] = {
            "vertex_start": start_vert, "vertex_count": int(n + 1),
            "index_start": start_idx, "index_count": int(len(indices) - start_idx),
        }
        vert_offset += n + 1

    pos = np.array(positions, dtype=np.float64).reshape(-1, 3)
    idx = np.array(indices, dtype=np.int64).reshape(-1, 3)
    normals = _vertex_normals(pos, idx) if len(pos) else np.zeros((0, 3))
    bounds_min = pos.min(axis=0).tolist() if len(pos) else [0.0, 0.0, 0.0]
    bounds_max = pos.max(axis=0).tolist() if len(pos) else [0.0, 0.0, 0.0]
    stats = {
        "vertices": int(len(pos)),
        "faces": int(len(idx)),
        "panels": int(len(panel_ranges)),
        "bounds_min": [round(float(v), 3) for v in bounds_min],
        "bounds_max": [round(float(v), 3) for v in bounds_max],
        "size": [round(float(bounds_max[i] - bounds_min[i]), 3) for i in range(3)],
        "units": "cm (as predicted; garment-model space)",
    }
    return {
        "positions": [[round(float(v), 5) for v in p] for p in pos.tolist()],
        "normals": [[round(float(v), 5) for v in p] for p in normals.tolist()],
        "uvs": [[round(float(v), 5) for v in p] for p in np.array(uvs, dtype=np.float64).reshape(-1, 2).tolist()],
        "indices": [int(v) for v in idx.reshape(-1).tolist()],
        "panel_ranges": panel_ranges,
        "stats": stats,
    }


def _vertex_normals(pos, faces):
    if len(faces) == 0:
        return np.zeros_like(pos)
    tris = pos[faces]  # (F,3,3)
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    vn = np.zeros_like(pos)
    for corner in range(3):
        np.add.at(vn, faces[:, corner], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    ln[ln == 0] = 1.0
    return vn / ln


def mesh_stats(mesh):
    return mesh.get("stats", {})


# ------------------------------------------------------------------ writers
def mesh_to_obj(mesh, texture_filename=None):
    """Wavefront OBJ text (groups per panel; optional MTL texture ref)."""
    lines = ["# Sewformer predicted panels placed in 3D (flat panels, no cloth draping)"]
    if texture_filename:
        lines.append("mtllib sewformer.mtl")
    pos, uv, nrm = mesh["positions"], mesh["uvs"], mesh["normals"]
    for p in pos:
        lines.append(f"v {p[0]} {p[1]} {p[2]}")
    for u in uv:
        lines.append(f"vt {u[0]} {u[1]}")
    for n in nrm:
        lines.append(f"vn {n[0]} {n[1]} {n[2]}")
    idx = mesh["indices"]
    ranges = sorted(mesh["panel_ranges"].items(), key=lambda kv: kv[1]["index_start"])
    if ranges:
        spans = []
        for pi, (name, r) in enumerate(ranges):
            end = ranges[pi + 1][1]["index_start"] if pi + 1 < len(ranges) else len(idx)
            spans.append((name, r["index_start"], end))
    else:
        spans = [("garment", 0, len(idx))]
    for name, s, e in spans:
        lines.append(f"o {name}")
        if texture_filename:
            lines.append("usemtl fabric")
        for k in range(s, e, 3):
            a, b, c = idx[k] + 1, idx[k + 1] + 1, idx[k + 2] + 1
            lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
    return "\n".join(lines) + "\n"


def mesh_mtl(texture_filename="texture.png"):
    return ("# Sewformer material\n"
            "newmtl fabric\n"
            "Ka 1.000 1.000 1.000\n"
            "Kd 1.000 1.000 1.000\n"
            "Ks 0.000 0.000 0.000\n"
            f"map_Kd {texture_filename}\n")


def mesh_to_ply(mesh, vertex_colors=None):
    """ASCII PLY (normals always; vertex colors when provided)."""
    pos, nrm, idx = mesh["positions"], mesh["normals"], mesh["indices"]
    has_col = vertex_colors is not None and len(vertex_colors) == len(pos)
    head = ["ply", "format ascii 1.0",
            f"element vertex {len(pos)}",
            "property float x", "property float y", "property float z",
            "property float nx", "property float ny", "property float nz"]
    if has_col:
        head += ["property uchar red", "property uchar green", "property uchar blue"]
    faces = [idx[i:i + 3] for i in range(0, len(idx), 3)]
    head += [f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header"]
    lines = list(head)
    for i, p in enumerate(pos):
        row = f"{p[0]} {p[1]} {p[2]} {nrm[i][0]} {nrm[i][1]} {nrm[i][2]}"
        if has_col:
            c = vertex_colors[i]
            row += f" {int(c[0])} {int(c[1])} {int(c[2])}"
        lines.append(row)
    for f in faces:
        lines.append(f"3 {f[0]} {f[1]} {f[2]}")
    return "\n".join(lines) + "\n"


def mesh_to_glb(mesh, texture_png=None):
    """Binary glTF 2.0 with POSITION/NORMAL/TEXCOORD_0 (PNG texture embedded)."""
    pos = np.asarray(mesh["positions"], dtype=np.float32).reshape(-1, 3)
    nrm = np.asarray(mesh["normals"], dtype=np.float32).reshape(-1, 3)
    uv = np.asarray(mesh["uvs"], dtype=np.float32).reshape(-1, 2)
    idx = np.asarray(mesh["indices"], dtype=np.uint32).reshape(-1)

    bin_parts, views, accessors = [], [], []

    def add_view(data, target):
        pad = (-len(data)) % 4
        if pad:
            data = data + b"\x00" * pad
        off = sum(len(p) for p in bin_parts)
        bin_parts.append(data)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data), "target": target})
        return len(views) - 1

    def add_accessor(view, ctype, count, atype, amin=None, amax=None):
        acc = {"bufferView": view, "componentType": ctype, "count": int(count), "type": atype}
        if amin is not None:
            acc["min"] = amin
            acc["max"] = amax
        accessors.append(acc)
        return len(accessors) - 1

    v_pos = add_view(pos.tobytes(), 34962)
    a_pos = add_accessor(v_pos, 5126, len(pos), "VEC3",
                         [float(v) for v in pos.min(axis=0)] if len(pos) else [0, 0, 0],
                         [float(v) for v in pos.max(axis=0)] if len(pos) else [0, 0, 0])

    v_nrm = add_view(nrm.tobytes(), 34962)
    a_nrm = add_accessor(v_nrm, 5126, len(nrm), "VEC3")

    v_uv = add_view(uv.tobytes(), 34962)
    a_uv = add_accessor(v_uv, 5126, len(uv), "VEC2")

    v_idx = add_view(idx.tobytes(), 34963)
    a_idx = add_accessor(v_idx, 5125, len(idx), "SCALAR")

    gltf = {
        "asset": {"version": "2.0", "generator": "Sewformer mesh_tools"},
        "scene": 0,
        "scenes": [{"nodes": [0], "name": "SewformerGarment"}],
        "nodes": [{"mesh": 0, "name": "predicted_panels_3d"}],
        "meshes": [{"name": "garment", "primitives": [{
            "attributes": {"POSITION": a_pos, "NORMAL": a_nrm, "TEXCOORD_0": a_uv},
            "indices": a_idx, "material": 0}]}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": 0}],  # filled below
    }
    material = {"name": "fabric", "pbrMetallicRoughness": {"roughnessFactor": 0.9, "metallicFactor": 0.0},
                "doubleSided": True}
    if texture_png:
        v_img = add_view(texture_png, None)
        views[v_img].pop("target", None)
        gltf["images"] = [{"mimeType": "image/png", "bufferView": v_img, "name": "fabric_texture"}]
        gltf["textures"] = [{"source": 0, "sampler": 0}]
        gltf["samplers"] = [{"wrapS": 10497, "wrapT": 10497, "magFilter": 9729, "minFilter": 9987}]
        material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    gltf["materials"] = [material]

    bin_data = b"".join(bin_parts)
    gltf["buffers"][0]["byteLength"] = len(bin_data)
    json_data = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_data += b" " * ((-len(json_data)) % 4)
    bin_data += b"\x00" * ((-len(bin_data)) % 4)
    total = 12 + 8 + len(json_data) + 8 + len(bin_data)
    out = struct.pack("<4sII", b"glTF", 2, total)
    out += struct.pack("<I4s", len(json_data), b"JSON") + json_data
    out += struct.pack("<I4s", len(bin_data), b"BIN\x00") + bin_data
    return out


def mesh_zip_bundle(mesh, texture_png=None, texture_filename="texture.png"):
    """ZIP with garment.obj (+ garment.mtl + texture.png when textured)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("garment.obj", mesh_to_obj(mesh, texture_filename if texture_png else None))
        if texture_png:
            z.writestr("garment.mtl", mesh_mtl(texture_filename))
            z.writestr(texture_filename, texture_png)
    return buf.getvalue()


# ----------------------------------------------------------------- textures
def _hex_to_rgb(h, default=(120, 140, 170)):
    try:
        h = str(h).lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return default


def make_texture(kind="solid", color="#4477aa", color2="#dddddd", scale=4,
                 size=512, image_bytes=None):
    """Generate a tileable-ish fabric texture PNG (procedural or uploaded).

    kinds: solid | checker | stripes | dots | custom (image_bytes required).
    scale: pattern repeats across the texture (UV space 0..1 per panel).
    """
    kind = (kind or "solid").lower()
    scale = max(1, min(int(scale or 4), 64))
    c1 = _hex_to_rgb(color)
    c2 = _hex_to_rgb(color2, (221, 221, 221))
    if kind == "custom":
        if not image_bytes:
            raise ValueError("custom texture requires image data")
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        # tile the uploaded image `scale` times for a uniform repeat density
        tile = img.resize((max(1, size // scale), max(1, size // scale)))
        out = Image.new("RGB", (size, size))
        for x in range(0, size, tile.width):
            for y in range(0, size, tile.height):
                out.paste(tile, (x, y))
        img = out
    elif kind == "checker":
        img = Image.new("RGB", (size, size), c1)
        d = ImageDraw.Draw(img)
        cell = max(1, size // (2 * scale))
        for ry in range(0, size, cell):
            for rx in range(0, size, cell):
                if (rx // cell + ry // cell) % 2 == 0:
                    d.rectangle([rx, ry, rx + cell - 1, ry + cell - 1], fill=c2)
    elif kind == "stripes":
        img = Image.new("RGB", (size, size), c1)
        d = ImageDraw.Draw(img)
        band = max(1, size // (2 * scale))
        for x in range(0, size, 2 * band):
            d.rectangle([x, 0, x + band - 1, size - 1], fill=c2)
    elif kind == "dots":
        img = Image.new("RGB", (size, size), c1)
        d = ImageDraw.Draw(img)
        step = max(4, size // (4 * scale))
        r = max(1, step // 4)
        for cy in range(step // 2, size, step):
            for cx in range(step // 2, size, step):
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c2)
    else:  # solid
        img = Image.new("RGB", (size, size), c1)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def sample_texture_colors(mesh, texture_png):
    """Per-vertex RGB colors sampled from a texture PNG at vertex UVs."""
    img = Image.open(io.BytesIO(texture_png)).convert("RGB")
    w, h = img.size
    px = img.load()
    colors = []
    for u, v in mesh["uvs"]:
        # UVs are panel pattern coords (cm, can exceed 1 or go negative):
        # wrap so the texture repeats, matching the WebGL viewer's RepeatWrapping.
        x = int((float(u) % 1.0) * w) % w
        y = int(((1.0 - float(v)) % 1.0) * h) % h  # image y grows downward
        colors.append(px[x, y])
    return colors


def texture_png_from_b64(image_b64):
    if not image_b64:
        return None
    return base64.b64decode(image_b64)


# ------------------------------------------------------------------- export
def _flip_y_point(p, height):
    return [p[0], height - p[1]]


def render_svg(specification, layout):
    """Hand-written SVG (true-scale, cm units -> mm size) of the 2D layout."""
    W = max(layout["width"], 1.0)
    H = max(layout["height"], 1.0)
    panels = (specification or {}).get("pattern", {}).get("panels", {}) or {}
    parts = []
    # header: 1 unit = 1 cm; width/height in mm for true physical scale
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W * 10:.1f}mm" height="{H * 10:.1f}mm" '
                 f'viewBox="0 0 {W:.3f} {H:.3f}">')
    parts.append(f'<rect x="0" y="0" width="{W:.3f}" height="{H:.3f}" fill="white"/>')
    for name, lp in layout["panels"].items():
        panel = panels.get(name, {})
        verts = lp["edges"]  # layout-space endpoints available per edge
        if not verts:
            continue
        def F(p):
            return f"{p[0]:.3f} {H - p[1]:.3f}"
        d = [f"M {F(verts[0]['from'])}"]
        # rebuild control points in layout space from spec to draw true curves
        spec_panel = panels.get(name, {})
        sverts = np.asarray(spec_panel.get("vertices", []), dtype=np.float64)
        off = np.asarray(lp["offset"], dtype=np.float64)
        for edge in spec_panel.get("edges", []):
            i, j = edge["endpoints"]
            start = sverts[i] + off
            end = sverts[j] + off
            if "curvature" in edge:
                ctrl = control_point_abs(sverts[i], sverts[j], edge["curvature"]) + off
                d.append(f"Q {F(ctrl)} {F(end)}")
            else:
                d.append(f"L {F(end)}")
        d.append("Z")
        path = " ".join(d)
        parts.append(f'<path d="{path}" fill="rgba(255,217,194,0.55)" stroke="black" stroke-width="0.35"/>')
        tx, ty = lp["bbox"][0], H - lp["bbox"][1]
        parts.append(f'<text x="{tx:.3f}" y="{ty:.3f}" font-family="monospace" font-size="2.2" fill="#222">{name}</text>')
    for a, b in layout.get("stitches", []):
        ma, mb = a["mid"], b["mid"]
        parts.append(f'<line x1="{ma[0]:.3f}" y1="{H - ma[1]:.3f}" x2="{mb[0]:.3f}" y2="{H - mb[1]:.3f}" '
                     f'stroke="#c00" stroke-width="0.25" stroke-dasharray="1.2 0.8"/>')
    parts.append("</svg>")
    return "\n".join(parts).encode("utf-8")


def render_dxf(specification, layout):
    """Minimal ASCII DXF (R12 ENTITIES): one LWPOLYLINE layer per panel."""
    def layer_name(name):
        clean = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(name).upper())
        return clean[:31] or "PANEL"

    lines = ["0", "SECTION", "2", "ENTITIES"]
    for name, lp in layout["panels"].items():
        pts = lp["points"]
        if len(pts) < 2:
            continue
        lines += ["0", "LWPOLYLINE", "8", layer_name(name), "90", str(len(pts)), "70", "1"]
        for x, y in pts:
            lines += ["10", f"{x:.4f}", "20", f"{y:.4f}"]
    for a, b in layout.get("stitches", []):
        ma, mb = a["mid"], b["mid"]
        lines += ["0", "LINE", "8", "STITCHES",
                  "10", f"{ma[0]:.4f}", "20", f"{ma[1]:.4f}", "30", "0.0",
                  "11", f"{mb[0]:.4f}", "21", f"{mb[1]:.4f}", "31", "0.0"]
    lines += ["0", "ENDSEC", "0", "EOF"]
    return ("\n".join(lines) + "\n").encode("utf-8")


def render_matplotlib(specification, layout, fmt="png"):
    """Render the 2D layout with matplotlib -> PNG or PDF bytes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    W = max(layout["width"], 1.0)
    H = max(layout["height"], 1.0)
    fig_w = min(24.0, max(4.0, W / 10.0))
    fig_h = min(24.0, max(3.0, fig_w * H / W))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    for name, lp in layout["panels"].items():
        pts = np.asarray(lp["points"], dtype=np.float64)
        if len(pts) < 2:
            continue
        closed = np.vstack([pts, pts[0]])
        ax.fill(closed[:, 0], closed[:, 1], facecolor="#ffd9c2", alpha=0.55, edgecolor="black", linewidth=0.8)
        ax.text(lp["bbox"][0], lp["bbox"][3], name, fontsize=7, family="monospace", va="top")
    for a, b in layout.get("stitches", []):
        ax.plot([a["mid"][0], b["mid"][0]], [a["mid"][1], b["mid"][1]], color="#c00000", lw=0.7, ls=(0, (4, 2)))
    ax.set_aspect("equal")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return buf.getvalue()


PANEL_PALETTE = ["#ffd9c2", "#bfe3ff", "#d7ffd9", "#ffe9a8", "#e2c9ff", "#ffc2d4",
                 "#c2fff2", "#d9e2c2", "#ffc9a8", "#b8c9ff", "#e8ffb8", "#ffb8e8",
                 "#a8ffd0", "#c9d9ff"]


def render_mesh_preview(specification, texture_png=None, scale=None,
                        width=900, height=700):
    """Server-rendered 3D preview PNG of the placed flat panels.

    This is the fallback "RECONSTRUCTION" view used when the browser cannot
    run WebGL/Three.js (offline LAN access, blocked CDN, old GPU). Faces are
    shaded by a simple lambert term; if a texture PNG is supplied, face
    colours are sampled from it via the panel UVs (same sampling the PLY
    export uses). It is still flat placed panels — not a draped simulation.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    mesh = build_mesh(specification, scale=scale)
    pos = np.array(mesh["positions"], dtype=np.float64).reshape(-1, 3)
    idx = np.array(mesh["indices"], dtype=np.int64).reshape(-1, 3)
    # Repo 3D space is Maya-style Y-up; matplotlib 3D treats +Z as up.
    # Remap (x, y, z) -> (x, z, y) so garments stand upright in the render.
    # (Reflection flips winding/normals; shading below uses |n.l|, and
    # Poly3DCollection does not cull backfaces, so this is safe.)
    pos = pos[:, [0, 2, 1]] if len(pos) else pos
    fig = plt.figure(figsize=(width / 100.0, height / 100.0), dpi=100)
    fig.patch.set_facecolor("#050705")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#050705")
    if len(pos) and len(idx):
        tris = pos[idx]  # (F,3,3)
        # per-vertex base colours: texture sampling or panel palette
        if texture_png:
            vcol = np.array(sample_texture_colors(mesh, texture_png),
                            dtype=np.float64) / 255.0
        else:
            vcol = np.zeros((len(pos), 3))
            for pi, (_name, r) in enumerate(mesh["panel_ranges"].items()):
                c = tuple(v / 255.0 for v in _hex_to_rgb(PANEL_PALETTE[pi % len(PANEL_PALETTE)]))
                s0 = r["vertex_start"]
                vcol[s0:s0 + r["vertex_count"]] = c
        fcol = vcol[idx].mean(axis=1)
        # lambert shading from face normals
        fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        ln = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = np.divide(fn, ln, out=np.zeros_like(fn), where=ln > 0)
        light = np.array([0.45, 0.75, 0.65])
        light = light / np.linalg.norm(light)
        shade = 0.45 + 0.55 * np.abs(fn @ light)
        fcol = np.clip(fcol * shade[:, None], 0, 1)
        coll = Poly3DCollection(tris, facecolors=fcol, edgecolors="none", shade=False)
        ax.add_collection3d(coll)
        lo = pos.min(axis=0)
        hi = pos.max(axis=0)
        span = np.maximum(hi - lo, 1.0)
        pad = 0.08 * span
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_zlim(lo[2] - pad[2], hi[2] + pad[2])
        ax.set_box_aspect(span)
    ax.view_init(elev=16, azim=-52)
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="#050705",
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return buf.getvalue()


def export_pattern(specification, fmt="svg", offsets=None, hidden=None, gap=5.0):
    """Dispatch 2D export. Returns (bytes, media_type, filename)."""
    fmt = (fmt or "svg").lower()
    if fmt == "json":
        data = json.dumps(specification, indent=1).encode("utf-8")
        return data, "application/json", "sewformer_pattern.json"
    layout = layout_panels(specification, offsets=offsets, hidden=hidden, gap=gap)
    if fmt == "svg":
        return render_svg(specification, layout), "image/svg+xml", "sewformer_pattern.svg"
    if fmt == "dxf":
        return render_dxf(specification, layout), "application/dxf", "sewformer_pattern.dxf"
    if fmt == "pdf":
        return render_matplotlib(specification, layout, "pdf"), "application/pdf", "sewformer_pattern.pdf"
    if fmt == "png":
        return render_matplotlib(specification, layout, "png"), "image/png", "sewformer_pattern.png"
    raise ValueError(f"unsupported pattern export format: {fmt}")
