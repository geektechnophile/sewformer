"""Pattern exporters for the canonical schema: SVG, DXF (AAMA-style),
PNG preview, JSON. All outputs honour a shelf-packed 2D layout with
optional per-panel user offsets (the same layout the UI edits).
"""
import io
import json

import numpy as np

from ..schema import geometry as geo


def layout_canonical(pattern, offsets=None, gap=5.0):
    """Shelf-pack canonical panels into rows. Returns
    {"width", "height", "panels": {id: {"offset", "outline"(Nx2 layout coords),
    "bbox", "edge_mids"}}, "stitches": [((ax,ay),(bx,by)), ...]}."""
    offsets = offsets or {}
    items = []
    total_area = 0.0
    max_w = 0.0
    for panel in pattern.panels:
        outline = panel.outline(segments=12)
        if len(outline) == 0:
            continue
        mn, mx = outline.min(axis=0), outline.max(axis=0)
        size = mx - mn
        items.append({"panel": panel, "outline": outline, "min": mn, "size": size})
        total_area += float(size[0] * size[1])
        max_w = max(max_w, float(size[0]))
    items.sort(key=lambda it: (-it["size"][1], it["panel"].id))
    target_w = max(max_w, float(np.sqrt(total_area) * 1.35)) if items else 0.0

    placed = {}
    x = y = 0.0
    row_h = 0.0
    for it in items:
        panel = it["panel"]
        w, h = float(it["size"][0]), float(it["size"][1])
        if x > 0 and x + w > target_w:
            x = 0.0
            y += row_h + gap
            row_h = 0.0
        off = np.array([x - it["min"][0], y - it["min"][1]])
        off = off + np.asarray(offsets.get(panel.id, [0.0, 0.0]), dtype=np.float64)
        outline = it["outline"] + off
        edge_mids = [(np.asarray(e.midpoint()) + off).tolist() for e in panel.edges]
        placed[panel.id] = {
            "offset": off, "outline": outline,
            "bbox": [float(outline[:, 0].min()), float(outline[:, 1].min()),
                     float(outline[:, 0].max()), float(outline[:, 1].max())],
            "edge_mids": edge_mids,
        }
        x += w + gap
        row_h = max(row_h, h)

    width = max([p["bbox"][2] for p in placed.values()], default=0.0)
    height = max([p["bbox"][3] for p in placed.values()], default=0.0)
    stitch_lines = []
    for s in pattern.stitches:
        try:
            a = placed[s.a_panel]["edge_mids"][s.a_edge]
            b = placed[s.b_panel]["edge_mids"][s.b_edge]
            stitch_lines.append((a, b))
        except (KeyError, IndexError):
            continue
    return {"width": float(width), "height": float(height), "panels": placed,
            "stitches": stitch_lines}


def render_svg(pattern, layout):
    """True-scale SVG: 1 unit = 1 cm, width/height in mm. Curves are real
    Q/C commands from the canonical edge definitions."""
    W = max(layout["width"], 1.0)
    H = max(layout["height"], 1.0)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W * 10:.1f}mm" height="{H * 10:.1f}mm" '
             f'viewBox="0 0 {W:.3f} {H:.3f}">',
             f'<rect x="0" y="0" width="{W:.3f}" height="{H:.3f}" fill="white"/>']

    def F(p):
        return f"{p[0]:.3f} {H - p[1]:.3f}"

    by_id = {p.id: p for p in pattern.panels}
    for pid, lp in layout["panels"].items():
        panel = by_id[pid]
        off = lp["offset"]

        def T(p):
            q = np.asarray(p, dtype=np.float64) + off
            return F(q)

        if not panel.edges:
            continue
        d = [f"M {T(panel.edges[0].start)}"]
        for e in panel.edges:
            if e.type == "line":
                d.append(f"L {T(e.end)}")
            elif e.type == "quad":
                d.append(f"Q {T(e.control_points[0])} {T(e.end)}")
            else:
                d.append(f"C {T(e.control_points[0])} {T(e.control_points[1])} {T(e.end)}")
        d.append("Z")
        parts.append(f'<path d="{" ".join(d)}" fill="rgba(255,217,194,0.55)" '
                     f'stroke="black" stroke-width="0.35"/>')
        parts.append(f'<text x="{lp["bbox"][0]:.3f}" y="{H - lp["bbox"][3]:.3f}" '
                     f'font-family="monospace" font-size="2.2" fill="#222">{pid}</text>')
    for a, b in layout["stitches"]:
        parts.append(f'<line x1="{a[0]:.3f}" y1="{H - a[1]:.3f}" x2="{b[0]:.3f}" y2="{H - b[1]:.3f}" '
                     f'stroke="#c00" stroke-width="0.25" stroke-dasharray="1.2 0.8"/>')
    parts.append("</svg>")
    return "\n".join(parts).encode("utf-8")


def render_dxf(pattern, layout):
    """ASCII DXF (R12 subset), AAMA-style layering: one LWPOLYLINE layer per
    panel (sampled outline, y-up cm) plus stitch connector LINEs on the
    STITCHES layer. Curves are polyline-approximated at 12 segments/edge."""
    def layer_name(name):
        clean = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(name).upper())
        return clean[:31] or "PANEL"

    lines = ["0", "SECTION", "2", "ENTITIES"]
    for pid, lp in layout["panels"].items():
        pts = lp["outline"]
        if len(pts) < 2:
            continue
        lines += ["0", "LWPOLYLINE", "8", layer_name(pid), "90", str(len(pts)), "70", "1"]
        for x, y in pts:
            lines += ["10", f"{float(x):.4f}", "20", f"{float(y):.4f}"]
    for a, b in layout["stitches"]:
        lines += ["0", "LINE", "8", "STITCHES",
                  "10", f"{a[0]:.4f}", "20", f"{a[1]:.4f}", "30", "0.0",
                  "11", f"{b[0]:.4f}", "21", f"{b[1]:.4f}", "31", "0.0"]
    lines += ["0", "ENDSEC", "0", "EOF"]
    return ("\n".join(lines) + "\n").encode("utf-8")


def render_png(pattern, layout):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    W = max(layout["width"], 1.0)
    H = max(layout["height"], 1.0)
    fig_w = min(24.0, max(4.0, W / 10.0))
    fig_h = min(24.0, max(3.0, fig_w * H / W))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    for pid, lp in layout["panels"].items():
        pts = lp["outline"]
        if len(pts) < 2:
            continue
        closed = np.vstack([pts, pts[0]])
        ax.fill(closed[:, 0], closed[:, 1], facecolor="#ffd9c2", alpha=0.55,
                edgecolor="black", linewidth=0.8)
        ax.text(lp["bbox"][0], lp["bbox"][3], pid, fontsize=7, family="monospace", va="top")
    for a, b in layout["stitches"]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#c00000", lw=0.7, ls=(0, (4, 2)))
    ax.set_aspect("equal")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return buf.getvalue()


def export_pattern(pattern, fmt="svg", offsets=None, gap=5.0):
    """Dispatch export. Returns (bytes, media_type, filename)."""
    fmt = (fmt or "svg").lower()
    if fmt == "json":
        return (json.dumps(pattern.to_dict(), indent=1).encode("utf-8"),
                "application/json", "pattern.json")
    layout = layout_canonical(pattern, offsets=offsets, gap=gap)
    if fmt == "svg":
        return render_svg(pattern, layout), "image/svg+xml", "pattern.svg"
    if fmt == "dxf":
        return render_dxf(pattern, layout), "application/dxf", "pattern.dxf"
    if fmt == "png":
        return render_png(pattern, layout), "image/png", "pattern.png"
    raise ValueError(f"unsupported export format: {fmt} (expected svg|dxf|png|json)")
