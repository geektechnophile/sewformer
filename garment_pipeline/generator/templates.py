"""Parametric garment template generator (Garment-Pattern-Generator style).

Categories: top, skirt, dress, pants, sleeve, collar. All dimensions in
centimetres. Templates are constructed so stitch pairs share identical
edge vectors / tuned curve lengths — i.e. generated patterns pass the
geometry gates in ``schema.canonical.Pattern.validate`` by construction
(closed loops exactly; seam lengths matched to <1e-6 where edges are
shared vectors, or curve-length-tuned via :func:`quad_with_length`).

Also provides an adapter for the repo's own SewFactory templates
(``SewFactory/meta_infos/Patterns/**``, Sewformer-spec format) with
canonical-level randomization jitter.
"""
import json
from pathlib import Path

import numpy as np

from ..schema import geometry as geo
from ..schema.canonical import Edge, Panel, Pattern, Stitch

REPO_ROOT = Path(__file__).resolve().parents[2]
SEWFACTORY_TEMPLATES_DIR = REPO_ROOT / "SewFactory" / "meta_infos" / "Patterns"

# name -> path relative to SewFactory/meta_infos/Patterns
SEWFACTORY_TEMPLATES = {
    "tee": "basic tee/tee.json",
    "tee_sleeveless": "basic tee/tee_sleeveless.json",
    "dress_sleeveless": "combos/dress_sleeveless.json",
    "jumpsuit_sleeveless": "combos/jumpsuit_sleeveless.json",
    "wb_dress_sleeveless": "combos/wb_dress_sleeveless.json",
    "pants": "pants/pants_straight_sides.json",
    "wb_pants": "pants/wb_pants_straight.json",
    "skirt2": "skirts/skirt_2_panels.json",
    "skirt4": "skirts/skirt_4_panels.json",
    "skirt8": "skirts/skirt_8_panels.json",
}

CATEGORIES = ("top", "skirt", "dress", "pants", "sleeve", "collar")


# ------------------------------------------------------------------- helpers
def EL(a, b):
    return Edge.line(a, b)


def EQ(a, c, b):
    return Edge.quad(a, c, b)


def quad_with_length(a, b, target_length, away_from=None, segments=32):
    """Quadratic Bezier a->b whose sampled length equals target_length
    (bisection on the control-point offset along the chord perpendicular).
    `away_from`: a point the control point should bulge away from (panel
    interior); the sign is flipped if the solution lands on that side."""
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    chord = b - a
    clen = float(np.linalg.norm(chord))
    if target_length <= clen * 1.0001 or clen == 0:
        return Edge.line(a.tolist(), b.tolist())
    perp = np.array([-chord[1], chord[0]]) / clen
    mid = 0.5 * (a + b)

    def length_at(h):
        return geo.edge_length(a, b, [mid + perp * h], segments)

    lo, hi = 0.0, max(1.0, float(target_length))
    for _ in range(48):
        h = 0.5 * (lo + hi)
        if length_at(h) < target_length:
            lo = h
        else:
            hi = h
    ctrl = mid + perp * (0.5 * (lo + hi))
    if away_from is not None:
        af = np.asarray(away_from, dtype=np.float64)
        if np.linalg.norm(ctrl - af) < np.linalg.norm(mid - af):
            ctrl = 2 * mid - ctrl
    return Edge.quad(a.tolist(), ctrl.tolist(), b.tolist())


def mirror_panel(panel):
    """Mirror a panel about the local Y axis (x -> -x), reversing edge order
    to preserve loop orientation. Returns (new_panel, old->new index map).
    Placement is mirrored as well; panel id is kept (caller renames)."""
    n = len(panel.edges)
    new_edges = []
    index_map = {}
    for new_i, e in enumerate(reversed(panel.edges)):
        def mx(p):
            return [-p[0], p[1]]
        ctrls = [mx(c) for c in reversed(e.control_points)]
        new_edges.append(Edge(mx(e.end), mx(e.start), e.type, ctrls))
        index_map[n - 1 - new_i] = new_i
    pl = dict(panel.placement)
    t = pl["translation"]
    r = pl["rotation_euler_deg"]
    pl["translation"] = [-t[0], t[1], t[2]]
    pl["rotation_euler_deg"] = [r[0], -r[1], -r[2]]
    return Panel(panel.id, new_edges, pl), index_map


def offset_panel(panel, dist):
    """Offset panel outlines by seam allowance `dist` cm (outward positive),
    preserving edge types/topology via control-polygon offsetting."""
    if dist == 0:
        return panel
    seq, spans = [], []
    for e in panel.edges:
        s = len(seq)
        seq.append(e.start)
        seq.extend(e.control_points)
        spans.append((s, list(range(s + 1, s + 1 + len(e.control_points)))))
    off = geo.offset_points(np.array(seq, dtype=np.float64), float(dist))
    new_edges = []
    for idx, (s, cidx) in enumerate(spans):
        e = panel.edges[idx]
        start = off[s].tolist()
        end = off[spans[(idx + 1) % len(spans)][0]].tolist()
        ctrls = [off[k].tolist() for k in cidx]
        new_edges.append(Edge(start, end, e.type, ctrls))
    return Panel(panel.id, new_edges, dict(panel.placement))


# ------------------------------------------------------------------ bodice
def bodice_edges(width, length, neck_depth, arm_drop, shoulder_inset):
    """Front/back bodice edge lists. Indices (both):
    0 hem, 1 right side, 2 right armhole, 3 neckline, 4 left armhole, 5 left side."""
    W, L = float(width), float(length)
    BL, BR = (0.0, 0.0), (W, 0.0)
    Rst, Lst = (W, L - arm_drop), (0.0, L - arm_drop)
    Rsh, Lsh = (W - shoulder_inset, L), (float(shoulder_inset), L)
    arm_ctrl_y = L - arm_drop * 0.55
    return [
        EL(BL, BR),
        EL(BR, Rst),
        EQ(Rst, (W - 6.0, arm_ctrl_y), Rsh),
        EQ(Rsh, (W / 2.0, L - 2.0 * neck_depth), Lsh),
        EQ(Lsh, (6.0, arm_ctrl_y), Lst),
        EL(Lst, BL),
    ]


def sleeve_panel(panel_id, armhole_len, top_w, cuff_w, length, placement):
    """Unrolled sleeve: cuff, sides, and a 2-part cap whose halves are
    curve-length-tuned to the armhole length. Edge indices:
    0 cuff, 1 right side, 2 cap right half, 3 cap left half, 4 left side."""
    cap_h = 7.0
    TL = (0.0, length - cap_h)
    TR = (float(top_w), length - cap_h)
    apex = (float(top_w) / 2.0, float(length))
    CBL, CBR = (0.0, 0.0), (float(cuff_w), 0.0)
    centroid = (float(top_w) / 2.0, float(length) / 3.0)
    edges = [
        EL(CBL, CBR),
        EL(CBR, TR),
        quad_with_length(TR, apex, armhole_len, away_from=centroid),
        quad_with_length(apex, TL, armhole_len, away_from=centroid),
        EL(TL, CBL),
    ]
    return Panel(panel_id, edges, placement)


def _attach_sleeves(panels, stitches, front_edges, back_edges, params, prefix, front_id, back_id):
    """Append sleeve_right/sleeve_left panels + cap stitches to lists in-place."""
    arm_len = front_edges[2].length()
    W = params.get("_bodice_w", 46.0)
    L = params.get("_bodice_l", 54.0)
    sr = sleeve_panel(
        f"{prefix}_right", arm_len, params["sleeve_top_w"], params["sleeve_cuff_w"],
        params["sleeve_len"],
        {"translation": [W / 2.0 - 6.0, L - 10.0, 0.0], "rotation_euler_deg": [0, 0, -15]})
    panels.append(sr)
    stitches.append(Stitch(sr.id, 2, front_id, 2))
    stitches.append(Stitch(sr.id, 3, back_id, 2))
    sl, imap = mirror_panel(sr)
    sl.id = f"{prefix}_left"
    panels.append(sl)
    stitches.append(Stitch(sl.id, imap[2], front_id, 4))
    stitches.append(Stitch(sl.id, imap[3], back_id, 4))


# ------------------------------------------------------------------ builders
def _placement(t, r=(0, 0, 0)):
    return {"translation": [float(v) for v in t], "rotation_euler_deg": [float(v) for v in r]}


def make_top(params):
    W, L = params["width"], params["length"]
    front_e = bodice_edges(W, L, params["neck_front"], params["arm_drop"], params["shoulder_inset"])
    back_e = bodice_edges(W, L, params["neck_back"], params["arm_drop"], params["shoulder_inset"])
    panels = [
        Panel("front", front_e, _placement([-W / 2, 0, 15])),
        Panel("back", back_e, _placement([-W / 2, 0, -15], (0, 180, 0))),
    ]
    stitches = [Stitch("front", 1, "back", 1), Stitch("front", 5, "back", 5)]
    if params.get("sleeves"):
        p2 = dict(params); p2["_bodice_w"] = W; p2["_bodice_l"] = L
        _attach_sleeves(panels, stitches, front_e, back_e, p2, "sleeve", "front", "back")
    return panels, stitches


def _trapezoid(panel_id, bottom_w, top_w, length, placement):
    inset = (bottom_w - top_w) / 2.0
    BL, BR = (0.0, 0.0), (float(bottom_w), 0.0)
    TR, TL = (float(bottom_w - inset), float(length)), (float(inset), float(length))
    return Panel(panel_id, [EL(BL, BR), EL(BR, TR), EL(TR, TL), EL(TL, BL)], placement)


def make_skirt(params):
    L = params["length"]
    if int(params.get("panels", 2)) >= 4:
        bw, tw = 32.0, 22.0
        panels = [
            _trapezoid("front", bw, tw, L, _placement([-bw / 2, 0, 13], (-4, 0, 0))),
            _trapezoid("side_right", bw, tw, L, _placement([14, 0, 0], (0, 90, 0))),
            _trapezoid("back", bw, tw, L, _placement([-bw / 2, 0, -13], (4, 180, 0))),
            _trapezoid("side_left", bw, tw, L, _placement([-14 - bw, 0, 0], (0, -90, 0))),
        ]
        stitches = [Stitch("front", 1, "side_right", 3), Stitch("side_right", 1, "back", 3),
                    Stitch("back", 1, "side_left", 3), Stitch("side_left", 1, "front", 3)]
    else:
        bw, tw = params["hem_w"], params["waist_w"]
        panels = [
            _trapezoid("front", bw, tw, L, _placement([-bw / 2, 0, 14], (-4, 0, 0))),
            _trapezoid("back", bw, tw, L, _placement([-bw / 2, 0, -14], (4, 180, 0))),
        ]
        stitches = [Stitch("front", 1, "back", 1), Stitch("front", 3, "back", 3)]
    return panels, stitches


def make_dress(params):
    W, Lb = params["bodice_w"], params["bodice_L"]
    Ls = params["skirt_len"]
    hem_w = W + 2.0 * params["skirt_flare"]
    front_e = bodice_edges(W, Lb, params["neck_front"], params["arm_drop"], params["shoulder_inset"])
    back_e = bodice_edges(W, Lb, params["neck_back"], params["arm_drop"], params["shoulder_inset"])
    panels = [
        Panel("bodice_front", front_e, _placement([-W / 2, Ls, 15])),
        Panel("bodice_back", back_e, _placement([-W / 2, Ls, -15], (0, 180, 0))),
        _trapezoid("skirt_front", hem_w, W, Ls, _placement([-hem_w / 2, 0, 14], (-4, 0, 0))),
        _trapezoid("skirt_back", hem_w, W, Ls, _placement([-hem_w / 2, 0, -14], (4, 180, 0))),
    ]
    stitches = [
        Stitch("bodice_front", 0, "skirt_front", 2),
        Stitch("bodice_back", 0, "skirt_back", 2),
        Stitch("bodice_front", 1, "bodice_back", 1),
        Stitch("bodice_front", 5, "bodice_back", 5),
        Stitch("skirt_front", 1, "skirt_back", 1),
        Stitch("skirt_front", 3, "skirt_back", 3),
    ]
    if params.get("sleeves"):
        p2 = dict(params); p2["_bodice_w"] = W; p2["_bodice_l"] = Lb
        _attach_sleeves(panels, stitches, front_e, back_e, p2, "sleeve", "bodice_front", "bodice_back")
    return panels, stitches


def _leg_panel(panel_id, top_w, bot_w, length, rise, placement, back=False):
    """One trouser leg. Edges: 0 hem, 1 inseam, 2 crotch curve, 3 waist, 4 outer."""
    L = float(length)
    Oy = (0.0, 0.0)                      # outer hem
    Iy = (float(bot_w), 0.0)             # inner hem
    It = (float(bot_w) + 3.0, L - rise)  # inner leg top (shared inseam vector)
    Iw = (float(top_w), L)               # inner waist
    Ow = (2.0, L)                        # outer waist
    crotch_ctrl = ((It[0] + Iw[0]) / 2.0 - 4.0, (It[1] + Iw[1]) / 2.0 + (4.0 if back else 2.0))
    edges = [EL(Oy, Iy), EL(Iy, It), EQ(It, crotch_ctrl, Iw), EL(Iw, Ow), EL(Ow, Oy)]
    return Panel(panel_id, edges, placement)


def make_pants(params):
    L = params["length"]
    rf = _leg_panel("pants_front_right", params["top_w"], params["bot_w"], L,
                    params["rise"], _placement([-2, 0, 9]))
    rb = _leg_panel("pants_back_right", params["top_w"] + params["back_extra_w"],
                    params["bot_w"] + 1.0, L, params["rise"] - 4.0,
                    _placement([-2, 0, -9], (0, 180, 0)), back=True)
    # NOTE: back inseam uses the same (dx, dy) construction offset (+3, L-rise
    # from a slightly wider hem) — adjust its top point to keep the exact
    # front inseam vector so the seam-length gate holds:
    fb = rf.edges[1]
    dx, dy = fb.end[0] - fb.start[0], fb.end[1] - fb.start[1]
    rb.edges[1] = EL(rb.edges[1].start, [rb.edges[1].start[0] + dx, rb.edges[1].start[1] + dy])
    rb.edges[2] = EQ(rb.edges[1].end, rb.edges[2].control_points[0], rb.edges[2].end)
    lf, map_f = mirror_panel(rf)
    lf.id = "pants_front_left"
    lb, map_b = mirror_panel(rb)
    lb.id = "pants_back_left"
    panels = [rf, rb, lf, lb]
    stitches = [
        Stitch(rf.id, 4, rb.id, 4),                      # right outer seam
        Stitch(rf.id, 1, rb.id, 1),                      # right inseam
        Stitch(lf.id, map_f[4], lb.id, map_b[4]),        # left outer seam
        Stitch(lf.id, map_f[1], lb.id, map_b[1]),        # left inseam
    ]
    return panels, stitches


def make_sleeve(params):
    front_e = bodice_edges(46.0, 54.0, 9.0, 20.0, 10.0)
    arm_len = front_e[2].length()
    panel = sleeve_panel("sleeve_right", arm_len, params["top_w"], params["cuff_w"],
                         params["length"], _placement([0, 0, 0]))
    left, _ = mirror_panel(panel)
    left.id = "sleeve_left"
    return [panel, left], []


def make_collar(params):
    chord = float(params["chord"])
    band = float(params["band"])
    A = (0.0, 0.0)
    B = (chord, 8.0)
    A2 = (1.0, -band)
    B2 = (chord - 1.0, 8.0 - band)
    outer = quad_with_length(A, B, params["neckline_len"] * 1.15,
                             away_from=(chord / 2.0, -40.0))
    inner = quad_with_length(B2, A2, params["neckline_len"],
                             away_from=(chord / 2.0, 40.0))
    edges = [outer, EL(B, B2), inner, EL(A2, A)]
    panel = Panel("collar", edges, _placement([-chord / 2.0, 52, 14]))
    return [panel], []  # inner edge (2) sews to the garment neckline


_BUILDERS = {"top": make_top, "skirt": make_skirt, "dress": make_dress,
             "pants": make_pants, "sleeve": make_sleeve, "collar": make_collar}


# ------------------------------------------------------------------- params
_DEFAULTS = {
    "top": {"width": 46.0, "length": 54.0, "neck_front": 9.0, "neck_back": 4.0,
            "arm_drop": 20.0, "shoulder_inset": 10.0, "sleeves": True,
            "sleeve_len": 54.0, "sleeve_top_w": 34.0, "sleeve_cuff_w": 24.0},
    "skirt": {"waist_w": 38.0, "hem_w": 58.0, "length": 56.0, "panels": 2},
    "dress": {"bodice_w": 44.0, "bodice_L": 42.0, "neck_front": 9.0, "neck_back": 4.0,
              "arm_drop": 20.0, "shoulder_inset": 10.0, "skirt_len": 52.0,
              "skirt_flare": 15.0, "sleeves": True, "sleeve_len": 54.0,
              "sleeve_top_w": 34.0, "sleeve_cuff_w": 24.0},
    "pants": {"top_w": 25.0, "back_extra_w": 4.0, "bot_w": 18.0,
              "length": 98.0, "rise": 24.0},
    "sleeve": {"length": 54.0, "top_w": 34.0, "cuff_w": 24.0},
    "collar": {"chord": 36.0, "band": 5.0, "neckline_len": 44.0},
}

# uniform ranges for sample_params (bools/ints handled separately)
_RANGES = {
    "top": {"width": (42, 50), "length": (50, 60), "neck_front": (6, 12),
            "neck_back": (3, 6), "arm_drop": (18, 24), "shoulder_inset": (8, 12),
            "sleeve_len": (50, 60), "sleeve_top_w": (30, 36), "sleeve_cuff_w": (22, 28)},
    "skirt": {"waist_w": (34, 42), "hem_w": (48, 72), "length": (45, 65)},
    "dress": {"bodice_w": (40, 48), "bodice_L": (40, 48), "neck_front": (6, 12),
              "neck_back": (3, 6), "arm_drop": (18, 24), "shoulder_inset": (8, 12),
              "skirt_len": (45, 60), "skirt_flare": (10, 22), "sleeve_len": (50, 60),
              "sleeve_top_w": (30, 36), "sleeve_cuff_w": (22, 28)},
    "pants": {"top_w": (23, 28), "back_extra_w": (2, 6), "bot_w": (16, 20),
              "length": (92, 104), "rise": (22, 28)},
    "sleeve": {"length": (48, 60), "top_w": (30, 36), "cuff_w": (22, 28)},
    "collar": {"chord": (32, 40), "band": (4, 6), "neckline_len": (40, 52)},
}


def default_params(category):
    if category not in _DEFAULTS:
        raise ValueError(f"unknown category {category!r}; expected {CATEGORIES}")
    return dict(_DEFAULTS[category])


def sample_params(category, rng):
    """Random parameter dict for a category (rng: np.random.Generator)."""
    params = default_params(category)
    for key, (lo, hi) in _RANGES.get(category, {}).items():
        params[key] = float(rng.uniform(lo, hi))
    if category == "skirt":
        params["panels"] = int(rng.choice([2, 4]))
        if params["hem_w"] <= params["waist_w"] + 4:
            params["hem_w"] = params["waist_w"] + 12.0
    if category in ("top", "dress"):
        params["sleeves"] = bool(rng.integers(0, 2))
    return params


def make_pattern(category, params=None, seam_allowance=0.0, rng=None):
    """Build a canonical Pattern for a category.

    params=None + rng given -> randomized params; params=None + rng=None ->
    deterministic defaults. Partial params are merged over defaults."""
    if category not in _BUILDERS:
        raise ValueError(f"unknown category {category!r}; expected {CATEGORIES}")
    if params is None:
        params = sample_params(category, rng) if rng is not None else default_params(category)
    else:
        merged = default_params(category)
        merged.update(params)
        params = merged
    panels, stitches = _BUILDERS[category](params)
    if seam_allowance:
        panels = [offset_panel(p, float(seam_allowance)) for p in panels]
    meta = {"source": "garment_pipeline.generator", "category": category,
            "params": {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                       for k, v in params.items() if not k.startswith("_")},
            "seam_allowance_cm": float(seam_allowance)}
    return Pattern(panels, stitches, meta)


# ------------------------------------------- SewFactory template adapter
def load_sewfatory_template(name):
    """Load a repo SewFactory template (Sewformer-spec JSON) as canonical.

    `name` is a key of SEWFACTORY_TEMPLATES or a direct/absolute path."""
    rel = SEWFACTORY_TEMPLATES.get(name, name)
    path = Path(rel)
    if not path.is_absolute():
        path = SEWFACTORY_TEMPLATES_DIR / rel
    if not path.is_file():
        raise FileNotFoundError(
            f"SewFactory template not found: {path}. Available keys: {sorted(SEWFACTORY_TEMPLATES)} "
            f"(templates live under {SEWFACTORY_TEMPLATES_DIR})")
    with open(path) as f:
        spec = json.load(f)
    pattern = Pattern.from_sewformer_spec(spec)
    pattern.meta.update({"source": "sewfatory_template", "template": str(rel)})
    return pattern


def randomize_jitter(pattern, rng, amount=0.15):
    """Per-panel anisotropic scale jitter (canonical-level analogue of the
    repo's RandomPattern parameter randomization). Topology/stitches are
    preserved (indices unchanged); geometry is scaled about each panel's
    bbox centre. Note: seam lengths are preserved only approximately."""
    out = Pattern.from_dict(pattern.to_dict())
    for panel in out.panels:
        outline = panel.outline()
        if len(outline) == 0:
            continue
        centre = outline.mean(axis=0)
        sx = 1.0 + float(rng.uniform(-amount, amount))
        sy = 1.0 + float(rng.uniform(-amount, amount))

        def xf(pt):
            return [centre[0] + (pt[0] - centre[0]) * sx,
                    centre[1] + (pt[1] - centre[1]) * sy]

        panel.edges = [Edge(xf(e.start), xf(e.end), e.type,
                            [xf(c) for c in e.control_points]) for e in panel.edges]
    out.meta["randomized"] = {"amount": float(amount)}
    return out
