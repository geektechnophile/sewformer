"""Canonical garment-pattern schema (the interchange format for the whole
pipeline: parametric generator, Sewformer image predictions, and
NeuralTailor-style point-cloud reconstruction all produce/consume this).

Design
------
* Units are centimetres. Panel-local 2D coordinates are y-up.
* Edges carry **absolute** control points (cleaner than Sewformer's
  relative curvature); conversion to/from the Sewformer serialisation
  format is provided and round-trips.
* A panel is an ordered loop of edges; its vertices are the edge start
  points. Placement (3D translation + Maya-XYZ Euler rotation, degrees)
  follows the repo convention (``pattern.core._point_in_3D``).

Sewformer spec format (what ``serialize()`` writes / templates use)::

    {"pattern": {"panels": {name: {"translation": [x,y,z],
                                    "rotation": [rx,ry,rz],
                                    "vertices": [[x,y], ...],
                                    "edges": [{"endpoints": [i,j],
                                               "curvature": [cx,cy]}...]}},
                 "stitches": [[{"panel": n, "edge": i}, {...}], ...],
                 "panel_order": [...]},
     "properties": {...}}
"""
import json
from dataclasses import dataclass, field

import numpy as np

from . import geometry as geo

SCHEMA_VERSION = "1.0"
EDGE_TYPES = ("line", "quad", "cubic")
_CONTROL_COUNT = {"line": 0, "quad": 1, "cubic": 2}


def _pt(v):
    return [float(v[0]), float(v[1])]


# --------------------------------------------------------------------- edges
@dataclass
class Edge:
    start: list
    end: list
    type: str = "line"
    control_points: list = field(default_factory=list)  # absolute coords

    def __post_init__(self):
        self.start = _pt(self.start)
        self.end = _pt(self.end)
        self.control_points = [_pt(p) for p in self.control_points]
        if self.type not in EDGE_TYPES:
            raise ValueError(f"unknown edge type {self.type!r} (expected {EDGE_TYPES})")
        need = _CONTROL_COUNT[self.type]
        if len(self.control_points) != need:
            raise ValueError(f"{self.type} edge needs {need} control point(s), "
                             f"got {len(self.control_points)}")
        if self.type == "line":
            self.control_points = []

    @classmethod
    def line(cls, a, b):
        return cls(a, b, "line", [])

    @classmethod
    def quad(cls, a, c, b):
        return cls(a, b, "quad", [c])

    @classmethod
    def cubic(cls, a, c1, c2, b):
        return cls(a, b, "cubic", [c1, c2])

    def sampled(self, segments=16):
        return geo.sample_edge(self.start, self.end, self.control_points, segments)

    def length(self, segments=24):
        return geo.edge_length(self.start, self.end, self.control_points, segments)

    def midpoint(self):
        return geo.bezier_point(self.start, self.control_points, self.end, 0.5).tolist()

    def to_dict(self):
        return {"start": self.start, "end": self.end, "type": self.type,
                "control_points": self.control_points}

    @classmethod
    def from_dict(cls, d):
        return cls(d["start"], d["end"], d.get("type", "line"),
                   d.get("control_points", []))


# -------------------------------------------------------------------- panels
@dataclass
class Panel:
    id: str
    edges: list
    placement: dict = field(default_factory=lambda: {
        "translation": [0.0, 0.0, 0.0], "rotation_euler_deg": [0.0, 0.0, 0.0]})

    def __post_init__(self):
        self.edges = [e if isinstance(e, Edge) else Edge.from_dict(e) for e in self.edges]
        pl = dict(self.placement or {})
        pl.setdefault("translation", [0.0, 0.0, 0.0])
        # accept Sewformer's "rotation" key as an alias
        if "rotation_euler_deg" not in pl and "rotation" in pl:
            pl["rotation_euler_deg"] = pl.pop("rotation")
        pl.setdefault("rotation_euler_deg", [0.0, 0.0, 0.0])
        pl["translation"] = [float(v) for v in pl["translation"]]
        pl["rotation_euler_deg"] = [float(v) for v in pl["rotation_euler_deg"]]
        if len(pl["translation"]) != 3 or len(pl["rotation_euler_deg"]) != 3:
            raise ValueError(f"panel {self.id}: placement vectors must have length 3")
        self.placement = pl

    @property
    def vertices(self):
        return [list(e.start) for e in self.edges]

    def outline(self, segments=12):
        """Sampled closed-loop outline (N,2); last point != first."""
        pts = []
        for e in self.edges:
            pts.extend(e.sampled(segments)[:-1])
        return np.array(pts) if pts else np.zeros((0, 2))

    def bbox(self):
        return geo.polygon_bbox(self.outline())

    def loop_gaps(self):
        return geo.loop_gaps(self.edges)

    def max_gap(self):
        gaps = self.loop_gaps()
        return max(gaps) if gaps else 0.0

    def is_closed(self, tol=0.5):
        return self.max_gap() <= tol

    def self_intersects(self, segments=16):
        return geo.polyline_self_intersects(self.outline(segments))

    def perimeter(self, segments=16):
        ol = self.outline(segments)
        if len(ol) < 2:
            return 0.0
        return geo.polyline_length(np.vstack([ol, ol[0]]))  # outline drops the closing point

    def to_dict(self):
        return {"id": self.id, "edges": [e.to_dict() for e in self.edges],
                "placement": self.placement}

    @classmethod
    def from_dict(cls, d):
        return cls(d["id"], d.get("edges", []), d.get("placement", {}))


# ------------------------------------------------------------------ stitches
@dataclass
class Stitch:
    a_panel: str
    a_edge: int
    b_panel: str
    b_edge: int

    def pair_key(self):
        a = (self.a_panel, int(self.a_edge))
        b = (self.b_panel, int(self.b_edge))
        return tuple(sorted([a, b]))

    def to_dict(self):
        return {"a": {"panel": self.a_panel, "edge": int(self.a_edge)},
                "b": {"panel": self.b_panel, "edge": int(self.b_edge)}}

    @classmethod
    def from_dict(cls, d):
        if isinstance(d, (list, tuple)) and len(d) == 2:  # Sewformer pair form
            a, b = d
            return cls(a["panel"], int(a["edge"]), b["panel"], int(b["edge"]))
        if "a" in d and "b" in d:
            return cls(d["a"]["panel"], int(d["a"]["edge"]),
                       d["b"]["panel"], int(d["b"]["edge"]))
        return cls(d["a_panel"], int(d["a_edge"]), d["b_panel"], int(d["b_edge"]))


# -------------------------------------------------------------------- pattern
@dataclass
class Pattern:
    panels: list
    stitches: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.panels = [p if isinstance(p, Panel) else Panel.from_dict(p) for p in self.panels]
        self.stitches = [s if isinstance(s, Stitch) else Stitch.from_dict(s) for s in self.stitches]

    def panel_by_id(self, name):
        for p in self.panels:
            if p.id == name:
                return p
        raise KeyError(f"no panel {name!r}")

    def panel_ids(self):
        return [p.id for p in self.panels]

    # ------------------------------------------------------------ validation
    def validate(self, tol=0.5, seam_tol=1.5):
        """Geometry gates: closed loops, no self-intersection, seam lengths.

        Returns a report dict; ``valid`` is True only if every gate passes.
        """
        panel_reports = {}
        all_closed = True
        any_self = False
        for p in self.panels:
            gap = p.max_gap()
            closed = gap <= tol
            self_int = p.self_intersects()
            all_closed = all_closed and closed
            any_self = any_self or self_int
            panel_reports[p.id] = {
                "max_gap": round(float(gap), 4), "closed": bool(closed),
                "self_intersecting": bool(self_int),
                "perimeter": round(float(p.perimeter()), 3),
                "edges": len(p.edges),
            }
        seam_errs = []
        for s in self.stitches:
            try:
                la = self.panel_by_id(s.a_panel).edges[s.a_edge].length()
                lb = self.panel_by_id(s.b_panel).edges[s.b_edge].length()
                seam_errs.append(abs(la - lb))
            except (KeyError, IndexError):
                seam_errs.append(float("inf"))
        max_err = max(seam_errs) if seam_errs else 0.0
        within = (sum(1 for e in seam_errs if e <= seam_tol) / len(seam_errs)) if seam_errs else 1.0
        valid = bool(all_closed and not any_self and max_err <= seam_tol)
        return {
            "valid": valid,
            "tol": tol, "seam_tol": seam_tol,
            "panels": panel_reports,
            "seams": {
                "count": len(seam_errs),
                "max_err": round(float(max_err), 4) if seam_errs else 0.0,
                "mean_err": round(float(np.mean(seam_errs)), 4) if seam_errs else 0.0,
                "within_tol_frac": round(float(within), 4),
            },
            "schema_errors": validate_dict(self.to_dict()),
        }

    def is_valid(self, tol=0.5, seam_tol=1.5):
        return self.validate(tol=tol, seam_tol=seam_tol)["valid"]

    # ------------------------------------------------------------------ IO
    def to_dict(self):
        return {"schema_version": SCHEMA_VERSION,
                "panels": [p.to_dict() for p in self.panels],
                "stitches": [s.to_dict() for s in self.stitches],
                "meta": self.meta}

    @classmethod
    def from_dict(cls, d):
        return cls(d.get("panels", []), d.get("stitches", []), d.get("meta", {}))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)
        return path

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))

    # ------------------------------------------------- Sewformer conversion
    @classmethod
    def from_sewformer_spec(cls, spec):
        """Sewformer serialisation dict -> canonical Pattern."""
        pattern_d = (spec or {}).get("pattern", {}) or {}
        panels = []
        for name, p in (pattern_d.get("panels", {}) or {}).items():
            verts = p.get("vertices", [])
            edges = []
            for e in p.get("edges", []):
                i, j = e["endpoints"]
                a, b = verts[i], verts[j]
                if e.get("curvature") is not None:
                    ctrl = geo.control_point_abs(a, b, e["curvature"])
                    edges.append(Edge.quad(a, ctrl.tolist(), b))
                else:
                    edges.append(Edge.line(a, b))
            placement = {
                "translation": [float(v) for v in p.get("translation", [0, 0, 0])],
                "rotation_euler_deg": [float(v) for v in p.get("rotation", [0, 0, 0])],
            }
            panels.append(Panel(name, edges, placement))
        stitches = []
        for pair in pattern_d.get("stitches", []) or []:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                stitches.append(Stitch.from_dict(pair))
        meta = {"source": "sewformer_spec",
                "properties": spec.get("properties", {}) if isinstance(spec, dict) else {},
                "panel_order": pattern_d.get("panel_order", [])}
        return cls(panels, stitches, meta)

    def to_sewformer_spec(self):
        """Canonical Pattern -> Sewformer serialisation dict.

        Cubic edges are degree-elevated to the best midpoint-matching
        quadratic (Sewformer format has only relative quadratic curvature).
        """
        panels = {}
        for p in self.panels:
            verts = [list(e.start) for e in p.edges]
            n = len(p.edges)
            edges = []
            for k, e in enumerate(p.edges):
                ed = {"endpoints": [k, (k + 1) % n]}
                if e.type == "quad":
                    ed["curvature"] = geo.control_to_relative(
                        e.start, e.end, e.control_points[0])
                elif e.type == "cubic":
                    p0 = np.asarray(e.start); p3 = np.asarray(e.end)
                    c1 = np.asarray(e.control_points[0]); c2 = np.asarray(e.control_points[1])
                    q = (-p0 + 3 * c1 + 3 * c2 - p3) / 4.0
                    ed["curvature"] = geo.control_to_relative(e.start, e.end, q.tolist())
                edges.append(ed)
            panels[p.id] = {
                "translation": list(p.placement["translation"]),
                "rotation": list(p.placement["rotation_euler_deg"]),
                "vertices": verts, "edges": edges,
            }
        stitches = [[{"panel": s.a_panel, "edge": int(s.a_edge)},
                     {"panel": s.b_panel, "edge": int(s.b_edge)}] for s in self.stitches]
        return {"pattern": {"panels": panels, "stitches": stitches,
                            "panel_order": self.panel_ids()},
                "properties": self.meta.get("properties", {})}


# ------------------------------------------------------------- schema checks
def validate_dict(d):
    """Structural schema validation of a canonical pattern dict.

    Returns a list of error strings (empty == structurally valid).
    Geometry gates live in :meth:`Pattern.validate`."""
    errors = []
    if not isinstance(d, dict):
        return ["top-level value must be an object"]
    panels = d.get("panels")
    if not isinstance(panels, list) or not panels:
        return ["'panels' must be a non-empty list"]
    ids = set()
    for pi, p in enumerate(panels):
        if not isinstance(p, dict):
            errors.append(f"panels[{pi}] must be an object")
            continue
        pid = p.get("id")
        if not isinstance(pid, str) or not pid:
            errors.append(f"panels[{pi}] missing string 'id'")
            continue
        if pid in ids:
            errors.append(f"duplicate panel id {pid!r}")
        ids.add(pid)
        edges = p.get("edges")
        if not isinstance(edges, list) or not edges:
            errors.append(f"panel {pid}: 'edges' must be a non-empty list")
            continue
        for ei, e in enumerate(edges):
            if not isinstance(e, dict):
                errors.append(f"panel {pid} edges[{ei}] must be an object")
                continue
            for key in ("start", "end"):
                v = e.get(key)
                if not (isinstance(v, (list, tuple)) and len(v) == 2 and
                        all(isinstance(c, (int, float)) for c in v)):
                    errors.append(f"panel {pid} edges[{ei}].{key} must be [x, y] numbers")
            etype = e.get("type", "line")
            if etype not in EDGE_TYPES:
                errors.append(f"panel {pid} edges[{ei}]: unknown type {etype!r}")
            elif len(e.get("control_points", [])) != _CONTROL_COUNT[etype]:
                errors.append(f"panel {pid} edges[{ei}]: {etype} edge needs "
                              f"{_CONTROL_COUNT[etype]} control point(s)")
        pl = p.get("placement", {})
        for key in ("translation", "rotation_euler_deg"):
            if key in pl and not (isinstance(pl[key], (list, tuple)) and len(pl[key]) == 3):
                errors.append(f"panel {pid}: placement.{key} must have length 3")
    by_id = {p.get("id"): p for p in panels if isinstance(p, dict)}
    for si, s in enumerate(d.get("stitches", []) or []):
        refs = []
        if isinstance(s, dict) and "a" in s and "b" in s:
            refs = [s["a"], s["b"]]
        elif isinstance(s, (list, tuple)) and len(s) == 2:
            refs = list(s)
        elif isinstance(s, dict):
            refs = [{"panel": s.get("a_panel"), "edge": s.get("a_edge")},
                    {"panel": s.get("b_panel"), "edge": s.get("b_edge")}]
        if len(refs) != 2:
            errors.append(f"stitches[{si}] must reference exactly two edges")
            continue
        for ref in refs:
            pname, eidx = ref.get("panel"), ref.get("edge")
            if pname not in by_id:
                errors.append(f"stitches[{si}]: unknown panel {pname!r}")
            elif not isinstance(eidx, int) or not (0 <= eidx < len(by_id[pname].get("edges", []))):
                errors.append(f"stitches[{si}]: edge index {eidx!r} out of range for panel {pname!r}")
    return errors
