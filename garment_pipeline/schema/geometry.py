"""Computational-geometry primitives for canonical garment patterns.

Conventions
-----------
* 2D points are ``[x, y]`` in centimetres. Panel-local y-up.
* Edges are quadratic/cubic Bezier curves with *absolute* control points
  in the canonical format (unlike the Sewformer serialisation, which
  stores a single relative control point per edge — see
  :func:`control_point_abs` / :func:`control_to_relative`, which replicate
  ``pattern.core.BasicPattern``'s convention exactly so conversion
  round-trips).
"""
import numpy as np


# ------------------------------------------------------------------- curves
def bezier_point(p0, controls, p1, t):
    """Point on a Bezier edge at parameter t (controls: 0, 1 or 2 points)."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    if not len(controls):
        return p0 + t * (p1 - p0)
    if len(controls) == 1:
        c = np.asarray(controls[0], dtype=np.float64)
        return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1
    c1 = np.asarray(controls[0], dtype=np.float64)
    c2 = np.asarray(controls[1], dtype=np.float64)
    return ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c1 +
            3 * (1 - t) * t ** 2 * c2 + t ** 3 * p1)


def sample_edge(start, end, control_points=(), segments=16):
    """Sampled polyline (M, 2) including both endpoints."""
    ts = np.linspace(0.0, 1.0, int(segments) + 1)
    return np.array([bezier_point(start, control_points, end, float(t)) for t in ts])


def polyline_length(points):
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def edge_length(start, end, control_points=(), segments=24):
    return polyline_length(sample_edge(start, end, control_points, segments))


def control_point_abs(start, end, control_scale):
    """Sewformer relative curvature -> absolute control point.

    abs = start + cs[0]*(end-start) + cs[1]*perp(end-start),
    perp(e) = [-e.y, e.x]. Identical to ``_control_to_abs_coord`` in
    SewFactory/packages/pattern/core.py.
    """
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    edge = end - start
    perp = np.array([-edge[1], edge[0]])
    return start + float(control_scale[0]) * edge + float(control_scale[1]) * perp


def control_to_relative(start, end, control_point):
    """Absolute control point -> Sewformer relative curvature (exact inverse
    of :func:`control_point_abs`)."""
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    ctrl = np.asarray(control_point, dtype=np.float64)
    edge = end - start
    denom = float(edge @ edge)
    if denom == 0:
        return [0.0, 0.0]
    rel = ctrl - start
    perp = np.array([-edge[1], edge[0]])
    return [float(rel @ edge / denom), float(rel @ perp / denom)]


# ------------------------------------------------------------------ polygons
def signed_area(points):
    pts = np.asarray(points, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def polygon_bbox(points):
    pts = np.asarray(points, dtype=np.float64)
    return [float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max())]


def point_in_polygon(point, polygon):
    """Ray-casting point-in-polygon (polygon: (N,2), closed or open loop)."""
    x, y = float(point[0]), float(point[1])
    inside = False
    pts = np.asarray(polygon, dtype=np.float64)
    n = len(pts)
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[(i + 1) % n]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
    return inside


def _orient(a, b, c):
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _on_segment(a, b, c):
    """b on segment a-c (collinear case)."""
    return (min(a[0], c[0]) - 1e-12 <= b[0] <= max(a[0], c[0]) + 1e-12 and
            min(a[1], c[1]) - 1e-12 <= b[1] <= max(a[1], c[1]) + 1e-12)


def segments_intersect(p1, p2, p3, p4):
    """True if segments p1p2 and p3p4 properly cross or touch (non-collinear
    endpoint touches count as intersecting; shared-endpoint adjacency is
    filtered by callers)."""
    d1 = _orient(p3, p4, p1)
    d2 = _orient(p3, p4, p2)
    d3 = _orient(p1, p2, p3)
    d4 = _orient(p1, p2, p4)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    eps = 1e-12
    if abs(d1) <= eps and _on_segment(p3, p1, p4):
        return True
    if abs(d2) <= eps and _on_segment(p3, p2, p4):
        return True
    if abs(d3) <= eps and _on_segment(p1, p3, p2):
        return True
    if abs(d4) <= eps and _on_segment(p1, p4, p2):
        return True
    return False


def polyline_self_intersects(points):
    """True if a closed-loop polyline (N,2) crosses itself.

    Adjacent segments (sharing an endpoint, including the wrap pair) are
    skipped; any other proper intersection/touch counts."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 4:
        return False
    segs = [(pts[i], pts[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue  # adjacent (share an endpoint by construction)
            if segments_intersect(segs[i][0], segs[i][1], segs[j][0], segs[j][1]):
                return True
    return False


def loop_gaps(edges):
    """Closure gaps of an ordered edge loop: for each consecutive pair,
    |end_i - start_{i+1}|, plus the wrap gap |end_last - start_first|.
    edges: iterable of objects/dicts with start/end (or (start,end,ctrl))."""
    gaps = []
    starts, ends = [], []
    for e in edges:
        if isinstance(e, dict):
            s, en = e["start"], e["end"]
        else:
            s, en = e.start, e.end
        starts.append(np.asarray(s, dtype=np.float64))
        ends.append(np.asarray(en, dtype=np.float64))
    for i in range(len(ends)):
        gaps.append(float(np.linalg.norm(ends[i] - starts[(i + 1) % len(ends)])))
    return gaps


def offset_points(points, dist):
    """Offset a closed polygon's points outward/inward by `dist` (vertex-
    normal / miter approximation; exact for straight edges of convex
    polygons). Points: (N,2) loop without duplicated closing point."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 3 or dist == 0:
        return pts.copy()
    ccw = signed_area(pts) > 0

    def outward_normal(e):
        ln = np.linalg.norm(e)
        if ln == 0:
            return np.zeros(2)
        nx, ny = (e[1], -e[0]) / ln if ccw else (-e[1], e[0]) / ln
        return np.array([nx, ny])

    out = np.empty_like(pts)
    for i in range(n):
        e_prev = pts[i] - pts[i - 1]
        e_next = pts[(i + 1) % n] - pts[i]
        n1, n2 = outward_normal(e_prev), outward_normal(e_next)
        nsum = n1 + n2
        ln = np.linalg.norm(nsum)
        if ln < 1e-9:
            nrm = n1
            scale = 1.0
        else:
            nrm = nsum / ln
            scale = 1.0 / max(0.3, float(nrm @ n1))
            scale = min(scale, 3.0)
        out[i] = pts[i] + nrm * (dist * scale)
    return out


def chamfer_distance(a_pts, b_pts):
    """Symmetric mean nearest-neighbour distance between two point sets."""
    A = np.asarray(a_pts, dtype=np.float64).reshape(-1, 2)
    B = np.asarray(b_pts, dtype=np.float64).reshape(-1, 2)
    if len(A) == 0 or len(B) == 0:
        return float("inf")
    # pairwise distances (sets are edges: <= ~100 pts each)
    d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
    return float(0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean()))


def sample_interior(panel_outline_points, count, rng):
    """Rejection-sample `count` uniform points inside a polygon (outline
    given as (N,2) loop). Returns (M,2) with M<=count if rejection fails."""
    pts = np.asarray(panel_outline_points, dtype=np.float64)
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    out = []
    tries = 0
    max_tries = count * 40 + 100
    while len(out) < count and tries < max_tries:
        tries += 1
        cand = rng.uniform(mn, mx)
        if point_in_polygon(cand, pts):
            out.append(cand)
    return np.array(out) if out else np.zeros((0, 2))


# ------------------------------------------------------------ 3D placement
def euler_xyz_to_R(euler_deg):
    """Maya intrinsic-XYZ Euler angles (degrees) -> 3x3 rotation matrix.

    R = Rz(rz) @ Ry(ry) @ Rx(rx). Identical convention to
    SewFactory/packages/pattern/rotation.euler_xyz_to_R (repo placement
    math: ``p3d = R @ [x, y, 0] + t``)."""
    rx, ry, rz = [np.deg2rad(float(v)) for v in euler_deg]
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def place_points(points2d, placement):
    """Panel-local 2D points (N,2) -> 3D points (N,3) via placement dict
    with 'translation' [x,y,z] and 'rotation_euler_deg' [rx,ry,rz]."""
    pts = np.asarray(points2d, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros((0, 3))
    R = euler_xyz_to_R(placement.get("rotation_euler_deg", [0, 0, 0]))
    t = np.asarray(placement.get("translation", [0, 0, 0]), dtype=np.float64)
    hom = np.hstack([pts, np.zeros((len(pts), 1))])
    return hom @ R.T + t
