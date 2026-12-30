"""Automated evaluation metrics for canonical garment patterns.

Metrics (pred vs ground-truth; panels matched by id, else by centroid
nearest-neighbour assignment):

* **Panel Loop Closure Error** — per-panel max endpoint gap (cm) and mean.
* **Stitch-Length Discrepancy** — per-stitch |lenA - lenB| (cm): mean (L1),
  RMS (L2), max, fraction within tolerance.
* **Edge Curve Chamfer Distance** — symmetric mean nearest-neighbour
  distance between sampled pred/GT edge curves (matched panels, edges by
  index), in cm; unmatched GT panels contribute a diagonal-size penalty.
* **Stitch Topology F1** — precision/recall/F1 over stitch pairs
  (panel, edge) identities after panel matching.
* **Pattern Accuracy Score** (0..1) — composite:
  ``0.35*(1-min(mean_closure/5,1)) + 0.25*F1 + 0.25*exp(-chamfer/5)
  + 0.15*seam_within_tol_frac``
* **Geometric validity rate** — fraction of all gate checks passed
  (per-panel closed & non-self-intersecting; per-stitch length within
  tolerance). Target >= 0.95 for production-grade geometry.
"""
import argparse
import json

import numpy as np

from ..schema import geometry as geo
from ..schema.canonical import Pattern


def loop_closure_error(pattern):
    per_panel = {p.id: round(float(p.max_gap()), 4) for p in pattern.panels}
    vals = list(per_panel.values())
    return {"per_panel": per_panel,
            "mean_cm": round(float(np.mean(vals)), 4) if vals else 0.0,
            "max_cm": round(float(np.max(vals)), 4) if vals else 0.0}


def stitch_length_discrepancy(pattern):
    errs = []
    for s in pattern.stitches:
        try:
            la = pattern.panel_by_id(s.a_panel).edges[s.a_edge].length()
            lb = pattern.panel_by_id(s.b_panel).edges[s.b_edge].length()
            errs.append(abs(la - lb))
        except (KeyError, IndexError):
            errs.append(float("inf"))
    if not errs:
        return {"count": 0, "mean_l1_cm": 0.0, "rms_l2_cm": 0.0, "max_cm": 0.0, "errors_cm": []}
    arr = np.array(errs, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return {"count": len(errs),
            "mean_l1_cm": round(float(finite.mean()), 4) if len(finite) else float("inf"),
            "rms_l2_cm": round(float(np.sqrt(np.mean(finite ** 2))), 4) if len(finite) else float("inf"),
            "max_cm": round(float(arr.max()), 4) if np.isfinite(arr.max()) else float("inf"),
            "errors_cm": [round(float(e), 4) if np.isfinite(e) else None for e in errs]}


def _centroid(pattern_panel):
    ol = pattern_panel.outline(segments=8)
    return ol.mean(axis=0) if len(ol) else np.zeros(2)


def match_panels(pred, gt):
    """Return {pred_panel_id: gt_panel_id}. Identity when ids already match;
    otherwise greedy nearest-centroid assignment (deterministic)."""
    gt_ids = gt.panel_ids()
    matching = {}
    unmatched_gt = list(gt_ids)
    for p in pred.panels:
        if p.id in unmatched_gt:
            matching[p.id] = p.id
            unmatched_gt.remove(p.id)
    # remaining pred panels -> nearest unmatched GT centroid (greedy by distance)
    remaining = [p for p in pred.panels if p.id not in matching]
    pairs = []
    for p in remaining:
        c = _centroid(p)
        for gid in unmatched_gt:
            d = float(np.linalg.norm(c - _centroid(gt.panel_by_id(gid))))
            pairs.append((d, p.id, gid))
    used_p, used_g = set(), set(matching.values())
    for _d, pid, gid in sorted(pairs):
        if pid not in used_p and gid not in used_g:
            matching[pid] = gid
            used_p.add(pid)
            used_g.add(gid)
    return matching


def edge_chamfer_distance(pred, gt, matching=None, segments=24):
    matching = matching or match_panels(pred, gt)
    gt_bbox = [geo.polygon_bbox(p.outline(segments=8)) for p in gt.panels]
    if gt_bbox:
        diag = float(np.hypot(max(b[2] for b in gt_bbox) - min(b[0] for b in gt_bbox),
                               max(b[3] for b in gt_bbox) - min(b[1] for b in gt_bbox)))
    else:
        diag = 100.0
    per_panel = {}
    scores = []
    matched_gt = set(matching.values())
    for p in pred.panels:
        gid = matching.get(p.id)
        if gid is None:
            continue
        g = gt.panel_by_id(gid)
        vals = []
        for k in range(min(len(p.edges), len(g.edges))):
            vals.append(geo.chamfer_distance(p.edges[k].sampled(segments),
                                             g.edges[k].sampled(segments)))
        if vals:
            per_panel[gid] = round(float(np.mean(vals)), 4)
            scores.append(float(np.mean(vals)))
    n_unmatched = len([g for g in gt.panel_ids() if g not in matched_gt])
    penalty_each = diag
    total = sum(scores) + penalty_each * n_unmatched
    denom = max(len(scores) + n_unmatched, 1)
    return {"mean_chamfer_cm": round(float(total / denom), 4),
            "per_panel": per_panel, "matched_panels": len(scores),
            "unmatched_gt_panels": int(n_unmatched), "penalty_each_cm": round(float(penalty_each), 3)}


def stitch_topology_f1(pred, gt, matching=None):
    matching = matching or match_panels(pred, gt)

    def gt_keys(pattern, mapping=None):
        keys = set()
        for s in pattern.stitches:
            a = (s.a_panel, int(s.a_edge))
            b = (s.b_panel, int(s.b_edge))
            if mapping:
                a = (mapping.get(a[0], a[0]), a[1])
                b = (mapping.get(b[0], b[0]), b[1])
            keys.add(tuple(sorted([a, b])))
        return keys

    pred_keys = gt_keys(pred, mapping=matching)
    gt_set = gt_keys(gt)
    tp = len(pred_keys & gt_set)
    fp = len(pred_keys - gt_set)
    fn = len(gt_set - pred_keys)
    precision = tp / (tp + fp) if (tp + fp) else (1.0 if tp == 0 and fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else (1.0 if tp == 0 and fp == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": round(float(precision), 4), "recall": round(float(recall), 4),
            "f1": round(float(f1), 4), "tp": tp, "fp": fp, "fn": fn}


def geometric_validity(pattern, tol=0.5, seam_tol=1.5):
    """Fraction of geometry gate checks passed (target >= 0.95)."""
    checks = []
    for p in pattern.panels:
        checks.append(p.is_closed(tol))
        checks.append(not p.self_intersects())
    disc = stitch_length_discrepancy(pattern)
    for e in disc["errors_cm"]:
        checks.append(e is not None and e <= seam_tol)
    return round(float(np.mean(checks)), 4) if checks else 1.0


def evaluate(pred, gt, tol=0.5, seam_tol=1.5):
    """Full metric suite for a predicted pattern vs ground truth."""
    matching = match_panels(pred, gt)
    closure = loop_closure_error(pred)
    disc = stitch_length_discrepancy(pred)
    chamfer = edge_chamfer_distance(pred, gt, matching=matching)
    topo = stitch_topology_f1(pred, gt, matching=matching)
    validity = geometric_validity(pred, tol=tol, seam_tol=seam_tol)
    within_frac = (sum(1 for e in disc["errors_cm"] if e is not None and e <= seam_tol)
                   / disc["count"]) if disc["count"] else 1.0
    closure_comp = 1.0 - min(closure["mean_cm"] / 5.0, 1.0)
    chamfer_comp = float(np.exp(-chamfer["mean_chamfer_cm"] / 5.0)) \
        if np.isfinite(chamfer["mean_chamfer_cm"]) else 0.0
    score = (0.35 * closure_comp + 0.25 * topo["f1"] +
             0.25 * chamfer_comp + 0.15 * float(within_frac))
    return {
        "pattern_accuracy_score": round(float(score), 4),
        "geometric_validity_rate": validity,
        "valid_ge95": bool(validity >= 0.95),
        "loop_closure_error": closure,
        "stitch_length_discrepancy": disc,
        "edge_chamfer": chamfer,
        "stitch_topology": topo,
        "panel_matching": matching,
    }


def evaluate_files(pred_path, gt_path, tol=0.5, seam_tol=1.5):
    return evaluate(Pattern.load(pred_path), Pattern.load(gt_path),
                    tol=tol, seam_tol=seam_tol)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate a predicted canonical pattern vs ground truth")
    ap.add_argument("pred", help="predicted pattern JSON")
    ap.add_argument("gt", help="ground-truth pattern JSON")
    ap.add_argument("--tol", type=float, default=0.5, help="loop closure tolerance (cm)")
    ap.add_argument("--seam-tol", type=float, default=1.5, help="seam length tolerance (cm)")
    ap.add_argument("--out", default=None, help="write metrics JSON to this path")
    args = ap.parse_args(argv)
    metrics = evaluate_files(args.pred, args.gt, tol=args.tol, seam_tol=args.seam_tol)
    text = json.dumps(metrics, indent=1)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    return metrics


if __name__ == "__main__":
    main()
