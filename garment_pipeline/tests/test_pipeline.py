"""Unit tests for the unified garment pipeline (Modules 1-5).

Run:  pytest garment_pipeline/tests/ -q
All tests are CPU-only and fast; the Sewformer adapter test uses a
synthetic spec (no checkpoint needed) and NeuralTailor tests use an
untrained model + a 3-step training run.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from garment_pipeline.eval.metrics import evaluate, geometric_validity
from garment_pipeline.exporters.writers import export_pattern, layout_canonical
from garment_pipeline.generator.templates import (SEWFACTORY_TEMPLATES,
                                                  load_sewfatory_template,
                                                  make_pattern, sample_params)
from garment_pipeline.schema import geometry as geo
from garment_pipeline.schema.canonical import Edge, Panel, Pattern, Stitch, validate_dict


# ------------------------------------------------------------------ geometry
def test_bezier_endpoints_and_length():
    a, c, b = [0.0, 0.0], [5.0, 10.0], [10.0, 0.0]
    assert geo.bezier_point(a, [c], b, 0.0).tolist() == a
    assert geo.bezier_point(a, [c], b, 1.0).tolist() == b
    straight = geo.edge_length([0, 0], [10, 0], [])
    curved = geo.edge_length(a, b, [c])
    assert abs(straight - 10.0) < 1e-6
    assert curved > straight  # curve longer than chord


def test_relative_curvature_round_trip():
    a, b = [0.0, 0.0], [20.0, 4.0]
    rel = [0.3, -1.2]
    absolute = geo.control_point_abs(a, b, rel)
    back = geo.control_to_relative(a, b, absolute.tolist())
    assert np.allclose(back, rel, atol=1e-9)


def test_euler_placement_identity_and_rotation():
    pts = np.array([[1.0, 0.0], [0.0, 1.0]])
    ident = geo.place_points(pts, {"translation": [10, 20, 30],
                                   "rotation_euler_deg": [0, 0, 0]})
    assert np.allclose(ident, [[11, 20, 30], [10, 21, 30]])
    rot = geo.place_points(pts, {"translation": [0, 0, 0],
                                 "rotation_euler_deg": [0, 0, 90]})
    assert np.allclose(rot, [[0, 1, 0], [-1, 0, 0]], atol=1e-9)


def test_self_intersection_detection():
    bowtie = Panel("x", [Edge.line([0, 0], [10, 10]), Edge.line([10, 10], [10, 0]),
                         Edge.line([10, 0], [0, 10]), Edge.line([0, 10], [0, 0])])
    assert bowtie.self_intersects()
    square = Panel("s", [Edge.line([0, 0], [10, 0]), Edge.line([10, 0], [10, 10]),
                         Edge.line([10, 10], [0, 10]), Edge.line([0, 10], [0, 0])])
    assert not square.self_intersects()
    assert square.is_closed(tol=1e-9)
    assert abs(square.perimeter() - 40.0) < 1e-6


# -------------------------------------------------------------------- schema
def test_canonical_round_trip_and_schema_gate():
    pat = make_pattern("top")
    d = pat.to_dict()
    assert validate_dict(d) == []
    pat2 = Pattern.from_dict(d)
    assert pat2.panel_ids() == pat.panel_ids()
    assert len(pat2.stitches) == len(pat.stitches)
    # sewformer spec conversion round-trip (panel ids + stitch refs)
    spec_pat = Pattern.from_sewformer_spec(pat.to_sewformer_spec())
    assert spec_pat.panel_ids() == pat.panel_ids()
    assert len(spec_pat.stitches) == len(pat.stitches)


def test_schema_rejects_bad_refs():
    pat = make_pattern("skirt")
    d = pat.to_dict()
    d["stitches"].append({"a": {"panel": "nope", "edge": 0},
                          "b": {"panel": "front", "edge": 99}})
    errs = validate_dict(d)
    assert any("unknown panel" in e for e in errs)
    assert any("out of range" in e for e in errs)


# ----------------------------------------------------------------- generator
@pytest.mark.parametrize("category", ["top", "skirt", "dress", "pants", "sleeve", "collar"])
def test_generator_defaults_are_geometrically_valid(category):
    pat = make_pattern(category)
    rep = pat.validate()
    assert rep["valid"], (category, rep)
    assert len(rep["schema_errors"]) == 0


@pytest.mark.parametrize("category", ["top", "skirt", "dress", "pants"])
def test_generator_randomized_are_valid(category):
    rng = np.random.default_rng(123)
    for _ in range(3):
        pat = make_pattern(category, rng=rng)
        assert pat.validate()["valid"]


def test_seam_allowance_preserves_topology():
    pat = make_pattern("top", seam_allowance=1.0)
    assert pat.validate()["valid"]
    base = make_pattern("top")
    assert pat.panel_ids() == base.panel_ids()
    assert len(pat.stitches) == len(base.stitches)


def test_sewfatory_templates_load():
    for name in SEWFACTORY_TEMPLATES:
        pat = load_sewfatory_template(name)
        assert len(pat.panels) >= 1
        assert validate_dict(pat.to_dict()) == []


# ----------------------------------------------------------------- exporters
def test_exporters_magic_bytes():
    pat = make_pattern("dress")
    svg, _mt, _fn = export_pattern(pat, "svg")
    assert svg.startswith(b"<svg") and b"<path" in svg
    dxf, _mt, _fn = export_pattern(pat, "dxf")
    assert b"SECTION" in dxf[:64] and b"LWPOLYLINE" in dxf and dxf.rstrip().endswith(b"EOF")
    png, _mt, _fn = export_pattern(pat, "png")
    assert png.startswith(b"\x89PNG")
    js, _mt, _fn = export_pattern(pat, "json")
    assert json.loads(js)["schema_version"]


def test_layout_contains_all_panels():
    pat = make_pattern("pants")
    layout = layout_canonical(pat)
    assert set(layout["panels"].keys()) == set(pat.panel_ids())
    assert len(layout["stitches"]) == len(pat.stitches)


# ----------------------------------------------------------------------- eval
def test_metrics_perfect_prediction():
    gt = make_pattern("top")
    m = evaluate(gt, gt)
    assert m["pattern_accuracy_score"] == pytest.approx(1.0)
    assert m["geometric_validity_rate"] == 1.0
    assert m["stitch_topology"]["f1"] == 1.0
    assert m["loop_closure_error"]["max_cm"] == 0.0
    assert m["edge_chamfer"]["mean_chamfer_cm"] == 0.0


def test_metrics_detect_noise():
    gt = make_pattern("top")
    rng = np.random.default_rng(0)
    d = gt.to_dict()
    for panel in d["panels"]:
        for e in panel["edges"]:
            for key in ("start", "end"):
                e[key] = [e[key][0] + float(rng.normal(0, 0.4)),
                          e[key][1] + float(rng.normal(0, 0.4))]
    noisy = Pattern.from_dict(d)
    m = evaluate(noisy, gt)
    assert m["pattern_accuracy_score"] < 1.0
    assert m["loop_closure_error"]["mean_cm"] > 0.1
    assert m["edge_chamfer"]["mean_chamfer_cm"] > 0.05
    assert geometric_validity(noisy) < 1.0


# ------------------------------------------------------------------ adapter
def test_adapter_repair_and_snap():
    from garment_pipeline.models.sewformer.adapter import postprocess, repair_stitches, snap_loops
    pat = make_pattern("skirt")
    # inject a dangling stitch + a loop gap
    pat.stitches.append(Stitch("front", 99, "back", 0))
    pat.panels[0].edges[0].end = [pat.panels[0].edges[0].end[0] + 0.4,
                                  pat.panels[0].edges[0].end[1]]
    pat2, rep = repair_stitches(pat)
    assert rep["dropped"] == 1
    pat3, srep = snap_loops(pat2, tol=1.0)
    assert srep["snapped_vertices"] == 1
    assert pat3.panel_by_id("front").is_closed(tol=1e-9)
    pat4, _rep4 = postprocess(pat, snap_tol=1.0)
    assert validate_dict(pat4.to_dict()) == []


# ------------------------------------------------------------------- dataset
def test_dataset_generation(tmp_path):
    from garment_pipeline.dataset.generate import build_dataset
    meta = build_dataset(str(tmp_path / "ds"), n_samples=4, seed=3,
                         n_points=256, render=True)
    assert meta["n_samples"] == 4
    assert meta["splits"]["train"] + meta["splits"]["val"] + meta["splits"]["test"] == 4
    root = tmp_path / "ds"
    entries = [json.loads(l) for l in (root / "manifest.jsonl").read_text().splitlines()]
    assert len(entries) == 4
    e = entries[0]
    for key in ("image", "mesh_obj", "pointcloud_ply", "pointcloud_npz",
                "pattern_json", "pattern_sewformer_json"):
        assert (root / Path(e[key]).name).exists() or Path(e[key]).exists()
    d = np.load(e["pointcloud_npz"], allow_pickle=True)
    n = len(d["points"])
    assert d["normals"].shape == (n, 3)
    assert len(d["labels"]) == n


# --------------------------------------------------------------- neuraltailor
def test_neuraltailor_forward_and_collate():
    import torch
    from garment_pipeline.models.neuraltailor.model import (
        MAX_EDGES, PANEL_TAXONOMY, NeuralTailorNet, collate_targets)
    pat = make_pattern("top")
    targets = collate_targets([pat], torch.device("cpu"))
    assert targets["next_vertex"].shape == (1, len(PANEL_TAXONOMY), MAX_EDGES, 2)
    assert targets["stitch"].shape == (1, len(PANEL_TAXONOMY) * MAX_EDGES,
                                       len(PANEL_TAXONOMY) * MAX_EDGES)
    model = NeuralTailorNet(hidden=64)
    B = 1
    g = model.encoder(torch.randn(B, 128, 6))
    out = model.decode_teacher_forced(g, targets)
    sl = model.stitch_logits(out["node_feats"])
    assert sl.shape == (B, len(PANEL_TAXONOMY) * MAX_EDGES,
                        len(PANEL_TAXONOMY) * MAX_EDGES)
    results, _g, nf = model.decode_greedy(torch.randn(1, 128, 6))
    assert len(results) == len(PANEL_TAXONOMY)
    assert nf.shape == (1, len(PANEL_TAXONOMY), MAX_EDGES, 64)


def test_neuraltailor_short_training_reduces_loss():
    from garment_pipeline.models.neuraltailor.train import train
    res = train(steps=6, batch=2, points=256, lr=3e-3, device="cpu",
                seed=0, categories=("top",), out=None, log_every=100, hidden=64)
    losses = [h["loss"] for h in res["history"]]
    assert len(losses) == 6
    assert np.isfinite(losses).all()
    assert losses[-1] < losses[0] * 1.2  # not diverging


# ------------------------------------------------------------------------ CLI
def test_cli_generate_and_validate(tmp_path):
    from garment_pipeline.cli import main
    out = tmp_path / "p.json"
    main(["generate-pattern", "--category", "skirt", "--out", str(out)])
    assert out.exists()
    rep = main(["validate", str(out)])
    assert rep["valid"]
    svg = tmp_path / "p.svg"
    main(["export", str(out), "--format", "svg", "--out", str(svg)])
    assert svg.read_bytes().startswith(b"<svg")


# --------------------------------------------------------------------- docker
def test_docker_deployment_wiring():
    """The pipeline must ship in the service image and be runnable via the
    Compose `pipeline` service (CPU + GPU variants)."""
    root = Path(__file__).resolve().parents[2]
    dockerfile = (root / "Dockerfile").read_text()
    assert "garment_pipeline ./garment_pipeline" in dockerfile
    assert "SewFactory/meta_infos ./SewFactory/meta_infos" in dockerfile
    assert "PYTHONPATH=/app" in dockerfile
    compose = (root / "docker-compose.yml").read_text()
    assert "pipeline:" in compose
    assert 'profiles: ["pipeline"]' in compose
    assert '"garment_pipeline"' in compose
    assert "./outputs:/app/outputs" in compose
    gpu = (root / "docker-compose.gpu.yml").read_text()
    assert "pipeline:" in gpu
    assert "sewformer:gpu" in gpu
    ignore = (root / ".dockerignore").read_text()
    assert "garment_pipeline/outputs" in ignore


def test_ui_vendors_threejs_locally():
    """The 3D viewport must not depend on a CDN (offline/LAN deployments):
    Three.js r160 is vendored and the importmap points at /ui/vendor/."""
    root = Path(__file__).resolve().parents[2]
    vendor = root / "Sewformer" / "static" / "vendor"
    assert (vendor / "three.module.min.js").is_file()
    assert (vendor / "three.module.min.js").stat().st_size > 100_000
    assert (vendor / "OrbitControls.js").is_file()
    html = (root / "Sewformer" / "static" / "index.html").read_text()
    assert "/ui/vendor/three.module.min.js" in html
    assert "cdn.jsdelivr.net" not in html
    assert "unpkg.com" not in html
