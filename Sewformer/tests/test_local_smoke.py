"""Regression tests for the local-deployment fixes.

Run from the Sewformer/ directory:  python -m pytest tests -q
(These tests need no checkpoint, no dataset download and no GPU.)
"""
import os
import sys

import pytest

SEWFORMER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(SEWFORMER_DIR)
for _p in (SEWFORMER_DIR, os.path.join(REPO_ROOT, "SewFactory", "packages")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

torch = pytest.importorskip("torch")


def test_wandb_stub_offline_tracking():
    import wandb_stub as wb

    run = wb.init(name="t", project="p", config={"trainer": {"epochs": 2}}, dir="/tmp/sewformer_test_wandb")
    assert wb.run is run
    assert wb.config.trainer["epochs"] == 2
    wb.log({"epoch": 0, "best_valid_loss": 1.5}, step=3)
    assert wb.run.step == 3
    assert wb.run.summary["best_valid_loss"] == 1.5


def test_transformer_post_norm_path():
    # regression: `slef.dropout` typo crashed forward_post (pre_norm=False)
    from models.transformer import TransformerDecoderLayer

    layer = TransformerDecoderLayer(d_model=16, nhead=4, dim_feedforward=32,
                                    dropout=0.0, normalize_before=False)
    out = layer(torch.randn(5, 2, 16), torch.randn(7, 2, 16))
    assert out.shape == (5, 2, 16)


def test_position_encoding_build():
    from models.position_encoding import build_position_encoding

    enc = build_position_encoding({"hidden_dim": 256, "position_embedding": "sine"})
    assert enc is not None


def test_panel_query_count_from_classes_file():
    import yaml

    from models.garment_detr_2d import _panel_query_count

    cfg = yaml.safe_load(open(os.path.join(SEWFORMER_DIR, "configs", "test.yaml")))
    # panel_classes_condenced.json defines 23 condensed panel classes
    assert _panel_query_count(cfg["dataset"]) == 23


def test_for_inference_converter_needs_no_dataset():
    import yaml

    from data.dataset import GarmentDetrDataset

    cfg = yaml.safe_load(open(os.path.join(SEWFORMER_DIR, "configs", "test.yaml")))
    converter = GarmentDetrDataset.for_inference(cfg["dataset"])
    assert len(converter.panel_classifier) == 23
    assert converter.config["max_pattern_len"] == 23
    assert "standardize" in converter.config


def test_prediction_to_stitches_canonical_shape():
    from data.dataset import GarmentDetrDataset

    n = 6
    logits = torch.full((1, n, 1), 5.0)  # all edges "stitched"
    sim = torch.eye(n).unsqueeze(0)
    sim[0, 0, 1] = sim[0, 1, 0] = 0.9
    sim[0, 2, 3] = sim[0, 3, 2] = 0.8
    sim[0, 4, 5] = sim[0, 5, 4] = 0.7
    stitches = GarmentDetrDataset.prediction_to_stitches(logits, sim, return_stitches=False)
    assert stitches.shape == (2, 3)  # canonical (2, N), even for N=2 ambiguity cases


def test_prediction_to_stitches_mixed_input_types():
    # regression guard for the GPU-found device bug (2026-12-30): the stitch
    # matcher built its keep-mask on CPU and crashed masked_fill against a
    # CUDA similarity matrix. It must normalise tensor/array inputs of any
    # provenance and place the mask on the similarity tensor's device.
    # (The exact CUDA mismatch can't be reproduced on CPU-only machines;
    # mixed input types exercise the same normalisation paths.)
    import numpy as np

    from data.dataset import GarmentDetrDataset

    rng = np.random.default_rng(0)
    n = 8
    sim = rng.random((n, n), dtype=np.float32)
    logits = rng.normal(size=(n, 1)).astype(np.float32)
    for lg, sm in ((torch.tensor(logits), sim), (logits, torch.tensor(sim)), (logits, sim)):
        out = GarmentDetrDataset.prediction_to_stitches(lg, sm, return_stitches=False)
        assert out is None or (out.dtype == np.int64 and out.shape[0] == 2)


def test_pad_to_square():
    from PIL import Image

    sys.path.insert(0, SEWFORMER_DIR)
    from inference import pad_to_square

    img = Image.new("RGB", (100, 40))
    out = pad_to_square(img)
    assert out.size == (100, 100)
    img2 = Image.new("RGB", (30, 90))
    assert pad_to_square(img2).size == (90, 90)


def test_model_forward_shapes():
    import yaml

    import models

    cfg = yaml.safe_load(open(os.path.join(SEWFORMER_DIR, "configs", "test.yaml")))
    model, _ = models.build_model(cfg)
    model.eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, 128, 128))
    assert out["outlines"].shape == (1, 23 * 14, 4)
    assert out["rotations"].shape == (1, 23, 4)
    assert out["translations"].shape == (1, 23, 3)
    assert out["smpl_joints"].shape == (1, 22, 6)
    assert out["edge_cls"].shape == (1, 23 * 14, 1)


def test_checkpoint_resolution_order(tmp_path, monkeypatch):
    import yaml

    from experiment import ExperimentWrappper, checkpoint_candidates

    cfg = yaml.safe_load(open(os.path.join(SEWFORMER_DIR, "configs", "test.yaml")))
    monkeypatch.delenv("SEWFORMER_CHECKPOINT", raising=False)

    # system.json "checkpoint" (local hugging-asset path) is among candidates
    cands = checkpoint_candidates(cfg)
    assert any("hugging-asset" in c and c.endswith(".pth") for c in cands), cands

    # $SEWFORMER_CHECKPOINT wins over system.json/config and ~ is expanded
    ckpt = tmp_path / "my_ckpt.pth"
    torch.save({"model_state_dict": {"w": torch.tensor([1.0])}, "epoch": 37}, str(ckpt))
    monkeypatch.setenv("SEWFORMER_CHECKPOINT", "~/my_ckpt.pth")
    monkeypatch.setenv("HOME", str(tmp_path))  # expanduser() target on POSIX
    exp = ExperimentWrappper(cfg, "")
    loaded = exp.get_best_model(device="cpu")
    assert loaded["model_state_dict"]["w"].item() == 1.0

    # explicit candidate beats everything
    cands = checkpoint_candidates(cfg, explicit="/somewhere/explicit.pth")
    assert cands[0] == "/somewhere/explicit.pth"


def _tiny_specification():
    def panel(translation, rotation, verts):
        return {"translation": translation, "rotation": rotation, "vertices": verts,
                "edges": [{"endpoints": [i, (i + 1) % len(verts)]} for i in range(len(verts))]}

    panel_a = panel([0, 0, 0], [0, 0, 0], [[0, 0], [10, 0], [10, 10], [0, 10]])
    panel_a["edges"][1]["curvature"] = [0.5, 0.2]
    return {"pattern": {"panels": {
                "A": panel_a,
                "B": panel([20, 0, 0], [0, 90, 0], [[0, 0], [8, 0], [8, 8], [0, 8]])},
            "stitches": [[{"panel": "A", "edge": 1}, {"panel": "B", "edge": 0}]],
            "panel_order": ["A", "B"]}, "properties": {}}


def test_mesh_tools_layout_mesh_and_exports():
    import mesh_tools

    spec = _tiny_specification()
    layout = mesh_tools.layout_to_json(spec, offsets={"A": [2, 1]})
    assert [p["name"] for p in layout["panels"]] == ["A", "B"]
    assert layout["panels"][0]["bbox"][0] >= 0
    assert len(layout["stitches"]) == 1

    mesh = mesh_tools.build_mesh(spec)
    assert mesh["stats"]["panels"] == 2
    assert mesh["stats"]["faces"] > 0
    assert mesh["stats"]["vertices"] == len(mesh["positions"])
    # panel B is rotated 90 deg about Y: its extent goes into -Z
    assert mesh["stats"]["bounds_min"][2] < 0

    lay = mesh_tools.layout_panels(spec)
    assert b"<svg" in mesh_tools.render_svg(spec, lay)
    assert b"LWPOLYLINE" in mesh_tools.render_dxf(spec, lay)
    assert mesh_tools.mesh_to_obj(mesh).count("\nv ") >= 2
    assert mesh_tools.mesh_to_glb(mesh)[:4] == b"glTF"
    assert mesh_tools.render_matplotlib(spec, lay, "pdf")[:4] == b"%PDF"

    # server-rendered 3D preview (WebGL fallback): plain + texture-tinted
    png = mesh_tools.render_mesh_preview(spec)
    assert png[:4] == b"\x89PNG" and len(png) > 1000
    tex = mesh_tools.make_texture("checker", "#112233", "#aabbcc", 3)
    png_tex = mesh_tools.render_mesh_preview(spec, texture_png=tex)
    assert png_tex[:4] == b"\x89PNG" and len(png_tex) > 1000


def test_mesh_tools_textures():
    import mesh_tools

    for kind in ("solid", "checker", "stripes", "dots"):
        png = mesh_tools.make_texture(kind, "#112233", "#aabbcc", 3)
        assert png[:4] == b"\x89PNG" and len(png) > 100
