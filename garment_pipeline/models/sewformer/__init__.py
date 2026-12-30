"""Module 3: single-image -> 2D pattern + stitch recovery (Sewformer adapter)."""
from .adapter import (load_model, postprocess, predict_pattern, predict_spec,
                      repair_stitches, snap_loops, symmetrize)

__all__ = ["load_model", "postprocess", "predict_pattern", "predict_spec",
           "repair_stitches", "snap_loops", "symmetrize"]
