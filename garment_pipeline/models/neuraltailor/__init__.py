"""Module 4: 3D point cloud -> 2D pattern (NeuralTailor-style)."""
from .model import (MAX_EDGES, PANEL_TAXONOMY, NeuralTailorNet,
                    collate_targets, compute_losses)

__all__ = ["MAX_EDGES", "PANEL_TAXONOMY", "NeuralTailorNet",
           "collate_targets", "compute_losses"]
