"""Canonical pattern schema: dataclasses, geometry gates, Sewformer IO."""
from .canonical import SCHEMA_VERSION, Edge, Panel, Pattern, Stitch, validate_dict

__all__ = ["SCHEMA_VERSION", "Edge", "Panel", "Pattern", "Stitch", "validate_dict"]
