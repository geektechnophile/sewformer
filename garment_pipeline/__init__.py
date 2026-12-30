"""garment_pipeline: unified garment-pattern pipeline (Modules 1-5).

1. schema + generator  — canonical pattern schema & parametric templates
2. dataset             — synthetic data + simulation bridge (SewFactory style)
3. models/sewformer    — single-image -> pattern (real repo Sewformer)
4. models/neuraltailor — point cloud -> pattern (NeuralTailor-style)
5. eval + exporters    — unified validation metrics & SVG/DXF/PNG/JSON IO

CLI: ``python -m garment_pipeline <subcommand> ...`` (see cli.py).
"""
__version__ = "1.0.0"
__all__ = ["__version__"]
