"""Select the experiment-tracking backend.

By default (and whenever the optional ``wandb`` package is not installed)
a local offline stub is used so that ``python train.py`` / ``inference.py``
work without an account or network access.  Install ``wandb`` and set
``SEWFORMER_USE_WANDB=1`` to log to the Weights & Biases cloud instead.
"""
import os

wb = None
USING_REAL_WANDB = False

if os.environ.get("SEWFORMER_USE_WANDB") == "1":
    try:
        import wandb as wb

        USING_REAL_WANDB = True
    except ImportError:
        print("tracking::WARNING::SEWFORMER_USE_WANDB=1 but 'wandb' is not installed; falling back to local tracking")
        wb = None

if wb is None:
    import wandb_stub as wb

__all__ = ["wb", "USING_REAL_WANDB"]
