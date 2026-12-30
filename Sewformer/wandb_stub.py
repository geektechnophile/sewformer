"""Minimal offline stand-in for the `wandb` module.

The upstream code uses wandb unconditionally (import at module level,
wb.run / wb.config / wb.log in the training loop, artifact upload for
checkpoints, ``wb.Api()`` to fetch finished-run configs).  That makes any
local run require a Weights & Biases account and network access.

This stub implements just the surface used by ``experiment.py`` and
``trainer.py`` so training/inference work fully offline.  Set the
environment variable ``SEWFORMER_USE_WANDB=1`` (and install `wandb`) to
use the real service instead; see ``tracking.py``.
"""
import os


class _CommError(RuntimeError):
    pass


class AttrDict(dict):
    """dict with attribute access, like wandb's config/summary objects."""

    def __getattr__(self, key):
        try:
            value = self[key]
        except KeyError:
            raise AttributeError(key)
        return value

    def __setattr__(self, key, value):
        self[key] = value


def _wrap(value):
    if isinstance(value, dict):
        return AttrDict({k: _wrap(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return [_wrap(v) for v in value]
    return value


class _Run(object):
    def __init__(self, name=None, project=None, config=None, run_id=None, directory=None):
        self.id = run_id
        self.name = name
        self.project = project
        self.entity = "local"
        self.config = _wrap(config or {})
        self.summary = AttrDict()
        self.step = 0
        self.resumed = False
        self.dir = directory or os.path.join("outputs", "wandb_local")
        os.makedirs(self.dir, exist_ok=True)


class _Image(object):
    def __init__(self, path_or_obj):
        self.path = str(path_or_obj)


class _Artifact(object):
    def __init__(self, name, type=None, **kwargs):
        self.name = name
        self.type = type
        self.files = []

    def add_file(self, path):
        self.files.append(str(path))

    def add_dir(self, path):
        self.files.append(str(path))


class _Api(object):
    def run(self, path):
        raise _CommError("local mode: no wandb run at %r (set SEWFORMER_USE_WANDB=1 for cloud runs)" % (path,))

    def artifact(self, name=None, **kwargs):
        raise _CommError("local mode: artifacts are stored on disk next to the run")


# module-level state, mirroring the real wandb module's globals
run = None
config = AttrDict()
apis = type("apis", (), {"CommError": _CommError})()
CommError = _CommError
_is_local_stub = True


def init(name=None, project=None, config=None, resume=None, id=None, dir=None, **kwargs):
    global run
    run = _Run(name=name, project=project, config=config, run_id=id, directory=dir)
    globals()["config"] = run.config
    if kwargs.get("anonymous") in ("allow", "must"):
        pass  # anonymity is irrelevant offline
    return run


def log(data, step=None, **kwargs):
    if run is None:
        return
    if step is not None:
        run.step = int(step)
    else:
        run.step += 1
    # keep the keys experiment.py reads back when "resuming" a local run
    for key in ("best_valid_loss", "epoch"):
        if isinstance(data, dict) and key in data:
            run.summary[key] = data[key]
    if os.environ.get("SEWFORMER_LOG_STEPS") == "1":
        printable = {k: (float(v) if hasattr(v, "item") else v) for k, v in (data or {}).items()}
        print("step %d: %s" % (run.step, printable))


def watch(*args, **kwargs):
    return None


def finish(*args, **kwargs):
    return None


def restore(*args, **kwargs):
    raise RuntimeError("local mode: cannot restore files from wandb cloud")


def _noop_artifact_log(*args, **kwargs):
    return None


# names used by experiment.py
Image = _Image
Artifact = _Artifact
Api = _Api
