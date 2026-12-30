# Local-deployment audit — issues found & fixed

Task 1 asked for the whole repository to be checked first (instead of fixing
failures one by one) and then made deployable locally. This document records
the audit of every Python module in `Sewformer/` and the SewFactory packages
it depends on, what was broken, and what changed. The reference points are
the paper ([arXiv:2311.04218v1](https://arxiv.org/abs/2311.04218v1)), the
checkpoint on HuggingFace (`liulj/sewformer`, 551 MB,
`Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth`) and the dataset
(`liulj/sewfactory`, ~290 GB total).

## How it was verified

This sandbox has no GPU and cannot reach HuggingFace, so verification used:

- a CPU PyTorch 2.5.1 / torchvision 0.20.1 venv (Python 3.11);
- a randomly-initialised checkpoint saved in the trainer's
  `{'model_state_dict': ..., 'epoch': ..., 'optimizer_state_dict': ...}`
  format, to exercise checkpoint loading/saving/pattern serialisation
  end-to-end (predictions are meaningless with random weights — with the
  official checkpoint the same code path produces the paper's results);
- a 12-sample smoke dataset built by `Sewformer/scripts/make_smoke_dataset.py`
  from the repo's own SewFactory templates, in the exact layout
  `GarmentDetrDataset` expects, for a full 1-epoch CPU training run +
  validation/test evaluation;
- `Sewformer/tests/test_local_smoke.py` (8 tests, all passing).

Verified working after the fixes: model build + forward on CPU, DeepFashion
and "real image" inference (JSON + PNG + input copy per image), SewFactory
evaluation (`-t sewfactory`, incl. `--unseen`), one full training epoch with
local checkpoint saving, `train.py -t` checkpoint evaluation, running from
the repo root as well as from `Sewformer/`, and a clear error message when
the checkpoint is missing.

Not verified here (needs your machine): inference quality with the official
551 MB checkpoint, GPU training speed/memory, and the Maya simulation path.

## Critical blockers (nothing ran at all)

1. **`train.py` contained an unconditional `pdb.set_trace()`** — every
   training/test run stopped at a debugger prompt. Removed.
2. **sys.path was off by one directory** in `train.py`, `inference.py` and
   `data/dataset.py` (`<parent-of-repo>/SewFactory/packages` instead of
   `<repo>/SewFactory/packages`), so `import customconfig` failed
   immediately (reproduced). Path resolution is now derived from `__file__`
   and works from any cwd.
3. **`ExperimentWrappper.load_detr_dataset/load_dataset` called
   `GarmentDetrDataset(root, data_config_dict, ...)`** — the config dict
   landed in the `sim_root` slot and the required `start_config` argument
   was missing (`TypeError`). Inference always went through this helper, so
   inference was broken out of the box. Fixed, with an explicit `sim_root`
   parameter.
4. **`configs/test.yaml` has no `experiment.is_training` key**, but
   `ExperimentWrappper.__init__` read it unconditionally (`KeyError`).
   Now `.get(...)`, and the key was added to the yaml.
5. **wandb was a hard dependency of every entry point** (`import wandb` at
   module level in `experiment.py`/`trainer.py`, cloud calls in
   `last_best_validation_loss`, `wb.run.step`, artifact upload for every
   checkpoint, anonymous cloud init). Local runs now use an offline stub
   (`tracking.py`/`wandb_stub.py`); setting `SEWFORMER_USE_WANDB=1` with
   `wandb` installed restores cloud tracking. Checkpoints are always also
   written to `<local_dir>/checkpoints/` locally.
6. **CUDA/nccl were hard-coded**: `train.py` always called
   `dist.init_process_group('nccl')` + `torch.cuda.set_device` (even for
   `torchrun ... --nproc_per_node=1`), and model building did
   `torch.device(trainer.devices[0])`. Training is now single-process by
   default on CPU-or-GPU; DDP is opt-in via `--distributed` (auto on
   `WORLD_SIZE>1`).

## Inference-path bugs

7. `inference.py` referenced `args.unseen`, which the argument parser never
   defined — the `sewfactory` mode crashed with `AttributeError`. Added
   `--unseen` (plus `--checkpoint`, `--device`, `--batch-size`,
   `--max-images`).
8. `load_detr_model` wrapped the model in `nn.DataParallel(device_ids=['cpu'])`
   (invalid on CPU machines) and loaded checkpoints without
   `map_location`/prefix handling. Now: single-device model, `module.`
   prefix stripping, `weights_only=False` load (needed on torch ≥ 2.6 for
   trainer checkpoints), and a shape-mismatch error that names the likely
   cause.
9. Real-image inference forced construction of a full `GarmentDetrDataset`
   over the SewFactory root just to get the panel classifier/standardisation
   stats. Added `GarmentDetrDataset.for_inference(config)` — no dataset scan.
10. `load_source_appearance` / `DeepFashionDataset` swapped width/height
    (`h, w = img.size`) and mis-padded non-square images (used the
    non-existent/misused `T.Pad`). Replaced with a `pad_to_square` helper
    based on `PIL.ImageOps.expand`.
11. Inference never called `model.eval()`/`torch.no_grad()` (dropout stayed
    active — non-deterministic predictions). Fixed.
12. `save_prediction_single` referenced `final_dir` before assignment when
    serialisation failed (`UnboundLocalError`). Fixed; serialisation
    failures are now reported but don't crash the batch, and the input
    image copy is guarded.
13. The "real" branch called the model with `return_stitches=True`, whose
    similarity matrix covers only the top-56 edges, which then crashed /
    mismatched in stitch recovery (350-dim free-edge mask vs 56×56 matrix).
    Inference now uses the full similarity matrix like the DeepFashion path.
14. `GarmentDETRv6.forward` selected stitch edges with
    `torch.argsort(... )[:, :k]` — the *ascending* order, i.e. the
    **least** stitch-like edges. Fixed to `descending=True`.
15. `prediction_to_stitches` returned transposed shapes depending on the
    stitch count (wrong when exactly 2 stitches), masked rows/columns
    asymmetrically (`-inf` vs `0`), and assumed a fixed-size
    similarity/free-mask pairing. Rewritten to a canonical `(2, N)` output
    with symmetric masking and batched input support; `pattern_from_tensors`
    now also accepts `(N, 2)` and skips `-1` GT padding.
16. `_pred_to_pattern` mutated the caller's prediction dict in place
    (tensor → numpy), breaking re-use. It now works on a copy.

## Training-path bugs

17. The **training DataLoader had no `collate_fn`** (validation/test did),
    so per-sample `label_indices` edge offsets were never applied and the
    default collate was fed ragged/string fields. One robust `collate_fn`
    is now used for every loader, with `num_workers` configurable
    (default 0 — the hard-coded 12 broke small/Windows machines;
    `pin_memory` only when CUDA is present).
18. `TrainerDetr._fit_loop_without_matcher` read epochs/best-loss from the
    wandb cloud (`wb.config.trainer[...]`, `Api().run(...)`) — crashed
    offline. It now reads `self.setup` (the yaml config) and the local
    tracking summary.
19. Base `Trainer._start_experiment` assumed a DDP-wrapped model
    (`model.module`) — crashed single-process training. Guarded with
    `getattr(model, 'module', model)` (same in the base fit loop).
20. `train.py -t` (test-only) wrote to `config["loss"]["lepoch"]`
    (nonexistent key) and never actually loaded the pre-trained checkpoint
    it checked for. Rewritten: load checkpoint, then evaluate.
21. `GarmentDetrDataset.__getitem__` crashed when a sample's SMPL pose file
    was absent (even though the criterion already handles a missing
    `smpl_joints` key). Missing/unparseable pose files are now skipped.
22. `split_pos_neg_pairs` asserted ≥1000 negative pairs (crash on small
    patterns) and produced variable-size negatives that couldn't collate.
    Negatives are now padded/truncated to a fixed size; the empty-positive
    case returns an empty index set and `StitchLoss` returns no loss
    instead of NaNs.
23. `RealisticDatasetDetrWrapper.get_data_lists` wrote
    `./data_configs/data_split.json` (directory didn't exist) and called
    `get_item_infos` (which requires `data_props.json`) for every sample
    on every split. The directory is created, IO failures are tolerated,
    and `get_item_infos` falls back gracefully when `data_props.json` is
    absent. `get_real_test_ids` also guarded `None` subsets/batch sizes.
24. `_load_spec_dict`/`_read_pattern` path handling (`gt_folder + "/..."`)
    replaced with `os.path.join`; an empty dataset now fails with an
    explicit layout message instead of a silent size-0 dataset.
25. `save_prediction_batch` crashed with `KeyError` on `gt_cached[...]`
    when GT caching was off and on missing input images/spec files. All
    copies are now guarded (local smoke training with visualisation
    relies on this).
26. `Warmup` scheduler import (`_LRScheduler`) updated for newer torch;
    `GradualWarmupScheduler` behaviour is unchanged.

## Model / loss bugs

27. **`slef.dropout` typo** in `TransformerDecoderLayer.forward_post` —
    the post-norm path raised `NameError`. It was latent because the
    configs use `pre_norm: True`. Fixed (covered by a new test).
28. `build_position_encoding` used `args.position_embedding` (attribute
    access on a dict) in the learned-embedding branch. Fixed.
29. `backbone.py` used the removed `pretrained=` kwarg of torchvision
    model builders; now tries `weights=None` with fallback.
30. Panel-query count came from `dataset.max_pattern_len`, which is only
    correct if a dataset was constructed first (it overwrites it with
    `len(PanelClasses)` = 23). The builder now derives it from
    `panel_classification` directly, so checkpoint shapes always match —
    note `NN.num_queries: 25` in the yamls is unused dead config (the
    model has 23 panel queries + 22 SMPL-joint queries).
31. `SetCriterionWithOutMatcher.prediction_stitch_rp` parsed
    `classification_report` text positionally and crashed on degenerate
    label sets; `set_precision_recall` could divide by zero. Both guarded
    (`zero_division=0`, try/except per sample, epsilon denominators).
32. `ComposedPatternLoss` required `dataset.standardize` to exist and
    assumed every GT value was a tensor; `entmax` was imported
    unconditionally although only the optional segmentation loss needs it.
    Defaults are provided, GT device moves are tensor-guarded, and the
    entmax import is optional.
33. `PanelVertsL2`/`NumbersInPanelsAccuracies` divided by zero when a
    batch had no valid panels / no correct panel counts. Guarded.
34. `models/utils/misc.py` `synchronize_between_processes` hard-coded
    `device='cuda'` (distributed-only helper). Now uses the current
    device. (`all_gather`/`reduce_dict` remain CUDA-oriented — they are
    only used under DDP.)

## Data / pattern-conversion bugs

35. `pattern_converter.pattern_as_tensors` used `np.int` (removed in
    NumPy ≥ 1.24). Fixed to `np.int64`.
36. `multi_pattern_as_tensors` accumulated the stitch offset with the
    loop variable `idx` (`cur_num_stitches += idx + 1`), which is wrong
    (and undefined) for zero-stitch patterns, and crashed on empty stitch
    tags. Fixed to a running count with empty guards.
37. `panel_from_numeric` fed possibly non-unit predicted quaternions to
    scipy; now normalised (zero → identity).
38. Pattern PNG serialisation required `svgwrite` + `svglib` +
    `reportlab` + `cairosvg` (system cairo) and crashed without them —
    `reportlab` wasn't even in `requirements.txt`. The dependency stack
    is now optional: JSON is always written, SVG/PNG when available, and
    a matplotlib PNG fallback otherwise. Panel vertices were also
    truncated to `int` when drawing; now float.
39. `customconfig.Properties` imported `psutil` unconditionally (not in
    requirements) and lacked a `.get()`. Both fixed.
40. `transforms.Normalize` referenced an undefined variable (`image`
    instead of `img`); `_dict_to_tensors` used `torch.from_numpy` on
    possibly read-only arrays. Fixed. The `make_image_transforms`
    function referenced by `wrapper.predict_single` was commented out;
    restored as an alias of the training pipeline.
41. `dataset.py`'s `__main__` demo still had a `pdb.set_trace()` and stale
    config paths; the stray breakpoint in `pattern/wrappers.py` was
    removed too. (Remaining `pdb` mentions are in comments / Maya-only
    files.)

## Config / dependency fixes

42. `requirements.txt` was missing packages the code imports
    (`scikit-learn`, `PyYAML`, `Pillow`, `psutil`, `packaging`) and listed
    unused ones (`numba`, `protobuf`, `pytz`, `opencv` via conda).
    Rewritten: torch/torchvision installed separately (matrix depends on
    CUDA), core deps lean, `wandb` and the SVG stack optional/commented.
43. `environment.yaml`: dropped unused `torchaudio`/`opencv`, documented
    as the optional conda alternative to the tested pip route.
44. `system.json` contained literal placeholder strings
    (`"path to the sewfactory"`). It now defaults to `./data/sewfactory`
    + `./data/sewfactory_sim` (relative to `Sewformer/`), which
    `train.py` validates with a helpful error.
45. `configs/train.yaml`/`test.yaml`: added `trainer.num_workers`
    (0 = portable default) and `is_training: False` to test.yaml;
    `multiprocess` is set by `train.py` rather than the yaml.
46. `.gitignore` now covers checkpoints, outputs, local tracking dirs,
    the venv, and generated smoke-data folders.

## Paper ↔ code notes (behaviour preserved, worth knowing)

- **Image size**: configs say `img_size: 1024`, but the pipeline actually
  does `Resize(512) → CenterCrop(400) → Resize(384)` and inference pads to
  square then resizes to 384×384 — that is what the checkpoint was trained
  with, so it is preserved. `img_size` is currently unused config.
- **Panel queries**: 23 condensed panel classes
  (`panel_classes_condenced.json`), not `NN.num_queries: 25`. Panels are
  ordered by class (no DETR-style bipartite matcher — `without_matcher`),
  with optional origin/order-invariant losses in the criterion.
- **Losses**: shape (MSE on edges, incl. the "aug" centre-point
  representation when present) + loop + rotation (quaternion) +
  translation, plus edge classification (focal) and a contrastive
  stitch-similarity CE over ground-truth stitched edges during training;
  the 22-joint × 6D SMPL pose is an auxiliary output supervised when pose
  files are present. This matches the paper's two-level design
  (panel transformer → edge transformer).
- **EmptyPanels**: panels whose edges are all ~0 after un-standardisation
  are dropped when converting predictions back to patterns — with a
  *randomly initialised* model almost every panel survives as a sliver;
  with the trained checkpoint, empty panels are correctly suppressed.

## Deliberately not changed

- `SewFactory/data_generator/` and `SewFactory/packages/mayaqltools/` are
  Autodesk Maya (Windows, Python 2.7-era, `mayapy`, Qualoth/Arnold)
  tooling for *generating* SewFactory / simulating predictions. They
  cannot run on plain Linux/macOS CPython and are not needed for
  inference or training; they were audited at the import level only.
- `SewFactory/packages/pattern/core.py` keeps its Maya/Python-2-compatible
  structure except where the Python-3 path needed fixes.
- The exact stitch-recovery heuristic (greedy max-similarity matching
  over predicted stitched edges) and all loss weights/thresholds are
  unchanged from upstream.
- `data/human_body_prior/` (SMPL body model) is imported by the dataset
  but unused on the running path; left as-is.

## Addendum: configurable local checkpoint path

Checkpoint location is no longer tied to `assets/ckpts/` (or any single
hardcoded path). `experiment.checkpoint_candidates()` resolves, in order:
`--checkpoint` CLI flag → `$SEWFORMER_CHECKPOINT` → `"checkpoint"` key in the
machine-local `Sewformer/system.json` → `NN.pre-trained` in the yaml →
`assets/ckpts/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth`.
`~` is expanded everywhere. The shipped `system.json` points at
`~/ai-space/my-sewformer/hugging-asset/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth`;
edit that one line for your machine (or use the flag/env var instead).

## Addendum 2: CUDA device mismatch in stitch post-processing (found on first GPU run)

First real-GPU deployment of the service returned HTTP 500 on every
`/predict`: `RuntimeError: expected self and mask to be on the same
device, but got mask on cpu and self on cuda:0` in
`GarmentDetrDataset.prediction_to_stitches` (`data/dataset.py`). The
free-edge mask was built with `.cpu()` and then used in `masked_fill`
against the (CUDA) similarity matrix — invisible in CPU-only testing,
fatal on GPU. The model forward itself was fine; only this CPU-bound
post-processing assumed CPU tensors.

Fixes:

- `prediction_to_stitches`: both inputs normalised via `torch.as_tensor`
  (tensor or array, any device), and the keep-mask is built on
  `similarity.device`. The greedy loop already moved to CPU via
  `torch.triu(...cpu())`.
- `_get_norm_stats`: `torch.zeros(1)` → `torch.zeros_like(tmin)` (same
  latent pattern in a training-stats helper).
- `service.py`: unexpected prediction failures now return a JSON 500
  (`{"detail": "prediction failed: ..."}`) with the traceback still
  logged server-side, instead of a bare "Internal Server Error".

Regression coverage: `test_prediction_to_stitches_mixed_input_types`
(mixed tensor/array inputs; the exact CUDA mismatch cannot be
reproduced on CPU-only machines and was verified by the reporter on
GPU after the fix).
