"""Train / evaluate Sewformer.

Single-process (default, works on CPU or one GPU)::

    python train.py -c configs/train.yaml

Multi-GPU via torchrun::

    torchrun --standalone --nnodes=1 --nproc_per_node=N train.py -c configs/train.yaml --distributed

Evaluate a trained checkpoint on the validation/test splits::

    python train.py -c configs/test.yaml -t

Experiment tracking is local/offline by default; set
``SEWFORMER_USE_WANDB=1`` (with the ``wandb`` package installed) to log
to Weights & Biases instead.  See ReadMe.md for the expected SewFactory
dataset layout ("system.json" paths).
"""
from pathlib import Path
import argparse
import copy
import numpy as np

import torch
import torch.nn as nn
import torch.distributed as dist

import yaml
from pprint import pprint

# My modules
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
_PKG_PATH = os.path.join(_REPO_ROOT, "SewFactory", "packages")
for _p in (_PKG_PATH, _HERE):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import customconfig
import data
import models
from metrics.eval_detr_metrics import eval_detr_metrics
from trainer import TrainerDetr
from experiment import ExperimentWrappper, load_checkpoint_file, strip_module_prefix


def get_values_from_args():
    """command line arguments"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', help='YAML configuration file', type=str, default='configs/train.yaml')
    parser.add_argument('--test-only', '-t', action='store_true', default=False)
    parser.add_argument('--local_rank', default=0)
    parser.add_argument('--distributed', action='store_true', default=False,
                        help='use DistributedDataParallel (launch via torchrun). '
                             'Auto-enabled when WORLD_SIZE>1.')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='checkpoint path for --test-only (overrides NN.pre-trained; '
                             'also honours $SEWFORMER_CHECKPOINT and system.json "checkpoint")')
    parser.add_argument('--device', type=str, default=None,
                        help='e.g. cpu, cuda:0 (default: cuda if available, else cpu)')
    parser.add_argument('--epochs', type=int, default=None, help='override trainer.epochs (smoke tests)')
    parser.add_argument('--batch-size', type=int, default=None, help='override trainer.batch_size')
    parser.add_argument('--num-workers', type=int, default=None, help='override trainer.num_workers')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    return config, args


def main():
    np.set_printoptions(precision=4, suppress=True)
    config, args = get_values_from_args()

    trainer_cfg = config.setdefault('trainer', {})
    if args.epochs is not None:
        trainer_cfg['epochs'] = args.epochs
    if args.batch_size is not None:
        trainer_cfg['batch_size'] = args.batch_size
    if args.num_workers is not None:
        trainer_cfg['num_workers'] = args.num_workers
    trainer_cfg.setdefault('num_workers', 0)

    _system_path = './system.json' if os.path.exists('./system.json') else os.path.join(_HERE, 'system.json')
    system_info = customconfig.Properties(_system_path)

    def _resolve_local(path):
        if not path or os.path.isabs(path) or os.path.exists(path):
            return path
        candidate = os.path.join(_HERE, path)
        return candidate if os.path.exists(candidate) else path

    datasets_path = _resolve_local(system_info['datasets_path'])
    if not datasets_path or not os.path.isdir(datasets_path):
        raise SystemExit(
            "train.py::Error::datasets_path %r (from system.json) is not a directory.\n"
            "Point it at the unpacked SewFactory dataset and set sim_root to the "
            "matching rendered-image root. See ReadMe.md, 'Training', for the "
            "expected layout (or run make_smoke_dataset.py for a tiny local dataset)." % (datasets_path,))

    # ---- distributed setup (opt-in; single process by default) ----
    world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    use_ddp = args.distributed or world_size > 1
    rank = 0
    device = None
    if use_ddp:
        backend = 'nccl' if torch.cuda.is_available() else 'gloo'
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        if backend == 'nccl':
            torch.cuda.set_device(rank)
            device = torch.device("cuda:{}".format(rank))
        else:
            device = torch.device("cpu")
        trainer_cfg['multiprocess'] = True
        print(f"INFO::{__file__}::DDP run on rank {rank}/{world_size} ({backend})")
    else:
        trainer_cfg['multiprocess'] = False
        if args.device:
            device = torch.device(args.device)
        else:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # keep the trainer's own device selection in sync with --device
        trainer_cfg['devices'] = [device.index or 0] if device.type == 'cuda' else []

    if args.test_only:
        # stitch losses / metrics use epoch=-1 semantics in evaluation code
        config.setdefault("NN", {}).setdefault("loss", {})["lepoch"] = -1
        if args.checkpoint:
            config.setdefault("NN", {})["pre-trained"] = os.path.expanduser(args.checkpoint)

    experiment = ExperimentWrappper(config, system_info['wandb_username'], no_sync=False)

    # Dataset class
    data_class = getattr(data, config['dataset']['class'])
    sim_root = _resolve_local(system_info.get('sim_root')) or datasets_path
    dataset = data_class(datasets_path, sim_root, config['dataset'],
                         gt_caching=True, feature_caching=False)

    trainer = TrainerDetr(
            config['trainer'], experiment, dataset, config.get('data_split') or {},
            with_norm=True, with_visualization=config['trainer'].get('with_visualization', False))
    trainer.init_randomizer()

    # --- Model ---
    model, criterion = models.build_model(config)
    model_without_ddp = model
    model = model.to(device)
    criterion = criterion.to(device)

    step_trained = config.get("NN", {}).get("step-trained")
    if step_trained and os.path.exists(step_trained):
        ckpt = load_checkpoint_file(step_trained, device)
        state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        model_without_ddp.load_state_dict(strip_module_prefix(state))
        print("Train::Info::Load Pre-step-trained model: {}".format(step_trained))

    if use_ddp:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index] if device.type == 'cuda' else None,
            find_unused_parameters=True)
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Train::Info::Number of params: {n_parameters} (device: {device})')

    if not args.test_only:
        trainer.fit(model, model_without_ddp, criterion, rank, config)
    else:
        from experiment import checkpoint_candidates
        pretrained = config.get("NN", {}).get("pre-trained")
        resolved = [c for c in checkpoint_candidates(config, explicit=args.checkpoint) if os.path.exists(c)]
        if not resolved:
            raise SystemExit(
                "Train::Error: no checkpoint found for test-only mode. Searched: "
                + ", ".join(checkpoint_candidates(config, explicit=args.checkpoint))
                + ". Set --checkpoint PATH, $SEWFORMER_CHECKPOINT, or \"checkpoint\" in system.json "
                  "(e.g. ~/ai-space/my-sewformer/hugging-asset/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth).")
        pretrained = resolved[0]
        print("Train::Info::Using checkpoint: {}".format(pretrained))
        ckpt = load_checkpoint_file(pretrained, device)
        state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        model_without_ddp.load_state_dict(strip_module_prefix(state))
        print("Train::Info::Loaded pre-trained model: {}".format(pretrained))

    # --- Final evaluation (rank 0 / single process) ---
    if rank == 0:
        datawrapper = trainer.datawraper
        eval_model = model_without_ddp if use_ddp else model
        if not args.test_only and experiment._best_checkpoint_path and os.path.exists(experiment._best_checkpoint_path):
            ckpt = load_checkpoint_file(experiment._best_checkpoint_path, device)
            state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
            eval_model.load_state_dict(strip_module_prefix(state))
            print("Train::Info::Loaded best local checkpoint for final evaluation")
        for section in ('validation', 'test'):
            loader = datawrapper.get_loader(section) if datawrapper is not None else None
            if loader is None or len(loader) == 0:
                print(f"Train::Info::skipping {section} evaluation (no loader / empty split)")
                continue
            final_metrics, _, _ = eval_detr_metrics(eval_model, criterion, datawrapper, rank, section)
            experiment.add_statistic(f'{section}_on_best', final_metrics, log=f'{section} metrics')
            pprint(final_metrics)


if __name__ == '__main__':
    main()
