"""Unified CLI for the garment pipeline.

Subcommands (each module is also usable standalone via its own main):

    garment-pattern   Module 1: parametric pattern generation
    garment-dataset   Module 2: synthetic dataset + simulation bridge
    garment-image     Module 3: image -> pattern (real Sewformer adapter)
    garment-points    Module 4: point cloud -> pattern (NeuralTailor-style)
    garment-train-nt  Module 4 training (synthetic, from scratch)
    garment-validate  Module 5: geometry gates on a canonical pattern
    garment-export    Module 1/5: SVG/DXF/PNG/JSON export
    garment-eval      Module 5: prediction vs ground-truth metrics

VRAM flags: --batch / --points (Module 4), --device / --no-amp (Module 3),
--points/--n (Module 2). On an 8 GB RTX 4070: Module 3 inference fits in
~1-2 GB; Module 4 training at batch 8 x 2048 points fits comfortably.
"""
import argparse
import json
import sys
from pathlib import Path


def _cmd_pattern(args):
    import numpy as np
    from .generator.templates import make_pattern
    params = None
    if args.params:
        params = json.loads(Path(args.params).read_text()) if Path(args.params).exists() \
            else json.loads(args.params)
    rng = np.random.default_rng(args.seed) if args.random else None
    pat = make_pattern(args.category, params=params, rng=rng,
                       seam_allowance=args.seam_allowance)
    rep = pat.validate()
    if args.out:
        pat.save(args.out)
        print(f"wrote {args.out}: {len(pat.panels)} panels, {len(pat.stitches)} stitches, valid={rep['valid']}")
    else:
        print(json.dumps(pat.to_dict(), indent=1))
    return pat


def _cmd_validate(args):
    from .schema.canonical import Pattern
    pat = Pattern.load(args.pattern)
    rep = pat.validate(tol=args.tol, seam_tol=args.seam_tol)
    print(json.dumps(rep, indent=1))
    return rep


def _cmd_export(args):
    from .exporters.writers import export_pattern
    from .schema.canonical import Pattern
    pat = Pattern.load(args.pattern)
    data, _mt, fn = export_pattern(pat, args.format)
    out = Path(args.out) if args.out else Path(fn)
    out.write_bytes(data)
    print(f"wrote {out} ({len(data)} bytes, format={args.format})")
    return out


def _cmd_eval(args):
    from .eval.metrics import evaluate_files
    m = evaluate_files(args.pred, args.gt, tol=args.tol, seam_tol=args.seam_tol)
    text = json.dumps(m, indent=1)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return m


def build_parser():
    p = argparse.ArgumentParser(prog="garment_pipeline",
                                description="Unified garment pattern pipeline (Modules 1-5)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("generate-pattern", help="Module 1: parametric pattern")
    pp.add_argument("--category", required=True,
                    choices=["top", "skirt", "dress", "pants", "sleeve", "collar"])
    pp.add_argument("--params", default=None, help="JSON params dict or path to JSON file")
    pp.add_argument("--random", action="store_true", help="sample randomized params")
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--seam-allowance", type=float, default=0.0)
    pp.add_argument("--out", default=None)
    pp.set_defaults(func=_cmd_pattern)

    pd = sub.add_parser("generate-dataset", help="Module 2: synthetic dataset")
    pd.add_argument("--out", required=True)
    pd.add_argument("--n", type=int, default=100)
    pd.add_argument("--seed", type=int, default=0)
    pd.add_argument("--categories", default=None)
    pd.add_argument("--sewfatory-frac", type=float, default=0.3)
    pd.add_argument("--points", type=int, default=4096)
    pd.add_argument("--no-render", action="store_true")
    pd.set_defaults(func=lambda a: _delegate_dataset(a))

    pi = sub.add_parser("predict-image", help="Module 3: Sewformer image -> pattern")
    pi.add_argument("image")
    pi.add_argument("--out", default=None)
    pi.add_argument("--checkpoint", default=None)
    pi.add_argument("--config", default="configs/test.yaml")
    pi.add_argument("--device", default=None)
    pi.add_argument("--no-amp", action="store_true")
    pi.add_argument("--snap-tol", type=float, default=1.0)
    pi.add_argument("--symmetrize", action="store_true")
    pi.add_argument("--spec-out", default=None)
    pi.set_defaults(func=lambda a: _delegate_image(a))

    ppo = sub.add_parser("predict-points", help="Module 4: point cloud -> pattern")
    ppo.add_argument("cloud")
    ppo.add_argument("--checkpoint", required=True)
    ppo.add_argument("--out", default=None)
    ppo.add_argument("--device", default=None)
    ppo.add_argument("--presence-threshold", type=float, default=0.5)
    ppo.set_defaults(func=lambda a: _delegate_points(a))

    ptn = sub.add_parser("train-neuraltailor", help="Module 4: train on synthetic data")
    ptn.add_argument("--steps", type=int, default=200)
    ptn.add_argument("--batch", type=int, default=8)
    ptn.add_argument("--points", type=int, default=1024)
    ptn.add_argument("--lr", type=float, default=1e-3)
    ptn.add_argument("--device", default=None)
    ptn.add_argument("--seed", type=int, default=0)
    ptn.add_argument("--categories", default="top,skirt,dress,pants")
    ptn.add_argument("--hidden", type=int, default=256)
    ptn.add_argument("--out", default="outputs/neuraltailor/ckpt.pth")
    ptn.set_defaults(func=lambda a: _delegate_train(a))

    pv = sub.add_parser("validate", help="Module 5: geometry gates")
    pv.add_argument("pattern")
    pv.add_argument("--tol", type=float, default=0.5)
    pv.add_argument("--seam-tol", type=float, default=1.5)
    pv.set_defaults(func=_cmd_validate)

    pe = sub.add_parser("export", help="Export pattern SVG/DXF/PNG/JSON")
    pe.add_argument("pattern")
    pe.add_argument("--format", default="svg", choices=["svg", "dxf", "png", "json"])
    pe.add_argument("--out", default=None)
    pe.set_defaults(func=_cmd_export)

    pev = sub.add_parser("evaluate", help="Module 5: pred vs ground-truth metrics")
    pev.add_argument("pred")
    pev.add_argument("gt")
    pev.add_argument("--tol", type=float, default=0.5)
    pev.add_argument("--seam-tol", type=float, default=1.5)
    pev.add_argument("--out", default=None)
    pev.set_defaults(func=_cmd_eval)
    return p


def _forward(args, mapping):
    argv = []
    for opt, val in mapping:
        if isinstance(val, bool):
            if val:
                argv.append(opt)
        elif val is not None:
            argv += [opt, str(val)]
    return argv


def _delegate_dataset(a):
    from .dataset.generate import main as m
    return m(_forward(a, [("--out", a.out), ("--n", a.n), ("--seed", a.seed),
                          ("--categories", a.categories),
                          ("--sewfatory-frac", a.sewfatory_frac),
                          ("--points", a.points),
                          ("--no-render", a.no_render)]))


def _delegate_image(a):
    from .models.sewformer.adapter import main as m
    argv = [a.image] + _forward(a, [("--out", a.out), ("--checkpoint", a.checkpoint),
                                   ("--config", a.config), ("--device", a.device),
                                   ("--no-amp", a.no_amp),
                                   ("--snap-tol", a.snap_tol),
                                   ("--symmetrize", a.symmetrize),
                                   ("--spec-out", a.spec_out)])
    return m(argv)


def _delegate_points(a):
    from .models.neuraltailor.predict import main as m
    argv = [a.cloud] + _forward(a, [("--checkpoint", a.checkpoint), ("--out", a.out),
                                    ("--device", a.device),
                                    ("--presence-threshold", a.presence_threshold)])
    return m(argv)


def _delegate_train(a):
    from .models.neuraltailor.train import main as m
    return m(_forward(a, [("--steps", a.steps), ("--batch", a.batch),
                           ("--points", a.points), ("--lr", a.lr),
                           ("--device", a.device), ("--seed", a.seed),
                           ("--categories", a.categories),
                           ("--hidden", a.hidden), ("--out", a.out)]))


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(0 if main() is None else 0)
