"""Train the NeuralTailor-style model on synthetic Module-1/2 data.

Data is generated on the fly: parametric pattern -> sampled point cloud
(Module 2's sampler) -> (point cloud, canonical pattern) pair. Point
clouds are centred/scaled; 2D targets use the same COORD_SCALE.

VRAM: designed for 8 GB — batch size and point count are flags; FP16
autocast on CUDA. CPU training works for smoke-scale runs.

Honesty note: this trains from scratch on synthetic flat-panel data.
There are no pretrained NeuralTailor weights in this repo; generalization
to draped/photographed garments (NeuralTailor's original setting) would
require SewFactory+Maya simulation data or real scans.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ...dataset.generate import sample_point_cloud
from ...generator.templates import make_pattern, sample_params
from .model import (COORD_SCALE, MAX_EDGES, NeuralTailorNet, collate_targets,
                    compute_losses)


def make_batch(rng, categories, batch, n_points, device, noise=0.15):
    patterns = []
    clouds = []
    for _ in range(batch):
        cat = str(rng.choice(categories))
        pat = make_pattern(cat, rng=rng)
        # keep only taxonomy panels for supervision (generator uses them all)
        pts, _labels, normals = sample_point_cloud(pat, n_points=n_points, rng=rng, noise=noise)
        if len(pts) == 0:
            continue
        centre = pts.mean(axis=0, keepdims=True)
        scale = max(float(np.abs(pts - centre).max()), 1e-6)
        feats = np.concatenate([(pts - centre) / scale, normals], axis=1)
        clouds.append(torch.tensor(feats, dtype=torch.float32, device=device))
        patterns.append(pat)
    if not patterns:
        return None, None
    if len({c.shape[0] for c in clouds}) != 1:
        n = min(c.shape[0] for c in clouds)
        clouds = [c[:n] for c in clouds]
    feats = torch.stack(clouds)  # (B,N,6)
    targets = collate_targets(patterns, device)
    return feats, targets


def train(steps=200, batch=8, points=1024, lr=1e-3, device="cpu",
          seed=0, categories=("top", "skirt", "dress", "pants"),
          out=None, log_every=20, hidden=256):
    device = torch.device(device)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = NeuralTailorNet(hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    print(f"NeuralTailorNet params={sum(p.numel() for p in model.parameters())/1e6:.2f}M "
          f"device={device} steps={steps} batch={batch} points={points}")
    history = []
    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        feats, targets = make_batch(rng, list(categories), batch, points, device)
        if feats is None:
            continue
        opt.zero_grad()
        out_dict = model.decode_teacher_forced(model.encoder(feats), targets)
        losses = compute_losses(out_dict, targets, device)
        # stitch head loss (subsample negatives via pos_weight)
        slog = model.stitch_logits(out_dict["node_feats"])
        st_gt = targets["stitch"]
        npos = st_gt.sum().clamp(min=1)
        pos_w = torch.tensor([max(1.0, float((st_gt.numel() - npos) / npos))],
                             device=device)
        stitch_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            slog, st_gt, pos_weight=pos_w)
        total = losses["total"] + stitch_loss
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        rec = {"step": step, "loss": float(total.detach()),
               "vertex": float(losses["vertex"].detach()),
               "type": float(losses["type"].detach()),
               "stitch": float(stitch_loss.detach())}
        history.append(rec)
        if step % log_every == 0 or step == 1:
            print(f"step {step:5d} loss={rec['loss']:.4f} vertex={rec['vertex']:.4f} "
                  f"type={rec['type']:.4f} stitch={rec['stitch']:.4f} "
                  f"({time.time() - t0:.1f}s)", flush=True)
        if out and step % 50 == 0:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "taxonomy": model.taxonomy,
                        "max_edges": MAX_EDGES, "hidden": hidden,
                        "history": history,
                        "config": {"steps": steps, "batch": batch, "points": points,
                                   "lr": lr, "seed": seed,
                                   "categories": list(categories),
                                   "saved_at_step": step}}, out)
    ckpt = None
    if out:
        ckpt = {"model": model.state_dict(), "taxonomy": model.taxonomy,
                "max_edges": MAX_EDGES, "hidden": hidden,
                "history": history,
                "config": {"steps": steps, "batch": batch, "points": points,
                           "lr": lr, "seed": seed, "categories": list(categories)}}
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, out)
        print(f"saved checkpoint -> {out}")
    return {"history": history, "checkpoint": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train NeuralTailor-style model (Module 4)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--points", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default=None, help="cpu | cuda:0 (default auto)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--categories", default="top,skirt,dress,pants")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--out", default="outputs/neuraltailor/ckpt.pth")
    args = ap.parse_args(argv)
    if args.device is None:
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cats = tuple(c.strip() for c in args.categories.split(",") if c.strip())
    res = train(steps=args.steps, batch=args.batch, points=args.points, lr=args.lr,
                device=args.device, seed=args.seed, categories=cats,
                out=args.out, hidden=args.hidden)
    if res["history"]:
        first = res["history"][0]["loss"]
        last = res["history"][-1]["loss"]
        print(f"loss {first:.4f} -> {last:.4f}")
    return res


if __name__ == "__main__":
    main()
