"""Build a tiny SewFactory-layout dataset for local smoke tests.

The full SewFactory dataset on HuggingFace (~290 GB) is impractical for a
first local run.  This script assembles a handful of garment folders from
the pattern templates that ship in ``SewFactory/meta_infos/Patterns`` plus
the sample renders in ``assets/data/synth_images``, in exactly the layout
``GarmentDetrDataset`` expects::

    <out>/garments/<garment>/
        renders/<img>.png                 (filenames only; images live in sim root)
        static/spec_config.json
        static/static__body_info.json      {"trans": [0,0,0], "pose": [[0,0,0]] x 24}
        static/<template>_specification.json
        poses/<prefix>__body_info.json     {"pose": [[0,0,0]] x 24}
        data_props.json                    (optional metadata)
    <out>/images/<garment>/<img>.png       (the actual rendered images)

Usage::

    cd Sewformer
    python scripts/make_smoke_dataset.py --out ./data/smoke
    # then point system.json at it:
    #   "datasets_path": "./data/smoke/garments",
    #   "sim_root":      "./data/smoke/images"
    python train.py -c configs/local_smoke.yaml
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEWFORMER_DIR = os.path.dirname(HERE)
REPO_ROOT = os.path.dirname(SEWFORMER_DIR)

# template name -> source json under SewFactory/meta_infos/Patterns
TEMPLATES = {
    "tee": "basic tee/tee.json",
    "tee_sleeveless": "basic tee/tee_sleeveless.json",
    "dress_sleeveless": "combos/dress_sleeveless.json",
    "pants_straight_sides": "pants/pants_straight_sides.json",
    "wb_pants_straight": "pants/wb_pants_straight.json",
    "skirt_4_panels": "skirts/skirt_4_panels.json",
}

ZERO_POSE = [[0.0, 0.0, 0.0]] * 24


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="./data/smoke", help="output root (garments/ and images/ are created inside)")
    parser.add_argument("--images-per-garment", type=int, default=2)
    args = parser.parse_args()

    out = os.path.abspath(args.out)
    garments_root = os.path.join(out, "garments")
    images_root = os.path.join(out, "images")

    synth_dir = os.path.join(SEWFORMER_DIR, "assets", "data", "synth_images")
    synth_images = sorted(
        os.path.join(synth_dir, fn) for fn in os.listdir(synth_dir) if fn.lower().endswith(".png"))
    if not synth_images:
        raise SystemExit(f"No sample render images found in {synth_dir}")
    patterns_root = os.path.join(REPO_ROOT, "SewFactory", "meta_infos", "Patterns")

    for template_name, rel_path in TEMPLATES.items():
        src_spec = os.path.join(patterns_root, rel_path)
        if not os.path.exists(src_spec):
            print(f"skip {template_name}: template not found at {src_spec}")
            continue
        folder = f"{template_name}_smoke000"
        g_dir = os.path.join(garments_root, folder)
        static_dir = os.path.join(g_dir, "static")
        renders_dir = os.path.join(g_dir, "renders")
        poses_dir = os.path.join(g_dir, "poses")
        img_dir = os.path.join(images_root, folder)
        for d in (static_dir, renders_dir, poses_dir, img_dir):
            os.makedirs(d, exist_ok=True)

        # spec file: GarmentDetrDataset derives the template name from the
        # basename by dropping the last "_"-separated component, so the
        # file must be named "<template>_specification.json".
        spec_name = f"{template_name}_specification.json"
        shutil.copy2(src_spec, os.path.join(static_dir, spec_name))
        write_json(os.path.join(static_dir, "spec_config.json"),
                   {folder: {"spec": spec_name, "delta": [0, 0, 0]}})
        write_json(os.path.join(static_dir, "static__body_info.json"),
                   {"trans": [0, 0, 0], "pose": ZERO_POSE})
        write_json(os.path.join(g_dir, "data_props.json"), {
            "body_path": "",
            "body": {"name": "smoke_pose.fbx"},
            "garments": {"config": {"pattern_specs": {folder: spec_name}}},
        })

        for i in range(args.images_per_garment):
            src_img = synth_images[i % len(synth_images)]
            img_name = f"{i:04d}_front.png"
            shutil.copy2(src_img, os.path.join(img_dir, img_name))
            shutil.copy2(src_img, os.path.join(renders_dir, img_name))
            write_json(os.path.join(poses_dir, f"{i:04d}__body_info.json"), {"pose": ZERO_POSE})
        print(f"created {folder} ({args.images_per_garment} images)")

    print()
    print(f"Smoke dataset written to {out}")
    print("Point Sewformer/system.json at it:")
    print('  "datasets_path": "%s",' % (os.path.join(garments_root, '') + '/'))
    print('  "sim_root": "%s"' % (os.path.join(images_root, '') + '/'))
    print("then run:  python train.py -c configs/local_smoke.yaml")


if __name__ == "__main__":
    main()
