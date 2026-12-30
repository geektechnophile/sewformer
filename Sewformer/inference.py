"""Run Sewformer inference.

On real photos (no SewFactory dataset needed)::

    python inference.py -c configs/test.yaml -d assets/data/synth_images -t real -o outputs/synth
    python inference.py -c configs/test.yaml -d assets/data/deepfashion -t deepfashion -o outputs/deepfashion
    python inference.py -c configs/test.yaml -d path/to/my_images -t real -o outputs/mine --device cpu

On the SewFactory dataset (needs system.json paths to point at it)::

    python inference.py -c configs/test.yaml -t sewfactory [--unseen]

Each input image produces a folder under the output root containing
``*_predicted_specification.json`` (panels + stitches) and
``*_predicted__pattern.png`` (visualisation), plus a copy of the input image.
"""
from pathlib import Path
import argparse
import copy
import yaml
import numpy as np
import json
import shutil
import PIL
from PIL import Image, ImageOps
import os

import torch
import torchvision.transforms as T

# My modules
import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
_PKG_PATH = os.path.join(_REPO_ROOT, "SewFactory", "packages")
for _p in (_PKG_PATH, _HERE):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import customconfig
import data
from data.dataset import GarmentDetrDataset
from experiment import ExperimentWrappper, pick_device

IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def get_values_from_args():
    """command line arguments"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, default='configs/test.yaml', help='YAML configuration file')
    parser.add_argument('--data-root', '-d', type=str, default='', help='Path to real images to be tested (file or folder)')
    parser.add_argument('--test-type', '-t', type=str, default='real', choices=['sewfactory', 'deepfashion', 'real'],
                        help='choice of evaluation type (sewfactory, deepfashion, real)')
    parser.add_argument('--save-root', '-o', type=str, default='', help='output path for the predicted sewing pattern')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='checkpoint path (highest priority; else $SEWFORMER_CHECKPOINT, '
                             'then "checkpoint" in system.json, then NN.pre-trained)')
    parser.add_argument('--device', type=str, default=None, help='e.g. cpu, cuda:0 (default: cuda if available, else cpu)')
    parser.add_argument('--unseen', action='store_true', default=False,
                        help='sewfactory: evaluate on the whole dataset (unseen_data_folders)')
    parser.add_argument('--batch-size', type=int, default=1, help='batch size for sewfactory evaluation')
    parser.add_argument('--max-images', type=int, default=None, help='limit number of real/deepfashion images (smoke tests)')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    return config, args


def pad_to_square(img, fill=255):
    """Pad a PIL image to square with ImageOps (width/height not swapped)."""
    w, h = img.size
    if w == h:
        return img
    total = max(w, h) - min(w, h)
    if w < h:  # pad left/right
        left, right = total // 2, total - total // 2
        return ImageOps.expand(img, border=(left, 0, right, 0), fill=fill)
    top, bottom = total // 2, total - total // 2
    return ImageOps.expand(img, border=(0, top, 0, bottom), fill=fill)


## ======================== deepfashion ========================
class DeepFashionDataset(torch.utils.data.Dataset):
    """DeepFashion-style folders: images, optionally with segm/<id>_segm.png masks.

    When segmentation masks for WOMEN images exist they are used to whiten
    the background (original behaviour); without masks every image in the
    folder is used as-is.
    """
    def __init__(self, deep_fashion_root, resolution=1024):
        self._target_path = deep_fashion_root
        self.resolution = resolution

        self._img_transform = T.Compose([
            T.Resize((384, 384)),
            T.ToTensor()
        ])

        self._all_image_fnames = []
        for root, _dirs, files in os.walk(self._target_path):
            if os.path.basename(root) == 'segm':
                continue
            for fname in files:
                if fname.lower().endswith(IMG_EXTENSIONS):
                    self._all_image_fnames.append(os.path.join(root, fname))
        self._all_image_fnames.sort()

        with_mask = [(fn, self.get_segm_path(fn)) for fn in self._all_image_fnames]
        self._ref_image_fnames_has_mask = [(fn, seg) for fn, seg in with_mask if seg is not None]
        self._ref_image_fnames_has_mask_woman = [
            item for item in self._ref_image_fnames_has_mask if "WOMEN" in item[0]]
        print(len(self._all_image_fnames), len(self._ref_image_fnames_has_mask),
              len(self._ref_image_fnames_has_mask_woman))

    def get_segm_path(self, path):
        _, fname = os.path.split(path)
        img_id = os.path.splitext(fname)[0]
        segm_path = os.path.join(self._target_path, 'segm', '{}_segm.png'.format(img_id))
        if os.path.exists(segm_path):
            return segm_path
        return None

    def _get_source_appearance(self, idx):
        if len(self._ref_image_fnames_has_mask_woman) == 0:
            path = self._all_image_fnames[idx % len(self._all_image_fnames)]
            ref_img = self._load_raw_image(path)
            segm_path = None
        else:
            path, segm_path = self._ref_image_fnames_has_mask_woman[idx]
            ref_img = self._load_raw_image(path)

        if segm_path is not None:
            ref_img_np = np.array(ref_img)
            ref_img_mask = np.array(PIL.Image.open(segm_path))
            if ref_img_mask.ndim == 3:
                ref_img_mask = ref_img_mask[..., 0]
            ref_img = PIL.Image.fromarray(
                (ref_img_np * (ref_img_mask > 0)[:, :, np.newaxis]
                 + (ref_img_mask == 0)[:, :, np.newaxis] * 255).astype(np.uint8))

        pad_ref_img = pad_to_square(ref_img, fill=255)
        img_tensor = self._img_transform(pad_ref_img)
        return img_tensor, path

    def __len__(self):
        if len(self._ref_image_fnames_has_mask_woman) == 0:
            return len(self._all_image_fnames)
        return len(self._ref_image_fnames_has_mask_woman)

    def __getitem__(self, idx):
        img_tensor, dataname = self._get_source_appearance(idx)
        return img_tensor.unsqueeze(0), dataname

    def _load_raw_image(self, fname):
        return PIL.Image.open(fname).convert('RGB')


def load_source_appearance(img_fn):
    ref_img = PIL.Image.open(img_fn).convert('RGB')
    pad_ref_img = pad_to_square(ref_img, fill=255)
    img_tensor = T.Compose([
                            T.Resize((384, 384)),
                            T.ToTensor()
                        ])(pad_ref_img)
    return img_tensor.unsqueeze(0), img_fn


def is_img_file(fn):
    return fn.lower().endswith(IMG_EXTENSIONS)


def list_input_images(data_root):
    if os.path.isfile(data_root):
        return [data_root]
    return sorted(os.path.join(data_root, fn) for fn in os.listdir(data_root) if is_img_file(fn))


def run_on_image(model, converter, img_tensor, img_fn, save_to, device, tag):
    dataname = os.path.basename(img_fn).split(".")[0]
    with torch.no_grad():
        output = model(img_tensor.to(device))
    os.makedirs(save_to, exist_ok=True)
    _, _, prediction_img = converter.save_prediction_single(
        output, dataname=dataname, save_to=save_to, return_stitches=False)
    try:
        shutil.copy2(img_fn, str(Path(prediction_img).parent))
    except Exception as e:
        print(f"Warning::could not copy input image next to prediction: {e}")
    print(f"{tag}::done {img_fn} -> {prediction_img}")
    return prediction_img


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    # system.json is resolved relative to this file so the script also
    # works when launched from the repository root.
    system_path = os.path.join(_HERE, 'system.json')
    if not os.path.exists(system_path):
        system_path = './system.json'
    system_info = customconfig.Properties(system_path)

    config, args = get_values_from_args()
    if args.checkpoint:
        config.setdefault('NN', {})['pre-trained'] = args.checkpoint
    else:
        _ckpt = config.get('NN', {}).get('pre-trained')
        if _ckpt and not os.path.isabs(_ckpt) and not os.path.exists(_ckpt):
            _cand = os.path.join(_HERE, _ckpt)
            if os.path.exists(_cand):
                config['NN']['pre-trained'] = _cand
    device = torch.device(args.device) if args.device else pick_device()

    shape_experiment = ExperimentWrappper(config, system_info.get('wandb_username', '') if hasattr(system_info, 'get') else system_info['wandb_username'])

    # Lightweight converter for prediction -> pattern saving.  It carries
    # the panel classifier + standardization stats from the config but does
    # NOT scan any dataset (real/deepfashion inference needs no dataset).
    converter = GarmentDetrDataset.for_inference(config['dataset'])
    config['dataset']['max_pattern_len'] = converter.config['max_pattern_len']

    shape_model, criterion, _dev = shape_experiment.load_detr_model(config['dataset'])
    shape_model = shape_model.to(device)
    shape_model.eval()

    save_root = args.save_root or os.path.join('outputs', args.test_type)

    if args.test_type == "real":
        if not args.data_root:
            raise SystemExit("inference.py::Error::--data-root/-d is required for -t real")
        fns = list_input_images(args.data_root)
        if args.max_images is not None:
            fns = fns[:args.max_images]
        if not fns:
            raise SystemExit(f"inference.py::Error::no images found under {args.data_root!r}")
        for idx, fn in enumerate(fns):
            img_tensor, img_fn = load_source_appearance(fn)
            run_on_image(shape_model, converter, img_tensor, img_fn, save_root, device, tag=f"end of #{idx}")

    elif args.test_type == "deepfashion":
        if not args.data_root:
            raise SystemExit("inference.py::Error::--data-root/-d is required for -t deepfashion")
        deepfashion_dataset = DeepFashionDataset(deep_fashion_root=args.data_root)
        pred_save_root = os.path.join(save_root, config['experiment'].get('run_name') or 'deepfashion')
        os.makedirs(pred_save_root, exist_ok=True)
        count = len(deepfashion_dataset) if args.max_images is None else min(args.max_images, len(deepfashion_dataset))
        for idx in range(count):
            img_tensor, dataname_path = deepfashion_dataset[idx]
            run_on_image(shape_model, converter, img_tensor, dataname_path, pred_save_root, device, tag=f"end of #{idx}")

    elif args.test_type == "sewfactory":
        from metrics.eval_detr_metrics import eval_detr_metrics
        datasets_path = system_info['datasets_path']
        if datasets_path and not os.path.isabs(datasets_path) and not os.path.exists(datasets_path):
            _cand = os.path.join(_HERE, datasets_path)
            if os.path.exists(_cand):
                datasets_path = _cand
        if not datasets_path or not os.path.isdir(datasets_path):
            raise SystemExit(
                f"inference.py::Error::datasets_path {datasets_path!r} (system.json) is not a directory. "
                "Point it at the unpacked SewFactory dataset (see ReadMe.md).")
        sim_root = system_info.get('sim_root') or datasets_path
        if sim_root and not os.path.isabs(sim_root) and not os.path.exists(sim_root):
            _cand = os.path.join(_HERE, sim_root)
            if os.path.exists(_cand):
                sim_root = _cand
        shape_dataset, shape_datawrapper = shape_experiment.load_detr_dataset(
            datasets_path,
            {'feature_caching': False, 'gt_caching': False},
            unseen=args.unseen, batch_size=args.batch_size, sim_root=sim_root)
        # the wrapper standardizes GT with the config stats when present
        try:
            shape_datawrapper.standardize_data()
        except Exception as e:
            print(f"Warning::standardize_data skipped: {e}")
        final_metrics, score_dict, _ = eval_detr_metrics(shape_model, criterion, shape_datawrapper, 0, "test")
        print("final_metrics:", final_metrics)

    else:
        raise NotImplementedError("Not implemented test type: {}".format(args.test_type))
