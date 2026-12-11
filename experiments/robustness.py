"""Robustness of the benchmark models to corruptions applied only at test time.

    python -m experiments.robustness                 # uses output/{iam,read,lam}/best_CER.pth

Corruptions, grouped by whether the training augmentation covers them:
  not covered     blur (Gaussian, sigma at model resolution), rotate (raw line, expanded canvas), noise
  covered         thicken / thin (the training's erosion / dilation; training uses kernels <= 2 px)
  control         contrast (removed exactly by the model's per-image input standardisation)
  rotate_canvas   rotation of the padded 512x64 canvas, which clips line ends; kept to quantify that artifact

Writes output/experiments/robustness.json (one record per dataset, corruption and severity).
"""
import argparse
import json
import math
import os

import numpy as np
import skimage
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from htr_vt import metrics
from htr_vt.augment import Dilation, Erosion
from htr_vt.data import IMG_SIZE, load_line_image, make_loader, read_label, split_files
from htr_vt.inference import load_checkpoint

RUNS = {'IAM': 'iam', 'READ': 'read', 'LAM': 'lam'}

# name -> (stage, fn). Stage 'raw': PIL line before resizing, 'model': PIL image at model size,
# 'tensor': batch tensor in [0, 1].
CORRUPTIONS = {
    'clean': ('tensor', lambda x, s: x),
    'blur': ('tensor', lambda x, s: TF.gaussian_blur(x, kernel_size=2 * math.ceil(3 * s) + 1, sigma=s)),
    'rotate': ('raw', lambda im, s: im.rotate(s, resample=Image.BILINEAR, expand=True, fillcolor=255)),
    'noise': ('tensor', lambda x, s: (x + s * torch.randn_like(x)).clamp(0, 1)),
    'thicken': ('model', lambda im, s: Erosion((s, s))(im)),
    'thin': ('model', lambda im, s: Dilation((s, s))(im)),
    'contrast': ('tensor', lambda x, s: TF.adjust_contrast(x, contrast_factor=s)),
    'rotate_canvas': ('tensor', lambda x, s: TF.rotate(x, angle=s, fill=1.0)),
}
SEVERITIES = {
    'clean': [0],
    'blur': [1.0, 2.0, 3.0],
    'rotate': [2, 5, 10],
    'noise': [0.05, 0.1, 0.2],
    'thicken': [2, 3, 4],
    'thin': [2, 3, 4],
    'contrast': [0.7, 0.4, 0.2],
    'rotate_canvas': [2, 5, 10],
}


class CorruptedLines(torch.utils.data.Dataset):
    """Line images with a 'raw' or 'model' stage corruption applied ('tensor' ones are applied per batch)."""

    def __init__(self, files, labels, corruption, severity, img_size=IMG_SIZE):
        self.files, self.labels, self.severity, self.img_size = files, labels, severity, img_size
        self.stage, self.fn = CORRUPTIONS[corruption]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        im = Image.open(self.files[i]).convert('L')
        if self.stage == 'raw':
            im = self.fn(im, self.severity)
        arr = load_line_image(im, self.img_size)
        if self.stage == 'model':
            arr = skimage.img_as_float32(np.array(self.fn(Image.fromarray(np.uint8(arr * 255)), self.severity)))
        return torch.from_numpy(arr)[None], self.labels[i]


def corrupt_batch(images, corruption, severity):
    stage, fn = CORRUPTIONS[corruption]
    return fn(images, severity) if stage == 'tensor' else images


@torch.no_grad()
def evaluate_corruption(model, codec, files, labels, corruption, severity, img_size=IMG_SIZE):
    """(CER, WER) of a model on `files` under one corruption."""
    loader = make_loader(CorruptedLines(files, labels, corruption, severity, img_size), 16, 8)
    device = next(model.parameters()).device
    torch.manual_seed(0)
    preds = []
    for images, _ in loader:
        preds += codec.decode(model(corrupt_batch(images, corruption, severity).to(device)))
    return metrics.cer(preds, labels), metrics.wer(preds, labels)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', default='output', help='directory holding the iam/, read/ and lam/ runs')
    p.add_argument('--datasets', nargs='+', default=list(RUNS), choices=list(RUNS))
    p.add_argument('--out', default='output/experiments/robustness.json')
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    results = []
    print(f"{'dataset':<6} {'corruption':<14} {'severity':>9} {'CER':>8} {'WER':>8}", flush=True)
    for name in args.datasets:
        model, codec, img_size = load_checkpoint(os.path.join(args.runs, RUNS[name], 'best_CER.pth'), charset=name)
        files = split_files(name, 'test')
        labels = [read_label(f) for f in files]
        for corruption, severities in SEVERITIES.items():
            for sev in severities:
                c, w = evaluate_corruption(model, codec, files, labels, corruption, sev, img_size)
                results.append(dict(dataset=name, corruption=corruption, severity=sev, cer=c, wer=w))
                print(f'{name:<6} {corruption:<14} {sev:>9} {100 * c:7.2f}% {100 * w:7.2f}%', flush=True)
                with open(args.out, 'w') as f:
                    json.dump(results, f, indent=1)


if __name__ == '__main__':
    main()
