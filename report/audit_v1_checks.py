"""
Reproduce the two numbers the audit (report Section 6) quotes for the flawed first
version of the robustness experiment, whose log no longer exists:
  1. share of ink pixels cut off when the padded 64x512 canvas is rotated (v1 rotation)
  2. IAM CER under blur with the v1 fixed 5x5 kernel versus the corrected kernel

Run from the repo root:  python -m report.audit_v1_checks
Writes report/figures/audit_v1.json.
"""
import json
import math

import torch
import torchvision.transforms.functional as TF

from experiments import robustness as R
from htr_vt.data import LineDataset, read_label, split_files
from htr_vt.inference import load_checkpoint

files = split_files('IAM', 'test')
labels = [read_label(f) for f in files]
x = torch.stack([LineDataset(files)[i][0] for i in range(len(files))])
ink = (x < 0.5).float().sum().item()
ink_kept = {a: (TF.rotate(x, angle=a, fill=1.0) < 0.5).float().sum().item() / ink for a in [2, 5, 10]}

R.CORRUPTIONS['blur_v1'] = ('tensor', lambda t, s: TF.gaussian_blur(t, kernel_size=5, sigma=s))
model, codec, img_size = load_checkpoint('output/iam/best_CER.pth', charset='IAM')
blur = {}
for s in [1.0, 2.0, 3.0]:
    v1, _ = R.evaluate_corruption(model, codec, files, labels, 'blur_v1', s, img_size)
    v2, _ = R.evaluate_corruption(model, codec, files, labels, 'blur', s, img_size)
    blur[str(s)] = dict(v1_kernel=5, v1_cer=100 * v1, v2_kernel=2 * math.ceil(3 * s) + 1, v2_cer=100 * v2)

out = dict(n_iam_test_lines=len(files),
           canvas_rotation_ink_lost_pct={str(a): 100 * (1 - k) for a, k in ink_kept.items()},
           iam_blur=blur)
with open('report/figures/audit_v1.json', 'w') as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
