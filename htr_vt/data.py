"""Line-level datasets.

A dataset root follows one layout, used by the benchmarks and by your own data alike:

    <root>/
    ├── train.ln  val.ln  test.ln     one image file name per line (any other <split>.ln works too)
    ├── charset.json                  optional: characters the released checkpoints were trained on
    └── lines/
        ├── a01-000u-00.png           line image
        └── a01-000u-00.txt           its transcription

A plain folder of images with same-named .txt files also works for evaluation and prediction.
"""
import json
import os

import numpy as np
import skimage
import torch
from PIL import Image

IMG_SIZE = (512, 64)  # (width, height) of the model input
IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
BENCHMARKS = {
    'IAM': os.path.join(DATA_DIR, 'iam'),
    'READ': os.path.join(DATA_DIR, 'read2016'),
    'LAM': os.path.join(DATA_DIR, 'LAM'),
}


# ----------------------------------------------------------------------------- locating data

def resolve_root(data):
    """A benchmark name (IAM, READ, LAM) or a dataset root directory -> root directory."""
    return BENCHMARKS.get(data, data)


def split_files(data, split):
    """Image paths of `<root>/<split>.ln`, or of every labelled image when `data` is a plain image folder."""
    root = resolve_root(data)
    list_file = os.path.join(root, f'{split}.ln')
    if os.path.isfile(list_file):
        with open(list_file) as f:
            return [os.path.join(root, 'lines', name.strip()) for name in f if name.strip()]
    if os.path.isdir(root):
        files = sorted(os.path.join(root, f) for f in os.listdir(root) if f.lower().endswith(IMAGE_EXTS))
        files = [f for f in files if os.path.isfile(label_path(f))]
        if files:
            return files
    raise FileNotFoundError(f'{data!r}: expected a benchmark name {list(BENCHMARKS)}, a dataset root with '
                            f'{split}.ln and lines/, or a folder of images with matching .txt transcriptions')


def label_path(image_path):
    return os.path.splitext(image_path)[0] + '.txt'


def read_label(image_path):
    """Transcription of a line image, with all whitespace runs collapsed to single spaces."""
    with open(label_path(image_path), encoding='utf-8') as f:
        return ' '.join(f.read().split())


def build_charset(labels):
    return ''.join(sorted(set(''.join(labels))))


def load_charset(spec):
    """Charset from a benchmark name (uses <root>/charset.json) or from a charset.json path."""
    path = os.path.join(BENCHMARKS[spec], 'charset.json') if spec in BENCHMARKS else spec
    with open(path, encoding='utf-8') as f:
        return json.load(f)['charset']


# ----------------------------------------------------------------------------- images

def load_line_image(image, img_size=IMG_SIZE):
    """Path or PIL image -> float32 array (H, W) in [0, 1]: grey, resized to the model height keeping the
    aspect ratio (width capped), then padded with white on the right."""
    width, height = img_size
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert('L')
    new_w = min(int(image.width * height / image.height), width)
    arr = skimage.img_as_float32(np.array(image.resize((new_w, height))))
    return np.pad(arr, ((0, 0), (0, width - new_w)), mode='constant', constant_values=1.0)


class LineDataset(torch.utils.data.Dataset):
    """Yields (image tensor (1, H, W), transcription). Transcriptions are '' when `labelled` is False."""

    def __init__(self, files, labelled=True, img_size=IMG_SIZE):
        self.files = list(files)
        self.labels = [read_label(f) for f in self.files] if labelled else [''] * len(self.files)
        self.img_size = img_size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return torch.from_numpy(load_line_image(self.files[i], self.img_size))[None], self.labels[i]


def make_loader(dataset, batch_size, num_workers, shuffle=False, collate_fn=None):
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                                       pin_memory=torch.cuda.is_available(), collate_fn=collate_fn)
