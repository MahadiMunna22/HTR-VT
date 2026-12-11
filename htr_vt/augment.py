"""Training-time augmentation: random projective warp, stroke-width change and colour jitter.

Each family is applied to the whole batch with probability 0.5, with the settings of the paper
(projective strength 8, erosion/dilation kernel up to 2x2, jitter 0.4/0.4/0.4/0.2).
"""
import numpy as np
import torch
from cv2 import dilate, erode
from PIL import Image
from skimage import transform as stf
from torchvision.transforms import ColorJitter


class Dilation:
    """Thinner dark strokes (grey dilation grows the white background)."""

    def __init__(self, kernel, iterations=1):
        self.kernel, self.iterations = np.ones(kernel, np.uint8), iterations

    def __call__(self, image):
        return Image.fromarray(dilate(np.array(image), self.kernel, iterations=self.iterations))


class Erosion:
    """Thicker dark strokes (grey erosion grows the dark ink)."""

    def __init__(self, kernel, iterations=1):
        self.kernel, self.iterations = np.ones(kernel, np.uint8), iterations

    def __call__(self, image):
        return Image.fromarray(erode(np.array(image), self.kernel, iterations=self.iterations))


class RandomProjective:
    """Random projective warp, adapted from OrigamiNet (Yousef & Bishop, CVPR 2020). Output keeps the input size."""

    def __init__(self, strength):
        self.strength = strength

    def __call__(self, image):
        w, h = image.size
        dw, dh = (self.strength, 0) if np.random.randint(0, 2) == 0 else (0, self.strength)

        def rd(d):
            return np.random.uniform(-d, d)

        def fd(d):
            return np.random.uniform(-dw, d)

        tl_top, tl_left, bl_bottom, bl_left = rd(dh), fd(dw), rd(dh), fd(dw)
        tr_top, tr_right = rd(dh), fd(min(w * 3 / 4 - tl_left, dw))
        br_bottom, br_right = rd(dh), fd(min(w * 3 / 4 - bl_left, dw))

        corners = np.array([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]])
        tform = stf.ProjectiveTransform()
        tform.estimate(np.array([(tl_left, tl_top), (bl_left, h - bl_bottom),
                                 (w - br_right, h - br_bottom), (w - tr_right, tr_top)]), corners)

        # grow the output canvas so the warped image is not cropped, then resize back
        warped = tform.inverse(corners)
        (minc, minr), (maxc, maxr) = warped.min(0), warped.max(0)
        tform = stf.SimilarityTransform(translation=(minc, minr)) + tform
        tform.params /= tform.params[2, 2]
        out = stf.warp(np.array(image), tform, output_shape=np.around((maxr - minr + 1, maxc - minc + 1)),
                       cval=255, preserve_range=True)
        return Image.fromarray(stf.resize(out, (h, w), preserve_range=True).astype(np.uint8))


class TrainCollate:
    """DataLoader collate_fn that augments a batch of (image tensor, label) pairs."""

    def __init__(self, projective=8, max_kernel=2, jitter=(0.4, 0.4, 0.4, 0.2)):
        self.projective, self.max_kernel, self.jitter = projective, max_kernel, jitter

    def __call__(self, batch):
        images, labels = zip(*batch)
        images = [Image.fromarray(np.uint8(img[0].numpy() * 255)) for img in images]

        if np.random.rand() < 0.5:
            images = [RandomProjective(self.projective)(im) for im in images]
        if np.random.rand() < 0.5:
            kh, kw = (int(torch.randint(1, self.max_kernel + 1, (1,))) for _ in range(2))
            op = Erosion if int(torch.randint(0, 2, (1,))) == 0 else Dilation
            images = [op((kw, kh))(im) for im in images]
        if np.random.rand() < 0.5:
            images = [ColorJitter(*self.jitter)(im) for im in images]

        tensors = torch.stack([torch.from_numpy(np.array(im, copy=True)) for im in images])
        return tensors[:, None].float() / 255., labels
