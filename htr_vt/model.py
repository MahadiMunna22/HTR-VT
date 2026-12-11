"""HTR-VT: a ResNet feature extractor followed by a small Vision Transformer encoder and a CTC head.

Parameter names match the original release, so its checkpoints load unchanged.
"""
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- CNN feature extractor

class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class ResNet18(nn.Module):
    """Truncated ResNet-18 (3 stages). A 1x64x512 line becomes a 1x128 grid of `dim`-channel features."""

    def __init__(self, dim):
        super().__init__()
        self.in_planes = dim // 4
        self.conv1 = nn.Conv2d(1, dim // 4, 3, stride=(2, 1), padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(dim // 4)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=(2, 1), padding=1)
        self.layer1 = self._make_layer(dim // 4, stride=(2, 1))
        self.layer2 = self._make_layer(dim // 2, stride=2)
        self.layer3 = self._make_layer(dim, stride=2)

    def _make_layer(self, planes, stride, blocks=2):
        downsample = None
        if stride != 1 or self.in_planes != planes:
            downsample = nn.Sequential(nn.Conv2d(self.in_planes, planes, 1, stride, bias=False),
                                       nn.BatchNorm2d(planes))
        layers = [BasicBlock(self.in_planes, planes, stride, downsample)]
        self.in_planes = planes
        layers += [BasicBlock(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.maxpool(x)


# ----------------------------------------------------------------------------- transformer encoder

class Attention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, norm_layer):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


def sincos_pos_embed_2d(dim, grid_size):
    """Fixed 2D sin-cos position embedding, shape (grid_h * grid_w, dim)."""
    def embed_1d(d, pos):
        omega = 1. / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.))
        out = np.einsum('m,d->md', pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    grid = np.stack(np.meshgrid(np.arange(grid_size[1], dtype=np.float32),
                                np.arange(grid_size[0], dtype=np.float32)), axis=0)
    return np.concatenate([embed_1d(dim // 2, grid[0]), embed_1d(dim // 2, grid[1])], axis=1)


class HTRVT(nn.Module):
    """Input: (B, 1, H, W) grey line images in [0, 1]. Output: (B, T, num_classes) per-frame CTC scores."""

    def __init__(self, num_classes, img_size=(512, 64), patch_size=(4, 64), dim=768, depth=4,
                 num_heads=6, mlp_ratio=4., norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()
        width, height = img_size
        self.patch_embed = ResNet18(dim)
        self.grid_size = (height // patch_size[0], width // patch_size[1])
        self.embed_dim = dim
        num_patches = self.grid_size[0] * self.grid_size[1]
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, dim), requires_grad=False)
        self.blocks = nn.ModuleList([Block(dim, num_heads, mlp_ratio, norm_layer) for _ in range(depth)])
        self.norm = norm_layer(dim)
        self.head = nn.Linear(dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        self.pos_embed.data.copy_(torch.from_numpy(sincos_pos_embed_2d(self.embed_dim, self.grid_size)).float()[None])
        nn.init.normal_(self.mask_token, std=.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _standardize(x):
        """Parameter-free layer norm over everything but the batch axis."""
        return F.layer_norm(x, x.shape[1:], eps=1e-5)

    def _span_mask(self, x, mask_ratio, max_span_length):
        """Mask random spans of tokens (the same spans for the whole batch). 1 = keep, 0 = masked."""
        N, L, _ = x.shape
        mask = torch.ones(N, L, 1, device=x.device)
        for _ in range(int(L * mask_ratio) // max_span_length):
            idx = torch.randint(L - max_span_length, (1,))
            mask[:, idx:idx + max_span_length, :] = 0
        return mask

    def forward(self, x, mask_ratio=0.0, max_span_length=1, use_masking=False):
        x = self.patch_embed(self._standardize(x))
        x = x.flatten(2).transpose(1, 2)                      # (B, T, dim)
        if use_masking:
            mask = self._span_mask(x, mask_ratio, max_span_length)
            x = x * mask + (1 - mask) * self.mask_token
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self._standardize(self.head(self.norm(x)))
