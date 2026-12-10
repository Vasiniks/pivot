"""Cube finder: where is the cube in a frame (a box), learned from real footage.

Architecture (CenterNet-style, on CubeNet's pretrained MobileNetV3 encoder):
input a frame letterboxed to 320x320 plus two 80x80 memory maps (where the
cube was in the previous frame, and the region it has stayed in); outputs at
stride 4 (80x80): a centre heat map, the box size (log pixels) and a sub-cell
offset. A "second look" re-runs the model on a crop four times the box's size
around the first answer, which finds small cubes in wide shots (the idea is
from cubevision, Apache-2.0, https://github.com/10FX/cubevision).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import MEAN, STD, cbr

IN = 320
OUT = 80
STRIDE = IN // OUT


class CubeFinder(nn.Module):
    def __init__(self, pretrained: bool = True, width: int = 64):
        super().__init__()
        from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

        feats = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None).features
        self.s4, self.s8, self.s16, self.s32 = feats[:4], feats[4:7], feats[7:13], feats[13:16]
        self.lat32, self.lat16, self.lat8, self.lat4 = (nn.Conv2d(c, width, 1) for c in (160, 112, 40, 24))
        self.mem16 = nn.Sequential(nn.Conv2d(2, width, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(width, width, 1))
        self.mem4 = nn.Sequential(nn.Conv2d(2, 16, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(16, width, 1))
        self.smooth16, self.smooth8, self.smooth4 = cbr(width, width), cbr(width, width), cbr(width, width)
        self.heat = nn.Sequential(cbr(width, width), nn.Conv2d(width, 1, 1))
        self.size = nn.Sequential(cbr(width, width), nn.Conv2d(width, 2, 1))
        self.offset = nn.Sequential(cbr(width, width), nn.Conv2d(width, 2, 1))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        with torch.no_grad():
            self.heat[-1].bias.fill_(-2.19)
            self.size[-1].bias.fill_(math.log(40.0))
            for m in (self.mem16[-1], self.mem4[-1]):
                m.weight.zero_()
                m.bias.zero_()

    def backbone_parameters(self):
        return [p for m in (self.s4, self.s8, self.s16, self.s32) for p in m.parameters()]

    def head_parameters(self):
        ids = {id(p) for p in self.backbone_parameters()}
        return [p for p in self.parameters() if id(p) not in ids]

    @staticmethod
    def _up(a, b):
        return F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor, prior: torch.Tensor | None = None):
        """x (B,3,320,320) in [0,1]; prior (B,2,80,80) in [0,1] or None.
        Returns heat logits (B,80,80), log size (B,2,80,80), offset (B,2,80,80)."""
        if prior is None:
            prior = x.new_zeros(x.shape[0], 2, OUT, OUT)
        x = (x - self.mean) / self.std
        f4 = self.s4(x)
        f8 = self.s8(f4)
        f16 = self.s16(f8)
        f32 = self.s32(f16)
        p = self.lat32(f32)
        p = self.smooth16(self.lat16(f16) + self._up(p, f16) + self.mem16(F.adaptive_avg_pool2d(prior, f16.shape[-2:])))
        p = self.smooth8(self.lat8(f8) + self._up(p, f8))
        p = self.smooth4(self.lat4(f4) + self._up(p, f4) + self.mem4(prior))
        return self.heat(p)[:, 0], self.size(p), self.offset(p)


def decode(heat, size, offset, k: int = 5, threshold: float = 0.1):
    """Top boxes per image: list of lists of (score, [x0,y0,x1,y1]) in input pixels."""
    prob = torch.sigmoid(heat)
    keep = (F.max_pool2d(prob[:, None], 3, 1, 1)[:, 0] == prob) & (prob > threshold)
    out = []
    for b in range(prob.shape[0]):
        ys, xs = torch.nonzero(keep[b], as_tuple=True)
        ps = prob[b, ys, xs]
        order = torch.argsort(ps, descending=True)[:k]
        boxes = []
        for i in order:
            y, x = int(ys[i]), int(xs[i])
            cx = (x + 0.5 + float(offset[b, 0, y, x])) * STRIDE
            cy = (y + 0.5 + float(offset[b, 1, y, x])) * STRIDE
            w, h = float(torch.exp(size[b, 0, y, x])), float(torch.exp(size[b, 1, y, x]))
            boxes.append((float(ps[i]), [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
        out.append(boxes)
    return out


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0
