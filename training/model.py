"""CubeNet: a small fully convolutional cube detector.

Input: 256x256 RGB. Output: three 64x64 maps (logits)
  0  mask     - pixels covered by the cube
  1  corners  - the cube's visible corners (heat map, one peak per corner)
  2  tiles    - centres of the visible tiles (facelets)

The maps feed the existing model fitting in packages/vision (pose from corners
and tile centres, then verification against image edges), so this network only
has to find the cube, not name its colours or moves. Kept small (~0.7M
parameters) so it can run in the browser.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

OUTPUTS = ("mask", "corners", "tiles")


def cbr(i: int, o: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Down(nn.Sequential):
    def __init__(self, i: int, o: int):
        super().__init__(cbr(i, o, 2), cbr(o, o))


class CubeNet(nn.Module):
    def __init__(self, widths=(24, 32, 64, 96, 128)):
        super().__init__()
        w = widths
        self.e1 = Down(3, w[0])  # 128
        self.e2 = Down(w[0], w[1])  # 64
        self.e3 = Down(w[1], w[2])  # 32
        self.e4 = Down(w[2], w[3])  # 16
        self.e5 = Down(w[3], w[4])  # 8
        self.d4 = cbr(w[4] + w[3], w[3])
        self.d3 = cbr(w[3] + w[2], w[2])
        self.d2 = cbr(w[2] + w[1], w[1])
        self.head = nn.Sequential(cbr(w[1], w[1]), nn.Conv2d(w[1], len(OUTPUTS), 1))
        # heat maps are mostly empty: start them near 0.1 probability
        with torch.no_grad():
            self.head[-1].bias.copy_(torch.tensor([0.0, -2.19, -2.19]))

    @staticmethod
    def _up(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,3,256,256) in [0,1]."""
        x = x - 0.5
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        e5 = self.e5(e4)
        d = self.d4(self._up(e5, e4))
        d = self.d3(self._up(d, e3))
        d = self.d2(self._up(d, e2))
        return self.head(d)


def peaks(heat: torch.Tensor, threshold: float = 0.3, k: int = 64):
    """Local maxima of a (H,W) probability map: list of (x, y, p) in map cells."""
    h = heat[None, None]
    keep = (F.max_pool2d(h, 3, 1, 1) == h) & (h > threshold)
    ys, xs = torch.nonzero(keep[0, 0], as_tuple=True)
    ps = heat[ys, xs]
    order = torch.argsort(ps, descending=True)[:k]
    return [(float(xs[i]), float(ys[i]), float(ps[i])) for i in order]
