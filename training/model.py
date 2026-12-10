"""CubeNet: a small cube detector for video.

Input: 256x256 RGB plus two 64x64 memory maps from earlier frames
  prior 0  where the cube was in the previous frame (its cube-area output)
  prior 1  the region the cube has stayed in over the last few seconds
(both zero for the first frame of a video or a single image).

Output: three 64x64 maps (logits)
  0  mask     - pixels covered by the cube
  1  corners  - the cube's visible corners (heat map, one peak per corner)
  2  tiles    - centres of the visible tiles (facelets)

Design
- Encoder: MobileNetV3-Large pretrained on ImageNet (real photographs), cut
  before its final 960-channel layer. Features learned from real images carry
  over to real footage far better than features learned from renders alone.
- Decoder: a light feature pyramid (strides 32 -> 4), 64 channels.
- Memory enters the decoder (at stride 16 for context and stride 4 for
  detail) instead of the input, so the pretrained first layers stay intact.

The maps feed the existing model fitting in packages/vision (pose from corners
and tile centres, then verification against image edges), so this network only
has to find the cube, not name its colours or moves. ~2.4M parameters, small
enough for the browser.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

OUTPUTS = ("mask", "corners", "tiles")
PRIORS = 2
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def cbr(i: int, o: int, k: int = 3) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, k, 1, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class CubeNet(nn.Module):
    def __init__(self, pretrained: bool = True, width: int = 64):
        super().__init__()
        from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

        feats = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None).features
        # stride 4: layers 0-3 (24 ch) | 8: 4-6 (40) | 16: 7-12 (112) | 32: 13-15 (160)
        self.s4, self.s8, self.s16, self.s32 = feats[:4], feats[4:7], feats[7:13], feats[13:16]
        self.lat32, self.lat16, self.lat8, self.lat4 = (nn.Conv2d(c, width, 1) for c in (160, 112, 40, 24))
        self.mem16 = nn.Sequential(nn.Conv2d(PRIORS, width, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(width, width, 1))
        self.mem4 = nn.Sequential(nn.Conv2d(PRIORS, 16, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(16, width, 1))
        self.smooth16, self.smooth8, self.smooth4 = cbr(width, width), cbr(width, width), cbr(width, width)
        self.head = nn.Sequential(cbr(width, width), nn.Conv2d(width, len(OUTPUTS), 1))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        with torch.no_grad():
            # heat maps are mostly empty: start them near 0.1 probability
            self.head[-1].bias.copy_(torch.tensor([0.0, -2.19, -2.19]))
            # memory starts with no influence and is learned
            for m in (self.mem16[-1], self.mem4[-1]):
                m.weight.zero_()
                m.bias.zero_()

    def backbone_parameters(self):
        return [p for m in (self.s4, self.s8, self.s16, self.s32) for p in m.parameters()]

    def head_parameters(self):
        ids = {id(p) for p in self.backbone_parameters()}
        return [p for p in self.parameters() if id(p) not in ids]

    @staticmethod
    def _up(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor, prior: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B,3,256,256) in [0,1]; prior: (B,2,64,64) in [0,1] or None (no memory)."""
        if prior is None:  # no memory is the same as an empty memory
            prior = x.new_zeros(x.shape[0], PRIORS, 64, 64)
        x = (x - self.mean) / self.std
        f4 = self.s4(x)
        f8 = self.s8(f4)
        f16 = self.s16(f8)
        f32 = self.s32(f16)
        p = self.lat32(f32)
        p = self.smooth16(self.lat16(f16) + self._up(p, f16) + self.mem16(F.adaptive_avg_pool2d(prior, f16.shape[-2:])))
        p = self.smooth8(self.lat8(f8) + self._up(p, f8))
        p = self.smooth4(self.lat4(f4) + self._up(p, f4) + self.mem4(prior))
        return self.head(p)


def peaks(heat: torch.Tensor, threshold: float = 0.3, k: int = 64):
    """Local maxima of a (H,W) probability map: list of (x, y, p) in map cells."""
    h = heat[None, None]
    keep = (F.max_pool2d(h, 3, 1, 1) == h) & (h > threshold)
    ys, xs = torch.nonzero(keep[0, 0], as_tuple=True)
    ps = heat[ys, xs]
    order = torch.argsort(ps, descending=True)[:k]
    return [(float(xs[i]), float(ys[i]), float(ps[i])) for i in order]


class VideoMemory:
    """Between-frame memory for N videos processed in step.

    prev:   the cube-area output of the previous frame
    region: a slow average of where the cube has been (blurred), so a cube that
            stays in one area keeps a hint there through blurred or covered frames
    """

    def __init__(self, n: int, device, decay: float = 0.85):
        self.prev = torch.zeros(n, 64, 64, device=device)
        self.region = torch.zeros(n, 64, 64, device=device)
        self.decay = decay
        self.started = False

    def prior(self) -> torch.Tensor:
        return torch.stack([self.prev, self.region], 1)

    @torch.no_grad()
    def update(self, logits: torch.Tensor):
        m = torch.sigmoid(logits[:, 0])
        blurred = F.avg_pool2d(m[:, None], 9, 1, 4)[:, 0]
        self.region = blurred if not self.started else self.decay * self.region + (1 - self.decay) * blurred
        self.prev = m
        self.started = True


class EMA:
    """Exponential moving average of the weights: a steadier copy used as teacher and for evaluation."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        import copy

        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        d = min(self.decay, (1 + step) / (10 + step))
        for e, p in zip(self.model.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(p.detach(), alpha=1 - d)
            else:
                e.copy_(p)
