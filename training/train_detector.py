"""Train the cube finder on real footage labelled by the teacher, with a live dashboard.

    python3 training/train_detector.py --port 8765 [--steps 12000]

Training data per batch: 75% real frames (training/data/real-labelled, targets
from filter_labels.py; held-out clips excluded) and 25% renders (scripts/
gen-train-data.ts). Each image is either the whole frame or a random zoomed
crop, so the model sees cubes from tiny to frame-filling, then flipped and
photometrically distorted. Static teacher boxes are ignore regions.

Evaluation (every --every steps, on the EMA weights): the held-out clips scored
against the teacher's filtered boxes, with and without the second look, per
footage type and cube size; false alarms on frames where the teacher saw no
cube; rendered images against their exact boxes; and frame-to-frame stability
on 10 fps sequences with and without memory (no labels needed).
"""
import argparse
import io
import json
import math
import random
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from detector import IN, OUT, STRIDE, CubeFinder, decode, iou, motion_map
from model import EMA

ROOT = Path(__file__).resolve().parent
REAL = ROOT / "data" / "real-labelled"
SYNTH = ROOT / "data" / "synth"
PREVIEW = ROOT / "data" / "real-preview"
PIPELINE = ROOT / "data" / "pipeline.json"
GREY = 114


# ---------------------------------------------------------------- samples


def size_bucket(frac: float) -> str:
    return "tiny (under 1% of frame)" if frac < 0.01 else "small (1-5%)" if frac < 0.05 else "medium (5-20%)" if frac < 0.2 else "large (over 20%)"


class Samples:
    """Real frames with teacher targets, and rendered images with exact boxes."""

    def __init__(self):
        t = json.loads((REAL / "targets.json").read_text())["frames"]
        usable = {k: v for k, v in t.items() if v["kind"] in ("target", "empty") and (REAL / "frames" / f"{k}.jpg").exists()}
        self.train = [k for k, v in usable.items() if not v["held_out"]]
        self.held = sorted(k for k, v in usable.items() if v["held_out"])
        self.targets = usable
        self.synth = []
        for js in sorted(SYNTH.glob("shard_*.json")):
            if js.stem == "shard_0000":
                continue
            meta = json.loads(js.read_text())
            for i, lab in enumerate(meta["labels"]):
                self.synth.append((js.with_suffix(".u8"), i, meta["size"], lab["corners"]))
        val = SYNTH / "shard_0000.json"
        self.synth_val = []
        if val.exists():
            meta = json.loads(val.read_text())
            self.synth_val = [(SYNTH / "shard_0000.u8", i, meta["size"], lab["corners"]) for i, lab in enumerate(meta["labels"][:300])]

    @staticmethod
    def load_real(key: str, t: dict):
        im = np.asarray(Image.open(REAL / "frames" / f"{key}.jpg").convert("RGB"))
        box = t["box"] if t["kind"] == "target" else None
        return im, box, list(t.get("ignore", []))

    @staticmethod
    def load_prev(key: str):
        """The frame 0.2 s earlier (extract_prev.py), or None."""
        p = REAL / "prev" / f"{key}.jpg"
        return np.asarray(Image.open(p).convert("RGB")) if p.exists() else None

    @staticmethod
    def load_synth(item):
        path, i, size, corners = item
        px = np.memmap(path, dtype=np.uint8, mode="r", offset=i * size * size * 3, shape=(size, size, 3))
        im = np.array(px)
        c = np.asarray(corners, np.float32)
        x0, y0, x1, y1 = c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()
        full = (x1 - x0) * (y1 - y0)
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(size, x1), min(size, y1)
        inside = max(0, cx1 - cx0) * max(0, cy1 - cy0)
        if full <= 0 or inside / full < 0.3:
            return im, None, [[float(x0), float(y0), float(x1), float(y1)]]
        return im, [float(cx0), float(cy0), float(cx1), float(cy1)], []


def warp(im: np.ndarray, x0: float, y0: float, s: float) -> np.ndarray:
    img = Image.fromarray(im).transform((IN, IN), Image.AFFINE, (1 / s, 0, x0, 0, 1 / s, y0), resample=Image.BILINEAR, fillcolor=(GREY, GREY, GREY))
    return np.asarray(img)


def crop_view(im: np.ndarray, box, ignore, rng: random.Random, zoom: bool, prev: np.ndarray | None = None):
    """Whole frame (letterboxed) or a random zoomed square crop, to IN x IN; the earlier frame, if any, gets the same crop.
    Returns image, earlier image or None, box, ignore, (x0,y0,scale)."""
    h, w = im.shape[:2]
    if not zoom:
        side = max(w, h)
        x0, y0 = (w - side) / 2, (h - side) / 2
    else:
        side = max(w, h) * rng.uniform(0.2, 0.9)
        if box is not None and rng.random() < 0.8:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            x0 = cx - side * rng.uniform(0.2, 0.8)
            y0 = cy - side * rng.uniform(0.2, 0.8)
        else:
            x0 = rng.uniform(-0.1 * side, max(-0.1 * side, w - 0.9 * side))
            y0 = rng.uniform(-0.1 * side, max(-0.1 * side, h - 0.9 * side))
    s = IN / side
    img = warp(im, x0, y0, s)
    pimg = warp(prev, x0, y0, s) if prev is not None else None
    tf = lambda b: [(b[0] - x0) * s, (b[1] - y0) * s, (b[2] - x0) * s, (b[3] - y0) * s]
    nb = None
    ign = [tf(b) for b in ignore]
    if box is not None:
        b = tf(box)
        full = (b[2] - b[0]) * (b[3] - b[1])
        c = [max(0, b[0]), max(0, b[1]), min(IN, b[2]), min(IN, b[3])]
        inside = max(0, c[2] - c[0]) * max(0, c[3] - c[1])
        if full > 0 and inside / full >= 0.5 and (c[2] - c[0]) >= 3 and (c[3] - c[1]) >= 3:
            nb = c
        elif inside > 0:
            ign.append(b)  # cut off at the crop edge: neither cube nor background
    return img, pimg, nb, ign, (x0, y0, s)


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, samples: Samples, real_share: float = 0.75):
        self.s = samples
        self.real_share = real_share

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random((info.id if info else 0) * 7919 + int(time.time() * 1000) % 100000)
        while True:
            prev = None
            if rng.random() < self.real_share or not self.s.synth:
                k = rng.choice(self.s.train)
                im, box, ign = Samples.load_real(k, self.s.targets[k])
                prev = Samples.load_prev(k)
            else:
                im, box, ign = Samples.load_synth(rng.choice(self.s.synth))
            img, pimg, b, ign, _ = crop_view(im, box, ign, rng, zoom=rng.random() < 0.6, prev=prev)
            if pimg is None:
                pimg = img
            if rng.random() < 0.5:
                img = img[:, ::-1].copy()
                pimg = pimg[:, ::-1].copy()
                flip = lambda q: [IN - q[2], q[1], IN - q[0], q[3]]
                b = flip(b) if b is not None else None
                ign = [flip(q) for q in ign]
            ig = np.zeros((8, 4), np.float32)
            for j, q in enumerate(ign[:8]):
                ig[j] = q
            yield (
                torch.from_numpy(img.copy()),
                torch.from_numpy(pimg.copy()),
                torch.tensor(1.0 if prev is not None else 0.0),
                torch.tensor(b if b is not None else [0, 0, 0, 0], dtype=torch.float32),
                torch.tensor(1.0 if b is not None else 0.0),
                torch.from_numpy(ig),
                torch.tensor(min(8, len(ign))),
            )


# ---------------------------------------------------------------- targets and loss


def photometric(x: torch.Tensor) -> torch.Tensor:
    b = x.shape[0]
    d = x.device
    r = lambda *s: torch.rand(*s, device=d)
    mix = torch.eye(3, device=d)[None] + (r(b, 3, 3) - 0.5) * 0.25  # colour casts
    x = torch.einsum("bij,bjhw->bihw", mix, x)
    x = x.clamp(0, 1) ** (0.7 + 0.7 * r(b, 1, 1, 1))  # gamma
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * (0.5 + 0.9 * r(b, 1, 1, 1))  # saturation
    x = (x - 0.5) * (0.7 + 0.6 * r(b, 1, 1, 1)) + 0.5 + (r(b, 1, 1, 1) - 0.5) * 0.3
    # motion blur along a random direction for some images
    if True:
        k = 9
        ang = r(b) * math.pi
        length = 1 + (r(b) * 8).floor()
        t = torch.linspace(-4, 4, k, device=d)
        yy, xx = torch.meshgrid(t, t, indexing="ij")
        dist = (xx[None] * torch.sin(ang)[:, None, None] - yy[None] * torch.cos(ang)[:, None, None]).abs()
        along = (xx[None] * torch.cos(ang)[:, None, None] + yy[None] * torch.sin(ang)[:, None, None]).abs()
        ker = ((dist < 0.5) & (along <= length[:, None, None] / 2)).float()
        use = r(b) < 0.35
        ker = torch.where(use[:, None, None], ker, F.one_hot(torch.tensor(k * k // 2, device=d), k * k).float().view(k, k)[None].expand(b, k, k))
        ker = ker / ker.sum((1, 2), keepdim=True)
        H, W = x.shape[-2:]
        x = F.conv2d(x.reshape(1, b * 3, H, W), ker.repeat_interleave(3, 0)[:, None], padding=k // 2, groups=b * 3).view(b, 3, H, W)
    # low resolution for some images
    low = r(b) < 0.25
    if low.any():
        H, W = x.shape[-2:]
        f = 0.3 + 0.4 * float(r(1))
        small = F.interpolate(F.interpolate(x, size=(int(H * f), int(W * f)), mode="bilinear", align_corners=False), size=(H, W), mode="bilinear", align_corners=False)
        x = torch.where(low[:, None, None, None], small, x)
    x = x + torch.randn_like(x) * (r(b, 1, 1, 1) * 0.04)
    return x.clamp(0, 1)


def build_targets(box, has, ign, n_ign):
    """Centre heat map (B,80,80), weights for negatives (ignore regions get 0), cell indices, sizes, offsets."""
    b = box.shape[0]
    d = box.device
    g = torch.arange(OUT, device=d, dtype=torch.float32) + 0.5
    cx = (box[:, 0] + box[:, 2]) / 2 / STRIDE
    cy = (box[:, 1] + box[:, 3]) / 2 / STRIDE
    w = (box[:, 2] - box[:, 0]).clamp(min=1)
    h = (box[:, 3] - box[:, 1]).clamp(min=1)
    sigma = (0.12 * torch.minimum(w, h) / STRIDE).clamp(min=0.8)
    heat = torch.exp(-((g[None, None, :] - cx[:, None, None]) ** 2 + (g[None, :, None] - cy[:, None, None]) ** 2) / (2 * sigma[:, None, None] ** 2)) * has[:, None, None]
    ix = cx.floor().clamp(0, OUT - 1).long()
    iy = cy.floor().clamp(0, OUT - 1).long()
    heat[torch.arange(b), iy, ix] = torch.where(has > 0, torch.ones_like(has), heat[torch.arange(b), iy, ix])
    weight = torch.ones_like(heat)
    gx = g[None, None, :] * STRIDE
    gy = g[None, :, None] * STRIDE
    for j in range(ign.shape[1]):
        q = ign[:, j]
        inside = (gx >= q[:, 0, None, None]) & (gx <= q[:, 2, None, None]) & (gy >= q[:, 1, None, None]) & (gy <= q[:, 3, None, None])
        inside &= (j < n_ign)[:, None, None]
        weight = torch.where(inside & (heat < 0.5), torch.zeros_like(weight), weight)
    size = torch.stack([w.log(), h.log()], 1)
    offset = torch.stack([cx - ix.float() - 0.5, cy - iy.float() - 0.5], 1)
    return heat, weight, ix, iy, size, offset


def focal(logits, target, weight):
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = target.ge(0.99).float()
    pos_l = torch.log(p) * (1 - p) ** 2 * pos
    neg_l = torch.log(1 - p) * p**2 * (1 - target) ** 4 * (1 - pos) * weight
    return -(pos_l.sum() + neg_l.sum()) / pos.sum().clamp(min=1)


def simulate_memory(box, has, gen=None):
    """Memory maps (B,2,80,80) as they would come from earlier frames: drifted, blurred, sometimes missing or wrong."""
    b, d = box.shape[0], box.device
    r = lambda *s: torch.rand(*s, generator=gen).to(d)
    g = (torch.arange(OUT, device=d, dtype=torch.float32) + 0.5) * STRIDE
    shift = (r(b, 2) - 0.5) * 2 * 0.3 * (box[:, 2:] - box[:, :2]).clamp(min=8)
    scale = 0.85 + 0.3 * r(b, 1)
    c = (box[:, :2] + box[:, 2:]) / 2 + shift
    half = (box[:, 2:] - box[:, :2]) / 2 * scale
    u = r(b)
    wrong = (u >= 0.25) & (u < 0.35)
    c = torch.where(wrong[:, None], r(b, 2) * IN, c)
    inside = ((g[None, None, :] - c[:, 0, None, None]).abs() <= half[:, 0, None, None]) & ((g[None, :, None] - c[:, 1, None, None]).abs() <= half[:, 1, None, None])
    prev = F.avg_pool2d(inside.float()[:, None], 3, 1, 1)[:, 0] * (0.6 + 0.4 * r(b, 1, 1))
    region = F.avg_pool2d(F.avg_pool2d(inside.float()[:, None], 9, 1, 4), 9, 1, 4)[:, 0] * (0.5 + 0.5 * r(b, 1, 1))
    present = (has > 0) | wrong
    none = (u < 0.25) | ~present
    prev = torch.where(none[:, None, None], torch.zeros_like(prev), prev)
    region = torch.where((none | (r(b) < 0.2))[:, None, None], torch.zeros_like(region), region)
    return (torch.stack([prev, region], 1) + 0.04 * r(b, 2, OUT, OUT)).clamp(0, 1)


class Memory:
    def __init__(self, n, device, decay=0.85):
        self.prev = torch.zeros(n, OUT, OUT, device=device)
        self.region = torch.zeros(n, OUT, OUT, device=device)
        self.decay, self.started = decay, False

    def prior(self):
        return torch.stack([self.prev, self.region], 1)

    def update(self, heat, size, offset):
        """Turn this frame's best box into a filled box map, as in training."""
        boxes = decode(heat, size, offset, k=1, threshold=0.3)
        g = (torch.arange(OUT, device=heat.device, dtype=torch.float32) + 0.5) * STRIDE
        m = torch.zeros_like(self.prev)
        for i, bs in enumerate(boxes):
            if bs:
                sc, q = bs[0]
                m[i] = (((g[None, :] >= q[0]) & (g[None, :] <= q[2])) & ((g[:, None] >= q[1]) & (g[:, None] <= q[3]))).float() * sc
        blurred = F.avg_pool2d(F.avg_pool2d(m[:, None], 9, 1, 4), 9, 1, 4)[:, 0]
        self.region = blurred if not self.started else self.decay * self.region + (1 - self.decay) * blurred
        self.prev = F.avg_pool2d(m[:, None], 3, 1, 1)[:, 0]
        self.started = True


# ---------------------------------------------------------------- inference helpers


def letterbox(im: np.ndarray):
    h, w = im.shape[:2]
    side = max(w, h)
    x0, y0 = (w - side) / 2, (h - side) / 2
    s = IN / side
    img = Image.fromarray(im).transform((IN, IN), Image.AFFINE, (1 / s, 0, x0, 0, 1 / s, y0), resample=Image.BILINEAR, fillcolor=(GREY, GREY, GREY))
    return np.asarray(img), (x0, y0, s)


def to_frame(box, tf):
    x0, y0, s = tf
    return [box[0] / s + x0, box[1] / s + y0, box[2] / s + x0, box[3] / s + y0]


def batch(arrs, dev):
    return torch.from_numpy(np.stack(arrs)).to(dev).permute(0, 3, 1, 2).float() / 255


def run_views(model, cur, prev, dev):
    """Model outputs for aligned views; prev entries may be None (no motion for that image)."""
    x = batch(cur, dev)
    if prev is None:
        return model(x)
    has = torch.tensor([p is not None for p in prev], device=dev, dtype=torch.float32)
    px = batch([p if p is not None else c for c, p in zip(cur, prev)], dev)
    return model(x, None, motion_map(x, px, has))


@torch.no_grad()
def find(model, ims: list[np.ndarray], dev, second_look=True, prevs: list | None = None):
    """Best box per frame (frame pixels) from the whole frame, then a second look around it.
    prevs: the frames 0.2 s earlier (or None entries) for the motion input; None = no motion."""
    views = [letterbox(im) for im in ims]
    pviews = [letterbox(p)[0] if p is not None else None for p in prevs] if prevs is not None else None
    first = decode(*run_views(model, [v[0] for v in views], pviews, dev), k=1, threshold=0.05)
    res = []
    for im, (_, tf), bs in zip(ims, views, first):
        res.append({"first": (bs[0][0], to_frame(bs[0][1], tf)) if bs else None})
    if second_look:
        crops, idx = [], []
        for i, (im, r) in enumerate(zip(ims, res)):
            if not r["first"]:
                continue
            b = r["first"][1]
            h, w = im.shape[:2]
            side = max(4 * max(b[2] - b[0], b[3] - b[1]), 0.15 * max(w, h))
            if side >= max(w, h):
                continue
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            x0, y0, s = cx - side / 2, cy - side / 2, IN / side
            p = prevs[i] if prevs is not None else None
            crops.append((warp(im, x0, y0, s), (x0, y0, s), warp(p, x0, y0, s) if p is not None else None))
            idx.append(i)
        if crops:
            second = decode(*run_views(model, [c[0] for c in crops], [c[2] for c in crops] if prevs is not None else None, dev), k=1, threshold=0.05)
            for i, (_, tf, _), bs in zip(idx, crops, second):
                if bs and bs[0][0] >= 0.3:
                    res[i]["second"] = (bs[0][0], to_frame(bs[0][1], tf))
    for r in res:
        r["final"] = r.get("second") or r["first"]
    return res


# ---------------------------------------------------------------- evaluation


@torch.no_grad()
def evaluate(model, samples: Samples, dev, previews):
    model.eval()
    rows = []
    keys = samples.held
    for i in range(0, len(keys), 24):
        chunk = keys[i : i + 24]
        ims = [Samples.load_real(k, samples.targets[k])[0] for k in chunk]
        prevs = [Samples.load_prev(k) for k in chunk]
        plain = find(model, ims, dev, second_look=False)
        for k, im, r, r0 in zip(chunk, ims, find(model, ims, dev, prevs=prevs), plain):
            t = samples.targets[k]
            r["still"] = r0["first"]
            row = {"key": k, "category": t["category"], "kind": t["kind"], "has_prev": prevs[chunk.index(k)] is not None}
            for stage in ("first", "final", "still"):
                b = r[stage]
                row[stage] = b
                if t["kind"] == "target":
                    row[f"{stage}_iou"] = iou(b[1], t["box"]) if b and b[0] >= 0.3 else 0.0
                    # any real cube: the chosen one or another moving cube the teacher saw
                    row[f"{stage}_any"] = bool(b and b[0] >= 0.3 and max([iou(b[1], q) for q in [t["box"]] + t.get("others", [])]) >= 0.5)
            if t["kind"] == "target":
                tb = t["box"]
                row["bucket"] = size_bucket((tb[2] - tb[0]) * (tb[3] - tb[1]) / (t["w"] * t["h"]))
            rows.append(row)

    def summary(rs):
        tg = [r for r in rs if r["kind"] == "target"]
        em = [r for r in rs if r["kind"] == "empty"]
        out = {"frames": len(rs), "with_cube": len(tg), "without_cube": len(em)}
        for stage in ("first", "final", "still"):
            out[f"{stage}_hit"] = sum(r[f"{stage}_iou"] >= 0.5 for r in tg) / max(1, len(tg))
            out[f"{stage}_iou"] = sum(r[f"{stage}_iou"] for r in tg) / max(1, len(tg))
        out["any_hit"] = sum(r["final_any"] for r in tg) / max(1, len(tg))
        out["false_alarm"] = sum(1 for r in em if r["final"] and r["final"][0] >= 0.5) / max(1, len(em)) if em else None
        out["with_motion"] = sum(r["has_prev"] for r in rs) / max(1, len(rs))
        return out

    overall = summary(rows)
    by_cat = [{"name": c, **summary([r for r in rows if r["category"] == c])} for c in sorted({r["category"] for r in rows})]
    by_size = [{"name": bk, **summary([r for r in rows if r.get("bucket") == bk])} for bk in ("tiny (under 1% of frame)", "small (1-5%)", "medium (5-20%)", "large (over 20%)") if any(r.get("bucket") == bk for r in rows)]
    worst = sorted([r for r in rows if r["kind"] == "target"], key=lambda r: r["final_iou"])[:8]

    # renders against exact boxes
    s_hit = 0
    if samples.synth_val:
        for i in range(0, len(samples.synth_val), 32):
            items = samples.synth_val[i : i + 32]
            data = [Samples.load_synth(it) for it in items]
            res = find(model, [d[0] for d in data], dev, second_look=False)
            s_hit += sum(1 for d, r in zip(data, res) if d[1] is not None and r["final"] and r["final"][0] >= 0.3 and iou(r["final"][1], d[1]) >= 0.5)
        n_with = sum(1 for it in samples.synth_val if Samples.load_synth(it)[1] is not None)
        synth = s_hit / max(1, n_with)
    else:
        synth = None

    # stability on 10 fps sequences, with and without memory (no labels needed)
    stab = {}
    seq_out = []
    if previews:
        for use_mem in (False, True):
            ious, claimed = [], 0
            for i in range(0, len(previews), 16):
                group = previews[i : i + 16]
                L = max(len(p["frames"]) for p in group)
                mem = Memory(len(group), dev)
                prev = [None] * len(group)
                for t in range(L):
                    frames = [p["frames"][min(t, len(p["frames"]) - 1)] for p in group]
                    x = batch(frames, dev)
                    if use_mem and t >= 2:
                        px = batch([p["frames"][min(t - 2, len(p["frames"]) - 1)] for p in group], dev)
                        out = model(x, mem.prior(), motion_map(x, px))
                    else:
                        out = model(x, mem.prior() if use_mem else None)
                    if use_mem:
                        mem.update(*out)
                    boxes = decode(*out, k=1, threshold=0.3)
                    for j, bs in enumerate(boxes):
                        cur = bs[0] if bs else None
                        if cur and prev[j]:
                            ious.append(iou(cur[1], prev[j][1]))
                        prev[j] = cur
                        if t == L - 1:
                            claimed += 1 if cur else 0
                            if use_mem:
                                seq_out.append(cur)
            stab["memory" if use_mem else "single"] = {"stability": sum(ious) / max(1, len(ious)), "claimed": claimed / len(previews)}
    model.train()
    return {"overall": overall, "by_category": by_cat, "by_size": by_size, "synth_hit": synth, "stability": stab}, rows, worst, seq_out


def draw(im: np.ndarray, teacher=None, first=None, final=None, size=360) -> bytes:
    img = Image.fromarray(im).convert("RGB")
    dr = ImageDraw.Draw(img)
    lw = max(2, img.width // 200)
    if teacher:
        x0, y0, x1, y1 = teacher
        for k in range(0, int(x1 - x0), 12):  # dashed
            dr.line([(x0 + k, y0), (min(x1, x0 + k + 6), y0)], fill=(255, 255, 255), width=lw)
            dr.line([(x0 + k, y1), (min(x1, x0 + k + 6), y1)], fill=(255, 255, 255), width=lw)
        for k in range(0, int(y1 - y0), 12):
            dr.line([(x0, y0 + k), (x0, min(y1, y0 + k + 6))], fill=(255, 255, 255), width=lw)
            dr.line([(x1, y0 + k), (x1, min(y1, y0 + k + 6))], fill=(255, 255, 255), width=lw)
    if first and first[0] >= 0.3:
        dr.rectangle(first[1], outline=(47, 59, 209), width=lw)
    if final and final[0] >= 0.3:
        dr.rectangle(final[1], outline=(242, 201, 25), width=lw + 1)
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


# ---------------------------------------------------------------- dashboard server


class Live:
    def __init__(self, run, total, batch):
        self.lock = threading.Lock()
        self.images: dict[str, bytes] = {}
        self.state = {"run": run, "status": "starting", "started": time.time(), "step": 0, "total": total, "batch": batch, "device": "", "params": 0,
                      "images_per_s": 0.0, "step_ms": 0.0, "data_wait_ms": 0.0, "lr": 0.0, "grad_norm": 0.0, "gpu_mb": 0.0,
                      "train": [], "evals": [], "latest": None, "best": None, "checkpoint": None, "data": {}, "gallery": [], "worst": [], "sequences": [], "events": [], "preview_step": -1}

    def update(self, **kw):
        with self.lock:
            self.state.update(kw)

    def event(self, text):
        with self.lock:
            self.state["events"].append({"t": time.time(), "step": self.state["step"], "text": text})
            del self.state["events"][:-80]

    def snapshot(self):
        with self.lock:
            s = dict(self.state)
        s["pipeline"] = json.loads(PIPELINE.read_text()) if PIPELINE.exists() else None
        return json.dumps(s).encode()


def serve(live: Live, port: int):
    page = ROOT / "detector_dashboard.html"

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype, cache="no-store"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/":
                self.send(200, page.read_bytes(), "text/html; charset=utf-8")
            elif p == "/state":
                self.send(200, live.snapshot(), "application/json")
            elif p.startswith("/img/"):
                with live.lock:
                    body = live.images.get(p[5:])
                self.send(*(200, body, "image/jpeg", "max-age=3600") if body else (404, b"", "text/plain"))
            elif p.startswith("/label/"):
                f = REAL / "frames" / Path(p[7:]).name
                self.send(*(200, f.read_bytes(), "image/jpeg", "max-age=3600") if f.exists() else (404, b"", "text/plain"))
            else:
                self.send(404, b"", "text/plain")

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()


# ---------------------------------------------------------------- main


def label_stats():
    t = json.loads((REAL / "targets.json").read_text())
    raw = json.loads((REAL / "labels.json").read_text())["frames"]
    by = defaultdict(lambda: defaultdict(int))
    for k, v in t["frames"].items():
        side = "held-out clips" if v["held_out"] else "training clips"
        by[v["category"]][v["kind"]] += 1
        by[v["category"]][side] += 1
    return {"teacher_frames": len(raw), "kinds": {k: sum(1 for v in t["frames"].values() if v["kind"] == k) for k in ("target", "empty", "unsure")},
            "static_removed": sum(len([b for b in v.get("ignore", [])]) for v in t["frames"].values()),
            "by_category": {c: dict(v) for c, v in by.items()},
            "precision_check": json.loads((REAL / "precision.json").read_text()) if (REAL / "precision.json").exists() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=time.strftime("finder-%Y%m%d-%H%M"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)
    run_dir = ROOT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    live = Live(args.run, args.steps, args.batch)
    serve(live, args.port)
    print(f"dashboard: http://127.0.0.1:{args.port}/", flush=True)

    samples = Samples()
    stats = label_stats()
    with_prev = sum((REAL / "prev" / f"{k}.jpg").exists() for k in samples.train + samples.held)
    live.update(data={**stats, "train_frames": len(samples.train), "held_frames": len(samples.held), "renders": len(samples.synth), "with_prev": with_prev})
    live.event(f"Real frames: {len(samples.train):,} for training, {len(samples.held):,} from held-out clips; {len(samples.synth):,} renders")

    # 10 fps preview sequences (letterboxed) for the stability check
    previews = []
    man = PREVIEW / "manifest.json"
    if man.exists():
        for m in json.loads(man.read_text()):
            fr = [np.asarray(Image.open(PREVIEW / f).convert("RGB").resize((IN, IN))) for f in m["files"]]
            previews.append({"frames": fr, **{k: m[k] for k in ("clip", "category", "held_out")}})

    model = CubeFinder().to(dev)
    ema = EMA(model, 0.998)
    live.update(device=str(dev), params=sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW([{"params": model.backbone_parameters(), "lr": args.lr * 0.3}, {"params": model.head_parameters(), "lr": args.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * 0.3, args.lr], total_steps=args.steps, pct_start=0.05)
    loader = iter(torch.utils.data.DataLoader(Stream(samples), batch_size=args.batch, num_workers=args.workers, persistent_workers=True, prefetch_factor=4))
    live.update(status="training")
    live.event("Training started")

    gallery_keys = samples.held[:: max(1, len(samples.held) // 16)][:16]
    hist, evals, best = [], [], None
    t0, seen, wait_acc, comp_acc, n_acc = time.time(), 0, 0.0, 0.0, 0
    for step in range(1, args.steps + 1):
        ta = time.time()
        img, pimg, has_prev, box, has, ign, n_ign = next(loader)
        tb = time.time()
        clean = img.to(dev).permute(0, 3, 1, 2).float() / 255
        keep = has_prev.to(dev) * (torch.rand(clean.shape[0], device=dev) > 0.15).float()  # sometimes no earlier frame
        motion = motion_map(clean, pimg.to(dev).permute(0, 3, 1, 2).float() / 255, keep)
        x = photometric(clean)
        box, has, ign, n_ign = box.to(dev), has.to(dev), ign.to(dev), n_ign.to(dev)
        heat_t, weight, ix, iy, size_t, off_t = build_targets(box, has, ign, n_ign)
        heat, size, off = model(x, simulate_memory(box, has), motion)
        bi = torch.arange(x.shape[0], device=dev)
        l_heat = focal(heat, heat_t, weight)
        sel = has > 0
        l_size = (F.l1_loss(size[bi, :, iy, ix][sel], size_t[sel]) if sel.any() else heat.sum() * 0)
        l_off = (F.l1_loss(off[bi, :, iy, ix][sel], off_t[sel]) if sel.any() else heat.sum() * 0)
        loss = l_heat + l_size + l_off
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0))
        opt.step()
        sched.step()
        ema.update(model, step)
        seen += x.shape[0]
        wait_acc += tb - ta
        comp_acc += time.time() - tb
        n_acc += 1
        if step % 25 == 0:
            if dev.type == "mps":
                torch.mps.synchronize()
            hist.append([step, loss.item(), l_heat.item(), l_size.item(), l_off.item(), sched.get_last_lr()[1], gn])
            live.update(step=step, images_per_s=seen / (time.time() - t0), step_ms=1000 * (wait_acc + comp_acc) / n_acc, data_wait_ms=1000 * wait_acc / n_acc,
                        lr=sched.get_last_lr()[1], grad_norm=gn, gpu_mb=torch.mps.current_allocated_memory() / 2**20 if dev.type == "mps" else 0, train=hist[-3000:])
            wait_acc = comp_acc = 0.0
            n_acc = 0
        if step % args.every == 0 or step == args.steps:
            res, rows, worst, seq_out = evaluate(ema.model, samples, dev, previews)
            evals.append({"step": step, **res})
            o = res["overall"]
            score = o["final_hit"] - 0.5 * (o["false_alarm"] or 0)
            imgs = {}
            byk = {r["key"]: r for r in rows}
            gallery = []
            for k in gallery_keys:
                r = byk[k]
                t = samples.targets[k]
                imgs[f"g{len(gallery)}"] = draw(Samples.load_real(k, t)[0], t.get("box"), r["first"], r["final"])
                gallery.append({"i": len(gallery), "key": k, "category": t["category"], "kind": t["kind"], "iou": r.get("final_iou"), "score": r["final"][0] if r["final"] else 0})
            worst_out = []
            for r in worst:
                t = samples.targets[r["key"]]
                imgs[f"w{len(worst_out)}"] = draw(Samples.load_real(r["key"], t)[0], t.get("box"), r["first"], r["final"])
                worst_out.append({"i": len(worst_out), "key": r["key"], "category": t["category"], "iou": r["final_iou"], "score": r["final"][0] if r["final"] else 0})
            seqs = []
            for j, (p, b) in enumerate(zip(previews, seq_out)):
                imgs[f"s{j}"] = draw(p["frames"][-1], None, None, b)
                seqs.append({"i": j, "clip": p["clip"], "category": p["category"], "held_out": p["held_out"], "claimed": b is not None, "score": b[0] if b else 0})
            with live.lock:
                live.images = imgs
            torch.save({"model": ema.model.state_dict(), "step": step, "metrics": res}, run_dir / "last.pt")
            ck = {"step": step, "t": time.time()}
            if best is None or score > best["score"]:
                best = {"step": step, "score": score, "hit": o["final_hit"], "false_alarm": o["false_alarm"]}
                torch.save({"model": ema.model.state_dict(), "step": step, "metrics": res}, run_dir / "best.pt")
                live.event(f"New best: cube found in {o['final_hit'] * 100:.1f}% of held-out frames")
            (run_dir / "evals.json").write_text(json.dumps(evals))
            live.update(evals=[{k: v for k, v in e.items() if k != "by_category" and k != "by_size"} for e in evals], latest=res, best=best, checkpoint=ck, gallery=gallery, worst=worst_out, sequences=seqs, preview_step=step)
            st = res["stability"].get("memory", {})
            live.event(f"Held-out: a real cube found {o['any_hit'] * 100:.0f}%, the solved cube {o['final_hit'] * 100:.0f}% (first look {o['first_hit'] * 100:.0f}%, without motion {o['still_hit'] * 100:.0f}%), false alarms {((o['false_alarm'] or 0) * 100):.0f}%, frame-to-frame overlap {st.get('stability', 0) * 100:.0f}% with memory")
            print(f"step {step}: loss {loss.item():.3f} held-out any cube {o['any_hit']:.3f} hit {o['final_hit']:.3f} (first {o['first_hit']:.3f}, no motion {o['still_hit']:.3f}) iou {o['final_iou']:.3f} false alarm {o['false_alarm']} renders {res['synth_hit']}", flush=True)
    live.update(status="finished", step=args.steps)
    live.event("Training finished")
    (run_dir / "DONE").write_text("ok")
    print("finished; dashboard stays up until this process is stopped", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
