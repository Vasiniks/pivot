"""Train CubeNet with a live dashboard.

    python3 training/train.py --port 8765

Data: shards written by scripts/gen-train-data.ts into training/data/synth
(rescanned while training, so generation can run alongside). Shard 0 is held
out for validation. Real frames in training/data/real-preview have no labels:
the dashboard shows the model's output on them so generalisation can be judged
by eye. Checkpoints and history go to training/runs/<run>/.
"""
import argparse
import io
import json
import math
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from model import CubeNet, VideoMemory, peaks

ROOT = Path(__file__).resolve().parent
SIZE, OUT = 256, 64
MAX_TILES = 54


# ---------------------------------------------------------------- data


def convex_hull(pts):
    pts = sorted(set(pts))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


class Shard:
    def __init__(self, base: Path):
        meta = json.loads(base.with_suffix(".json").read_text())
        self.n = meta["count"]
        self.pixels = np.memmap(base.with_suffix(".u8"), dtype=np.uint8, mode="r", shape=(self.n, SIZE, SIZE, 3))
        self.corners = np.zeros((self.n, 8, 3), np.float32)
        self.tiles = np.zeros((self.n, MAX_TILES, 3), np.float32)
        self.mask = np.zeros((self.n, OUT, OUT), np.uint8)
        # per-image conditions, for the held-out breakdown
        self.meta = {k: np.zeros(self.n, bool) for k in ("stickerless", "turning", "small", "partial")}
        for i, lab in enumerate(meta["labels"]):
            c = np.asarray(lab["corners"], np.float32)
            self.corners[i] = c
            t = np.asarray(lab["tiles"], np.float32).reshape(-1, 3)[:MAX_TILES]
            self.tiles[i, : len(t), :2] = t[:, :2]
            self.tiles[i, : len(t), 2] = 1
            # the silhouette of a convex body is the hull of its projected corners
            hull = convex_hull([(float(x) * OUT / SIZE, float(y) * OUT / SIZE) for x, y, _ in c])
            im = Image.new("L", (OUT, OUT))
            if len(hull) >= 3:
                ImageDraw.Draw(im).polygon(hull, fill=1)
            self.mask[i] = np.asarray(im)
            span = max(c[:, 0].max() - c[:, 0].min(), c[:, 1].max() - c[:, 1].min()) / SIZE
            vis = c[c[:, 2] > 0]
            self.meta["stickerless"][i] = bool(lab.get("stickerless"))
            self.meta["turning"][i] = bool(lab.get("turning"))
            self.meta["small"][i] = span < 0.3
            self.meta["partial"][i] = bool(((vis[:, :2] < 0) | (vis[:, :2] >= SIZE)).any())


class Data:
    def __init__(self, folder: Path):
        self.folder = folder
        self.shards: dict[str, Shard] = {}
        self.val: Shard | None = None
        self.rescan()

    def rescan(self):
        for js in sorted(self.folder.glob("shard_*.json")):
            base = js.with_suffix("")
            if base.name in self.shards or (self.val and base.name == "shard_0000"):
                continue
            if not base.with_suffix(".u8").exists():
                continue
            sh = Shard(base)
            if base.name == "shard_0000":
                self.val = sh
            else:
                self.shards[base.name] = sh

    @property
    def count(self) -> int:
        return sum(s.n for s in self.shards.values())

    def batch(self, b: int):
        shards = list(self.shards.values())
        picks = [(random.choice(shards), None) for _ in range(b)]
        picks = [(s, random.randrange(s.n)) for s, _ in picks]
        return (
            np.stack([s.pixels[i] for s, i in picks]),
            np.stack([s.corners[i] for s, i in picks]),
            np.stack([s.tiles[i] for s, i in picks]),
            np.stack([s.mask[i] for s, i in picks]),
        )


def to_device(batch, dev):
    px, corners, tiles, mask = batch
    x = torch.from_numpy(px).to(dev).permute(0, 3, 1, 2).float() / 255
    return x, torch.from_numpy(corners).to(dev), torch.from_numpy(tiles).to(dev), torch.from_numpy(mask).to(dev).float()


def augment(x, corners, tiles, mask):
    """Photometric changes plus horizontal flips (labels have no handedness)."""
    b = x.shape[0]
    flip = torch.rand(b, device=x.device) < 0.5
    if flip.any():
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        mask = torch.where(flip[:, None, None], mask.flip(-1), mask)
        corners = corners.clone()
        tiles = tiles.clone()
        corners[flip, :, 0] = SIZE - corners[flip, :, 0]
        tiles[flip, :, 0] = SIZE - tiles[flip, :, 0]
    gain = 0.8 + 0.4 * torch.rand(b, 3, 1, 1, device=x.device)
    bright = (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.3
    contrast = 0.7 + 0.6 * torch.rand(b, 1, 1, 1, device=x.device)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * contrast + mean
    x = x * gain + bright
    blur = torch.rand(b, device=x.device) < 0.25
    if blur.any():
        x = torch.where(blur[:, None, None, None], F.avg_pool2d(x, 3, 1, 1), x)
    x = x + torch.randn_like(x) * (torch.rand(b, 1, 1, 1, device=x.device) * 0.04)
    return x.clamp(0, 1), corners, tiles, mask


def _warp(m, theta):
    grid = F.affine_grid(theta, m.shape, align_corners=False)
    return F.grid_sample(m, grid, align_corners=False, padding_mode="zeros")


def simulate_memory(mask, gen: torch.Generator | None = None):
    """Memory maps as they would come from earlier frames, made from the true cube area.

    mask (B,64,64) -> (B,2,64,64). Per image: 25% no memory (first frame),
    10% a wrong memory (the cube was elsewhere), otherwise the truth drifted,
    rescaled, blurred and weakened; the slow region map is wider and sometimes
    missing on its own.
    """
    b, dev = mask.shape[0], mask.device
    r = lambda *shape: torch.rand(*shape, generator=gen, device="cpu").to(dev)
    m = mask[:, None]

    def affine(shift, scale_lo, scale_hi):
        s = scale_lo + (scale_hi - scale_lo) * r(b)
        t = (r(b, 2) - 0.5) * 2 * shift
        theta = torch.zeros(b, 2, 3, device=dev)
        theta[:, 0, 0] = 1 / s
        theta[:, 1, 1] = 1 / s
        theta[:, :, 2] = t
        return theta

    prev = _warp(m, affine(0.2, 0.85, 1.15))  # drift up to ~6 map cells
    prev = F.avg_pool2d(prev, 3, 1, 1) * (0.6 + 0.4 * r(b, 1, 1, 1))
    wrong = _warp(m, affine(1.0, 0.7, 1.3))
    u = r(b)
    prev = torch.where((u < 0.25)[:, None, None, None], torch.zeros_like(prev), prev)
    prev = torch.where(((u >= 0.25) & (u < 0.35))[:, None, None, None], wrong, prev)
    region = _warp(m, affine(0.12, 1.0, 1.5))
    for _ in range(2):
        region = F.avg_pool2d(region, 9, 1, 4)
    region = region * (0.5 + 0.5 * r(b, 1, 1, 1))
    region = torch.where((u < 0.25)[:, None, None, None] | (r(b) < 0.2)[:, None, None, None], torch.zeros_like(region), region)
    region = torch.where(((u >= 0.25) & (u < 0.35))[:, None, None, None], F.avg_pool2d(wrong, 9, 1, 4), region)
    noise = 0.05 * r(b, 2, 64, 64)
    return (torch.cat([prev, region], 1) + noise).clamp(0, 1)


def heatmaps(points, valid, sigma: float):
    """points (B,K,2) in input pixels, valid (B,K) -> (B,OUT,OUT) max of gaussians."""
    dev = points.device
    g = torch.arange(OUT, device=dev, dtype=torch.float32)
    u = points[..., 0] * OUT / SIZE - 0.5
    v = points[..., 1] * OUT / SIZE - 0.5
    dx = (g[None, None, None, :] - u[..., None, None]) ** 2
    dy = (g[None, None, :, None] - v[..., None, None]) ** 2
    h = torch.exp(-(dx + dy) / (2 * sigma * sigma)) * valid[..., None, None]
    return h.amax(1)


def focal_loss(logits, target):
    """CenterNet-style penalty-reduced focal loss."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = target.ge(0.99).float()
    neg = 1 - pos
    pos_loss = torch.log(p) * (1 - p) ** 2 * pos
    neg_loss = torch.log(1 - p) * p**2 * (1 - target) ** 4 * neg
    n = pos.sum().clamp(min=1)
    return -(pos_loss.sum() + neg_loss.sum()) / n


def targets(corners, tiles):
    hc = heatmaps(corners[..., :2], corners[..., 2], 1.0)
    ht = heatmaps(tiles[..., :2], tiles[..., 2], 0.8)
    return hc, ht


def losses(out, corners, tiles, mask):
    hc, ht = targets(corners, tiles)
    lm = F.binary_cross_entropy_with_logits(out[:, 0], mask)
    lc = focal_loss(out[:, 1], hc)
    lt = focal_loss(out[:, 2], ht)
    return lm + lc + 0.5 * lt, {"mask": lm.item(), "corners": lc.item(), "tiles": lt.item()}


# ---------------------------------------------------------------- evaluation


def match(pred, truth, tol):
    """Greedy matching of predicted to true points: (true positives, #pred, #truth)."""
    used = set()
    tp = 0
    for x, y, _ in pred:
        best, bd = None, tol
        for j, (tx, ty) in enumerate(truth):
            d = math.hypot(x - tx, y - ty)
            if j not in used and d <= bd:
                best, bd = j, d
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(pred), len(truth)


GROUPS = [
    ("All held-out images", lambda m, i: True),
    ("Stickerless cube", lambda m, i: m["stickerless"][i]),
    ("Stickered cube", lambda m, i: not m["stickerless"][i]),
    ("A layer mid-turn", lambda m, i: m["turning"][i]),
    ("No layer turning", lambda m, i: not m["turning"][i]),
    ("Small cube (under 30% of frame)", lambda m, i: m["small"][i]),
    ("Large cube", lambda m, i: not m["small"][i]),
    ("Partly out of frame", lambda m, i: m["partial"][i]),
]


def f1(tp, npred, ntrue):
    return 2 * tp / max(1, npred + ntrue)


@torch.no_grad()
def evaluate(model, val: Shard, dev, memory: bool = False):
    """Scores on every held-out image, overall, per condition, and the hardest cases.

    memory=False: no memory (a first frame). memory=True: memory simulated from
    the truth as in training, with a fixed random seed so runs are comparable.
    """
    model.eval()
    gen = torch.Generator().manual_seed(1234)
    per = []  # (inter, union, ctp, cnp, cnt, ttp, tnp, tnt)
    scale = SIZE / OUT
    for s in range(0, val.n, 64):
        idx = list(range(s, min(val.n, s + 64)))
        x = torch.from_numpy(np.stack([val.pixels[i] for i in idx])).to(dev).permute(0, 3, 1, 2).float() / 255
        prior = simulate_memory(torch.from_numpy(val.mask[idx]).float().to(dev), gen) if memory else None
        out = torch.sigmoid(model(x, prior)).cpu()
        for k, i in enumerate(idx):
            m = out[k, 0] > 0.5
            gt = torch.from_numpy(val.mask[i]).bool()
            pc = [((px + 0.5) * scale, (py + 0.5) * scale, p) for px, py, p in peaks(out[k, 1])]
            tc = [(cx, cy) for cx, cy, v in val.corners[i] if v > 0 and 0 <= cx < SIZE and 0 <= cy < SIZE]
            pt = [((px + 0.5) * scale, (py + 0.5) * scale, p) for px, py, p in peaks(out[k, 2])]
            tt = [(tx, ty) for tx, ty, v in val.tiles[i] if v > 0 and 0 <= tx < SIZE and 0 <= ty < SIZE]
            per.append(((m & gt).sum().item(), (m | gt).sum().item(), *match(pc, tc, 6), *match(pt, tt, 5)))
    model.train()
    per = np.asarray(per, np.float64)

    def summarise(rows):
        t = rows.sum(0)
        return {
            "images": int(len(rows)),
            "mask_iou": float(t[0] / max(1, t[1])),
            "corner_precision": float(t[2] / max(1, t[3])),
            "corner_recall": float(t[2] / max(1, t[4])),
            "tile_precision": float(t[5] / max(1, t[6])),
            "tile_recall": float(t[5] / max(1, t[7])),
        }

    overall = summarise(per)
    groups = []
    for name, pred in GROUPS:
        sel = [i for i in range(val.n) if pred(val.meta, i)]
        if sel:
            groups.append({"name": name, **summarise(per[sel])})
    iou_i = per[:, 0] / np.maximum(1, per[:, 1])
    cf1 = np.array([f1(r[2], r[3], r[4]) for r in per])
    hardest = [int(i) for i in np.argsort(0.5 * iou_i + 0.5 * cf1)[:8]]
    score = (overall["mask_iou"] + f1(per[:, 2].sum(), per[:, 3].sum(), per[:, 4].sum()) + f1(per[:, 5].sum(), per[:, 6].sum(), per[:, 7].sum())) / 3
    return overall, groups, hardest, [{"iou": float(iou_i[i]), "corner_f1": float(cf1[i])} for i in hardest], score


def real_stats(out: torch.Tensor) -> dict:
    """Whether the model claims a cube in an unlabelled real frame (not a check that it is right)."""
    m = torch.sigmoid(out[0])
    sel = m > 0.5
    area = float(sel.float().mean())
    conf = float(m[sel].mean()) if sel.any() else 0.0
    corners = len(peaks(torch.sigmoid(out[1]), 0.4))
    tiles = len(peaks(torch.sigmoid(out[2]), 0.4))
    found = 0.002 < area < 0.7 and conf > 0.75 and corners >= 3 and tiles >= 4
    return {"area": area, "confidence": conf, "corners": corners, "tiles": tiles, "found": found}


def overlay(img_u8: np.ndarray, out: torch.Tensor) -> Image.Image:
    """Image with the predicted mask (tint), corners (rings) and tile centres (dots)."""
    im = Image.fromarray(img_u8).convert("RGB")
    m = torch.sigmoid(out[0]).numpy()
    tint = Image.fromarray((np.clip(m, 0, 1) * 110).astype(np.uint8)).resize((SIZE, SIZE), Image.BILINEAR)
    im = Image.composite(Image.new("RGB", im.size, (47, 59, 209)), im, tint)
    dr = ImageDraw.Draw(im)
    s = SIZE / OUT
    for x, y, p in peaks(torch.sigmoid(out[2]), 0.3):
        cx, cy = (x + 0.5) * s, (y + 0.5) * s
        dr.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(255, 255, 255), outline=(30, 33, 37))
    for x, y, p in peaks(torch.sigmoid(out[1]), 0.3):
        cx, cy = (x + 0.5) * s, (y + 0.5) * s
        dr.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], outline=(242, 201, 25), width=2)
    return im


MAP_COLOURS = {"mask": (47, 59, 209), "corners": (242, 201, 25), "tiles": (18, 158, 79)}


def heat_image(logits: torch.Tensor, colour) -> Image.Image:
    v = torch.sigmoid(logits).numpy()[..., None]
    bg = np.array([30, 33, 37], np.float32)
    rgb = bg * (1 - v) + np.array(colour, np.float32) * v
    return Image.fromarray(rgb.astype(np.uint8)).resize((SIZE, SIZE), Image.NEAREST)


def png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- dashboard


class Live:
    """State shared with the dashboard. Images are rendered on request from the latest outputs."""

    def __init__(self, run: str, total: int, batch: int):
        self.lock = threading.Lock()
        self.started = time.time()
        self.state = {
            "run": run,
            "status": "starting",
            "started": self.started,
            "step": 0,
            "total": total,
            "batch": batch,
            "images_per_s": 0.0,
            "step_ms": 0.0,
            "lr": 0.0,
            "grad_norm": 0.0,
            "gpu_mb": 0.0,
            "train_images": 0,
            "val_images": 0,
            "shards": 0,
            "device": "",
            "params": 0,
            "train": [],  # [step, loss, mask, corners, tiles, lr, grad_norm]
            "val": [],  # [step, overall metrics]
            "groups": [],
            "real_rate": [],  # [step, share with memory, {category: share}, share without memory]
            "val_memory": [],  # [step, overall metrics with memory]
            "groups_memory": [],
            "best": None,
            "checkpoint": None,
            "preview_step": -1,
            "synth": [],
            "hardest": [],
            "real": [],
            "catalogue": [],
            "events": [],
        }
        self.outputs: dict[str, tuple[list[np.ndarray], torch.Tensor]] = {}
        self.extra: dict = {}
        self.cache: dict[str, bytes] = {}

    def update(self, **kw):
        with self.lock:
            self.state.update(kw)

    def event(self, text: str):
        with self.lock:
            ev = self.state["events"]
            ev.append({"t": time.time(), "step": self.state["step"], "text": text})
            del ev[:-60]

    def snapshot(self) -> bytes:
        with self.lock:
            return json.dumps(self.state).encode()

    def set_outputs(self, outputs, extra=None):
        with self.lock:
            self.outputs = outputs
            self.extra = extra or {}
            self.cache = {}

    def image(self, path: str) -> bytes | None:
        """path: overlay/<kind>/<i>, map/<kind>/<i>/<mask|corners|tiles>, input/<kind>/<i>,
        memory/<i>/<prev|region> (the memory used for real frame i), seq/<i>/<k>."""
        with self.lock:
            if path in self.cache:
                return self.cache[path]
            parts = path.split("/")
            if parts[0] in ("memory", "seq"):
                try:
                    i = int(parts[1])
                    if parts[0] == "memory":
                        body = png(heat_image(torch.logit(self.extra["memory"][i, ("prev", "region").index(parts[2])].clamp(1e-4, 1 - 1e-4)), (150, 156, 163)))
                    else:
                        body = png(Image.fromarray(self.extra["seq"][i][int(parts[2])]))
                except (KeyError, IndexError, ValueError):
                    return None
                self.cache[path] = body
                return body
            try:
                imgs, outs = self.outputs[parts[1]]
                i = int(parts[2])
                img, out = imgs[i], outs[i]
            except (KeyError, IndexError, ValueError):
                return None
            if parts[0] == "overlay":
                body = png(overlay(img, out))
            elif parts[0] == "input":
                body = png(Image.fromarray(img))
            elif parts[0] == "map" and len(parts) == 4 and parts[3] in MAP_COLOURS:
                body = png(heat_image(out[("mask", "corners", "tiles").index(parts[3])], MAP_COLOURS[parts[3]]))
            else:
                return None
            self.cache[path] = body
            return body


def serve(live: Live, port: int):
    page_path = ROOT / "dashboard.html"

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store" if ctype != "image/png" else "max-age=3600")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self.send(200, page_path.read_bytes(), "text/html; charset=utf-8")
            elif path == "/state":
                self.send(200, live.snapshot(), "application/json")
            elif path.startswith("/img/"):
                body = live.image(path[5:].removesuffix(".png"))
                self.send(*(200, body, "image/png") if body else (404, b"", "text/plain"))
            else:
                self.send(404, b"", "text/plain")

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# ---------------------------------------------------------------- main


def gpu_mb(dev) -> float:
    try:
        if dev.type == "mps":
            return torch.mps.current_allocated_memory() / 2**20
        if dev.type == "cuda":
            return torch.cuda.memory_allocated() / 2**20
    except Exception:
        pass
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "synth"))
    ap.add_argument("--real", default=str(ROOT / "data" / "real-preview"))
    ap.add_argument("--run", default=time.strftime("cubenet-%Y%m%d-%H%M"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--every", type=int, default=250, help="evaluate and refresh previews every N steps")
    args = ap.parse_args()

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)
    random.seed(0)
    run_dir = ROOT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    live = Live(args.run, args.steps, args.batch)
    serve(live, args.port)
    print(f"dashboard: http://127.0.0.1:{args.port}/", flush=True)

    model = CubeNet().to(dev)
    live.update(device=str(dev), params=sum(p.numel() for p in model.parameters()))

    real_dir = Path(args.real)
    manifest_path = real_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else [{"files": [p.name], "category": "other", "clip": p.stem, "channel": None, "t": None} for p in sorted(real_dir.glob("*.png"))]
    load = lambda name: np.asarray(Image.open(real_dir / name).convert("RGB").resize((SIZE, SIZE)))
    real_seq = [[load(n) for n in f["files"]] for f in manifest]
    real = [seq[-1] for seq in real_seq]
    catalogue_path = real_dir / "catalogue.json"
    live.update(catalogue=json.loads(catalogue_path.read_text()) if catalogue_path.exists() else [])
    live.event(f"Loaded {len(real)} real preview frames from {len({f['clip'] for f in manifest})} clips")

    data = Data(Path(args.data))
    while not data.shards or data.val is None:
        live.update(status="waiting for training data")
        time.sleep(3)
        data.rescan()
    live.update(train_images=data.count, val_images=data.val.n, shards=len(data.shards) + 1)
    live.event(f"Training on {data.count:,} rendered images; {data.val.n} held out")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    live.update(status="training")
    t0, seen = time.time(), 0
    history_train, history_val, history_val_m, real_rate = [], [], [], []
    best = None
    step_t = time.time()
    for step in range(1, args.steps + 1):
        x, corners, tiles, mask = augment(*to_device(data.batch(args.batch), dev))
        out = model(x, simulate_memory(mask))
        loss, parts = losses(out, corners, tiles, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0))
        opt.step()
        sched.step()
        seen += x.shape[0]

        if step % 25 == 0:
            now = time.time()
            rate = seen / (now - t0)
            lr = sched.get_last_lr()[0]
            history_train.append([step, loss.item(), parts["mask"], parts["corners"], parts["tiles"], lr, grad_norm])
            live.update(step=step, images_per_s=rate, step_ms=(now - step_t) / 25 * 1000, lr=lr, grad_norm=grad_norm,
                        gpu_mb=gpu_mb(dev), train=history_train[-2000:])
            step_t = now
        if step % args.every == 0 or step == args.steps:
            before = data.count
            data.rescan()
            if data.count != before:
                live.event(f"Found new training data: {data.count - before:,} images")
                live.update(train_images=data.count, shards=len(data.shards) + 1)
            overall, groups, hardest, hardest_scores, score = evaluate(model, data.val, dev)
            overall_m, groups_m, _, _, _ = evaluate(model, data.val, dev, memory=True)
            history_val.append([step, overall])
            history_val_m.append([step, overall_m])

            model.eval()
            with torch.no_grad():
                synth = [np.asarray(data.val.pixels[i]) for i in range(8)]
                hard = [np.asarray(data.val.pixels[i]) for i in hardest]
                single = synth + hard + real
                outs = []
                for k in range(0, len(single), 64):
                    xs = torch.from_numpy(np.stack(single[k : k + 64])).to(dev).permute(0, 3, 1, 2).float() / 255
                    outs.append(model(xs).cpu())
                outs = torch.cat(outs)
                # real clips with memory: run each short sequence frame by frame
                o_mem, mem_used = [], []
                for k in range(0, len(real_seq), 32):
                    group = real_seq[k : k + 32]
                    length = max(len(q) for q in group)
                    mem = VideoMemory(len(group), dev)
                    for t in range(length):
                        frames = np.stack([q[min(t, len(q) - 1)] for q in group])
                        xs = torch.from_numpy(frames).to(dev).permute(0, 3, 1, 2).float() / 255
                        prior = mem.prior()
                        o = model(xs, prior)
                        mem.update(o)
                    o_mem.append(o.cpu())
                    mem_used.append(prior.cpu())
                o_mem = torch.cat(o_mem) if o_mem else torch.zeros(0, 3, OUT, OUT)
                mem_used = torch.cat(mem_used) if mem_used else torch.zeros(0, 2, OUT, OUT)
            model.train()
            o_synth, o_hard, o_cold = outs[:8], outs[8 : 8 + len(hard)], outs[8 + len(hard) :]
            live.set_outputs(
                {"synth": (synth, o_synth), "hardest": (hard, o_hard), "real": (real, o_mem), "realcold": (real, o_cold)},
                {"memory": mem_used, "seq": real_seq},
            )

            rs = [real_stats(o) for o in o_mem]
            rs_cold = [real_stats(o) for o in o_cold]
            cats: dict[str, list[bool]] = {}
            for f, r in zip(manifest, rs):
                cats.setdefault(f["category"], []).append(r["found"])
            share = sum(r["found"] for r in rs) / max(1, len(rs))
            share_cold = sum(r["found"] for r in rs_cold) / max(1, len(rs_cold))
            real_rate.append([step, share, {c: sum(v) / len(v) for c, v in cats.items()}, share_cold])

            torch.save({"model": model.state_dict(), "step": step, "metrics": overall}, run_dir / "last.pt")
            checkpoint = {"step": step, "t": time.time()}
            if best is None or score > best["score"]:
                best = {"step": step, "score": score, **overall}
                torch.save({"model": model.state_dict(), "step": step, "metrics": overall}, run_dir / "best.pt")
                live.event(f"New best on held-out renders: {score * 100:.1f}% combined score")
            (run_dir / "history.json").write_text(json.dumps({"train": history_train, "val": history_val, "val_memory": history_val_m, "real_rate": real_rate}))
            live.update(
                val=history_val,
                val_memory=history_val_m,
                groups=groups,
                groups_memory=groups_m,
                real_rate=real_rate,
                best=best,
                checkpoint=checkpoint,
                preview_step=step,
                synth=[{"i": i} for i in range(len(synth))],
                hardest=[{"i": k, **sc} for k, sc in enumerate(hardest_scores)],
                real=[{"i": k, **{a: b for a, b in f.items() if a != "files"}, "frames": len(f["files"]), **r, "cold": rc} for k, (f, r, rc) in enumerate(zip(manifest, rs, rs_cold))],
            )
            live.event(f"Evaluated: cube area {overall['mask_iou'] * 100:.0f}% ({overall_m['mask_iou'] * 100:.0f}% with memory), corners found {overall['corner_recall'] * 100:.0f}%, real frames with a cube claimed {share * 100:.0f}% ({share_cold * 100:.0f}% without memory)")
            print(f"step {step}: loss {loss.item():.3f} score {score:.3f} real {share:.2f} " + " ".join(f"{k} {v:.3f}" for k, v in overall.items() if k != "images"), flush=True)

    live.update(status="finished", step=args.steps)
    live.event("Training finished")
    print("finished; dashboard stays up until you stop this process", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
