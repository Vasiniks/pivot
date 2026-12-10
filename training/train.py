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

from model import CubeNet, peaks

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


@torch.no_grad()
def evaluate(model, val: Shard, dev, n=256):
    model.eval()
    n = min(n, val.n)
    inter = union = 0.0
    c_stats = np.zeros(3)
    t_stats = np.zeros(3)
    for s in range(0, n, 64):
        idx = list(range(s, min(n, s + 64)))
        x = torch.from_numpy(np.stack([val.pixels[i] for i in idx])).to(dev).permute(0, 3, 1, 2).float() / 255
        out = torch.sigmoid(model(x)).cpu()
        for k, i in enumerate(idx):
            m = out[k, 0] > 0.5
            gt = torch.from_numpy(val.mask[i]).bool()
            inter += (m & gt).sum().item()
            union += (m | gt).sum().item()
            scale = SIZE / OUT
            pc = [((px + 0.5) * scale, (py + 0.5) * scale, p) for px, py, p in peaks(out[k, 1])]
            tc = [(cx, cy) for cx, cy, v in val.corners[i] if v > 0 and 0 <= cx < SIZE and 0 <= cy < SIZE]
            c_stats += match(pc, tc, 6)
            pt = [((px + 0.5) * scale, (py + 0.5) * scale, p) for px, py, p in peaks(out[k, 2])]
            tt = [(tx, ty) for tx, ty, v in val.tiles[i] if v > 0 and 0 <= tx < SIZE and 0 <= ty < SIZE]
            t_stats += match(pt, tt, 5)
    model.train()
    pr = lambda s: (s[0] / max(1, s[1]), s[0] / max(1, s[2]))
    cp, cr = pr(c_stats)
    tp_, tr = pr(t_stats)
    return {"mask_iou": inter / max(1, union), "corner_precision": cp, "corner_recall": cr, "tile_precision": tp_, "tile_recall": tr}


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


def png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- dashboard


class Live:
    def __init__(self, run: str, total: int):
        self.lock = threading.Lock()
        self.state = {
            "run": run,
            "status": "starting",
            "step": 0,
            "total": total,
            "images_per_s": 0.0,
            "train_images": 0,
            "device": "",
            "params": 0,
            "train": [],  # [step, loss, mask, corners, tiles]
            "val": [],  # [step, metrics...]
            "preview_step": -1,
            "synth": [],
            "real": [],
        }
        self.images: dict[str, bytes] = {}

    def update(self, **kw):
        with self.lock:
            self.state.update(kw)

    def snapshot(self) -> bytes:
        with self.lock:
            return json.dumps(self.state).encode()


def serve(live: Live, port: int):
    page = (ROOT / "dashboard.html").read_bytes()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif path == "/state":
                self.send(200, live.snapshot(), "application/json")
            elif path.startswith("/img/"):
                with live.lock:
                    body = live.images.get(path[5:])
                if body is None:
                    self.send(404, b"", "text/plain")
                else:
                    self.send(200, body, "image/png")
            else:
                self.send(404, b"", "text/plain")

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# ---------------------------------------------------------------- main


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

    live = Live(args.run, args.steps)
    serve(live, args.port)
    print(f"dashboard: http://127.0.0.1:{args.port}/", flush=True)

    model = CubeNet().to(dev)
    live.update(device=str(dev), params=sum(p.numel() for p in model.parameters()))
    real = [(p.stem, np.asarray(Image.open(p).convert("RGB").resize((SIZE, SIZE)))) for p in sorted(Path(args.real).glob("*.png"))]

    data = Data(Path(args.data))
    while not data.shards or data.val is None:
        live.update(status="waiting for training data")
        time.sleep(3)
        data.rescan()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    live.update(status="training")
    t0, seen = time.time(), 0
    history_train, history_val = [], []
    for step in range(1, args.steps + 1):
        x, corners, tiles, mask = augment(*to_device(data.batch(args.batch), dev))
        out = model(x)
        loss, parts = losses(out, corners, tiles, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        seen += x.shape[0]

        if step % 25 == 0:
            rate = seen / (time.time() - t0)
            history_train.append([step, loss.item(), parts["mask"], parts["corners"], parts["tiles"], sched.get_last_lr()[0]])
            live.update(step=step, images_per_s=rate, train_images=data.count, train=history_train[-2000:])
        if step % args.every == 0 or step == args.steps:
            data.rescan()
            metrics = evaluate(model, data.val, dev)
            history_val.append([step, metrics])
            # previews: held-out renders and real frames
            model.eval()
            with torch.no_grad():
                synth = [data.val.pixels[i] for i in range(8)]
                xs = torch.from_numpy(np.stack(synth + [r for _, r in real])).to(dev).permute(0, 3, 1, 2).float() / 255
                outs = model(xs).cpu()
            model.train()
            imgs = {}
            for i in range(len(synth)):
                imgs[f"synth{i}"] = png(overlay(synth[i], outs[i]))
            for j, (name, r) in enumerate(real):
                imgs[f"real{j}"] = png(overlay(r, outs[len(synth) + j]))
            with live.lock:
                live.images = imgs
            live.update(
                val=history_val,
                preview_step=step,
                synth=[f"synth{i}" for i in range(len(synth))],
                real=[{"key": f"real{j}", "name": n} for j, (n, _) in enumerate(real)],
            )
            torch.save({"model": model.state_dict(), "step": step, "metrics": metrics}, run_dir / "last.pt")
            (run_dir / "history.json").write_text(json.dumps({"train": history_train, "val": history_val}))
            print(f"step {step}: loss {loss.item():.3f} " + " ".join(f"{k} {v:.3f}" for k, v in metrics.items()), flush=True)

    live.update(status="finished")
    print("finished; dashboard stays up until you stop this process", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
