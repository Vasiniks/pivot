"""Fine-tune D-FINE nano (Apache-2.0, ~4M parameters, COCO-pretrained) as the cube finder.

    python3 training/train_dfine.py --port 8765 [--steps 6000]

Same real frames, held-out clips and scores as train_detector.py, so the two
models compare directly; the same dashboard shows it live.

Differences from the hand-built finder:
- a detector pretrained on COCO detection (not only an ImageNet backbone), at
  640x640 input instead of 320x320, so a small cube has four times the pixels
- it predicts every cube in the frame: the chosen cube and the other moving
  cubes the teacher saw are all positives. Still boxes (possibly real cubes
  lying still, or weak teacher boxes) are greyed out of the image, because a
  detector has no "ignore" region; repeated graphics (logos) stay in as
  background to learn from
- no memory or motion input (choosing the cube over time is done separately)
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from detector import iou
from model import EMA
from train_detector import GREY, REAL, ROOT, Live, Samples, draw, label_stats, photometric, serve, size_bucket

SIZE = 640
CKPT = "ustc-community/dfine-nano-coco"


def warp(im: np.ndarray, x0: float, y0: float, s: float) -> np.ndarray:
    return np.asarray(Image.fromarray(im).transform((SIZE, SIZE), Image.AFFINE, (1 / s, 0, x0, 0, 1 / s, y0), resample=Image.BILINEAR, fillcolor=(GREY, GREY, GREY)))


def letterbox(im: np.ndarray):
    h, w = im.shape[:2]
    side = max(w, h)
    x0, y0, s = (w - side) / 2, (h - side) / 2, SIZE / side
    return warp(im, x0, y0, s), (x0, y0, s)


def grey_out(im: np.ndarray, boxes) -> np.ndarray:
    if not boxes:
        return im
    im = im.copy()
    h, w = im.shape[:2]
    for b in boxes:
        x0, y0, x1, y1 = int(max(0, b[0])), int(max(0, b[1])), int(min(w, b[2] + 1)), int(min(h, b[3] + 1))
        im[y0:y1, x0:x1] = GREY
    return im


def load(key: str, t: dict):
    """Image with still boxes greyed out, and every positive cube box (frame pixels)."""
    im = np.asarray(Image.open(REAL / "frames" / f"{key}.jpg").convert("RGB"))
    pos = [t["box"]] + t.get("others", []) if t["kind"] == "target" else []
    still = [b for b in t.get("still", []) if max(iou(b, p) for p in pos) < 0.3] if pos else t.get("still", [])
    return grey_out(im, still), pos


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, samples: Samples, synth_share: float = 0.15):
        self.s, self.synth_share = samples, synth_share

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random((info.id if info else 0) * 7919 + int(time.time() * 1000) % 100000)
        while True:
            if self.s.synth and rng.random() < self.synth_share:
                im, box, ign = Samples.load_synth(rng.choice(self.s.synth))
                im = grey_out(im, ign)
                pos = [box] if box else []
            else:
                k = rng.choice(self.s.train)
                im, pos = load(k, self.s.targets[k])
            h, w = im.shape[:2]
            if rng.random() < 0.55:  # zoomed crop, often around a cube
                side = max(w, h) * rng.uniform(0.2, 0.9)
                if pos and rng.random() < 0.8:
                    b = rng.choice(pos)
                    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    x0, y0 = cx - side * rng.uniform(0.2, 0.8), cy - side * rng.uniform(0.2, 0.8)
                else:
                    x0 = rng.uniform(-0.1 * side, max(-0.1 * side, w - 0.9 * side))
                    y0 = rng.uniform(-0.1 * side, max(-0.1 * side, h - 0.9 * side))
            else:
                side = max(w, h)
                x0, y0 = (w - side) / 2, (h - side) / 2
            s = SIZE / side
            boxes, cut = [], []
            for b in pos:
                q = [(b[0] - x0) * s, (b[1] - y0) * s, (b[2] - x0) * s, (b[3] - y0) * s]
                c = [max(0, q[0]), max(0, q[1]), min(SIZE, q[2]), min(SIZE, q[3])]
                full = (q[2] - q[0]) * (q[3] - q[1])
                inside = max(0, c[2] - c[0]) * max(0, c[3] - c[1])
                if full > 0 and inside / full >= 0.5 and c[2] - c[0] >= 3 and c[3] - c[1] >= 3:
                    boxes.append(c)
                elif inside > 0:
                    cut.append(q)  # cut off at the edge: neither cube nor background
            img = grey_out(warp(im, x0, y0, s), cut)
            if rng.random() < 0.5:
                img = img[:, ::-1].copy()
                boxes = [[SIZE - b[2], b[1], SIZE - b[0], b[3]] for b in boxes]
            bx = np.zeros((8, 4), np.float32)
            for j, b in enumerate(boxes[:8]):
                bx[j] = [(b[0] + b[2]) / 2 / SIZE, (b[1] + b[3]) / 2 / SIZE, (b[2] - b[0]) / SIZE, (b[3] - b[1]) / SIZE]
            yield torch.from_numpy(img.copy()), torch.from_numpy(bx), torch.tensor(min(8, len(boxes)))


@torch.no_grad()
def predict(model, ims: list[np.ndarray], dev, threshold=0.05):
    """Boxes per frame, best first: list of lists of (score, [x0,y0,x1,y1] frame pixels)."""
    views = [letterbox(im) for im in ims]
    x = torch.from_numpy(np.stack([v[0] for v in views])).to(dev).permute(0, 3, 1, 2).float() / 255
    out = model(pixel_values=x)
    prob = out.logits.sigmoid()[..., 0]  # (B, queries)
    boxes = out.pred_boxes  # cx, cy, w, h in [0,1]
    res = []
    for b, (_, (x0, y0, s)) in enumerate(views):
        keep = prob[b] >= threshold
        ps, bs = prob[b][keep], boxes[b][keep]
        order = torch.argsort(ps, descending=True)[:20]
        dets = []
        for i in order:
            cx, cy, w, h = (float(v) * SIZE for v in bs[i])
            q = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            dets.append((float(ps[i]), [q[0] / s + x0, q[1] / s + y0, q[2] / s + x0, q[3] / s + y0]))
        res.append(dets)
    return res


@torch.no_grad()
def evaluate(model, samples: Samples, dev, claim=0.3):
    model.eval()
    rows = []
    for i in range(0, len(samples.held), 16):
        chunk = samples.held[i : i + 16]
        ims = [np.asarray(Image.open(REAL / "frames" / f"{k}.jpg").convert("RGB")) for k in chunk]
        for k, dets in zip(chunk, predict(model, ims, dev)):
            t = samples.targets[k]
            top = dets[0] if dets and dets[0][0] >= claim else None
            row = {"key": k, "category": t["category"], "kind": t["kind"], "top": top, "dets": dets[:5]}
            if t["kind"] == "target":
                pos = [t["box"]] + t.get("others", [])
                row["iou"] = iou(top[1], t["box"]) if top else 0.0
                row["any"] = bool(top and max(iou(top[1], q) for q in pos) >= 0.5)
                row["among"] = any(sc >= claim and iou(b, t["box"]) >= 0.5 for sc, b in dets)
                row["bucket"] = size_bucket((t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]) / (t["w"] * t["h"]))
            rows.append(row)

    def summary(rs):
        tg = [r for r in rs if r["kind"] == "target"]
        em = [r for r in rs if r["kind"] == "empty"]
        hit = sum(r["iou"] >= 0.5 for r in tg) / max(1, len(tg))
        return {
            "frames": len(rs), "with_cube": len(tg), "without_cube": len(em),
            "final_hit": hit, "first_hit": hit, "still_hit": None,
            "any_hit": sum(r["any"] for r in tg) / max(1, len(tg)),
            "among_hit": sum(r["among"] for r in tg) / max(1, len(tg)),
            "final_iou": sum(r["iou"] for r in tg) / max(1, len(tg)),
            "false_alarm": sum(1 for r in em if r["top"] and r["top"][0] >= 0.5) / len(em) if em else None,
        }

    res = {
        "overall": summary(rows),
        "by_category": [{"name": c, **summary([r for r in rows if r["category"] == c])} for c in sorted({r["category"] for r in rows})],
        "by_size": [{"name": b, **summary([r for r in rows if r.get("bucket") == b])} for b in ("tiny (under 1% of frame)", "small (1-5%)", "medium (5-20%)", "large (over 20%)") if any(r.get("bucket") == b for r in rows)],
        "synth_hit": None, "stability": {},
    }
    model.train()
    return res, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=time.strftime("dfine-%Y%m%d-%H%M"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    from transformers import DFineForObjectDetection

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)
    run_dir = ROOT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    live = Live(args.run, args.steps, args.batch)
    serve(live, args.port)
    print(f"dashboard: http://127.0.0.1:{args.port}/", flush=True)

    samples = Samples()
    live.update(data={**label_stats(), "train_frames": len(samples.train), "held_frames": len(samples.held), "renders": len(samples.synth), "with_prev": None},
                model_name="D-FINE nano (COCO-pretrained, 640 px)", loss_names=["total", "class (VFL)", "box (L1)", "box (GIoU)"])
    model = DFineForObjectDetection.from_pretrained(CKPT, num_labels=1, id2label={0: "cube"}, label2id={"cube": 0}, ignore_mismatched_sizes=True).to(dev)
    model.train()
    ema = EMA(model, 0.998)
    live.update(device=str(dev), params=sum(p.numel() for p in model.parameters()))
    live.event(f"D-FINE nano from {CKPT}; {len(samples.train):,} real training frames, {len(samples.held):,} held-out")
    back = [p for n, p in model.named_parameters() if "backbone" in n]
    ids = {id(p) for p in back}
    head = [p for p in model.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": back, "lr": args.lr * 0.1}, {"params": head, "lr": args.lr}], weight_decay=1e-4)
    warm = 300
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    loader = iter(torch.utils.data.DataLoader(Stream(samples), batch_size=args.batch, num_workers=args.workers, persistent_workers=True, prefetch_factor=4))
    live.update(status="training")

    gallery_keys = samples.held[:: max(1, len(samples.held) // 16)][:16]
    hist, evals, best = [], [], None
    t0, seen, wait_acc, comp_acc, n_acc = time.time(), 0, 0.0, 0.0, 0
    for step in range(1, args.steps + 1):
        ta = time.time()
        img, bx, n = next(loader)
        tb = time.time()
        x = photometric(img.to(dev).permute(0, 3, 1, 2).float() / 255)
        labels = [{"class_labels": torch.zeros(int(n[i]), dtype=torch.long, device=dev), "boxes": bx[i, : int(n[i])].to(dev)} for i in range(x.shape[0])]
        out = model(pixel_values=x, labels=labels)
        loss = out.loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1))  # D-FINE's own setting
        opt.step()
        sched.step()
        ema.update(model, step)
        seen += x.shape[0]
        wait_acc += tb - ta
        comp_acc += time.time() - tb
        n_acc += 1
        if step % 25 == 0:
            ld = out.loss_dict
            hist.append([step, loss.item(), float(ld.get("loss_vfl", 0)), float(ld.get("loss_bbox", 0)), float(ld.get("loss_giou", 0)), sched.get_last_lr()[1], gn])
            live.update(step=step, images_per_s=seen / (time.time() - t0), step_ms=1000 * (wait_acc + comp_acc) / n_acc, data_wait_ms=1000 * wait_acc / n_acc,
                        lr=sched.get_last_lr()[1], grad_norm=gn, gpu_mb=torch.mps.current_allocated_memory() / 2**20 if dev.type == "mps" else 0, train=hist[-3000:])
            wait_acc = comp_acc = 0.0
            n_acc = 0
        if step % args.every == 0 or step == args.steps:
            res, rows = evaluate(ema.model, samples, dev)
            evals.append({"step": step, **res})
            o = res["overall"]
            byk = {r["key"]: r for r in rows}
            imgs, gallery, worst_out = {}, [], []
            for k in gallery_keys:
                r, t = byk[k], samples.targets[k]
                im = np.asarray(Image.open(REAL / "frames" / f"{k}.jpg").convert("RGB"))
                imgs[f"g{len(gallery)}"] = draw(im, t.get("box"), None, r["top"])
                gallery.append({"i": len(gallery), "key": k, "category": t["category"], "kind": t["kind"], "iou": r.get("iou"), "score": r["top"][0] if r["top"] else 0})
            for r in sorted([r for r in rows if r["kind"] == "target"], key=lambda r: r["iou"])[:8]:
                t = samples.targets[r["key"]]
                im = np.asarray(Image.open(REAL / "frames" / f"{r['key']}.jpg").convert("RGB"))
                imgs[f"w{len(worst_out)}"] = draw(im, t.get("box"), None, r["top"])
                worst_out.append({"i": len(worst_out), "key": r["key"], "category": t["category"], "iou": r["iou"], "score": r["top"][0] if r["top"] else 0})
            with live.lock:
                live.images = imgs
            score = o["final_hit"] - 0.5 * (o["false_alarm"] or 0)
            torch.save({"model": ema.model.state_dict(), "step": step, "metrics": res}, run_dir / "last.pt")
            if best is None or score > best["score"]:
                best = {"step": step, "score": score, "hit": o["final_hit"], "false_alarm": o["false_alarm"]}
                torch.save({"model": ema.model.state_dict(), "step": step, "metrics": res}, run_dir / "best.pt")
                live.event(f"New best: the solved cube found in {o['final_hit'] * 100:.1f}% of held-out frames")
            (run_dir / "evals.json").write_text(json.dumps(evals))
            live.update(evals=[{k: v for k, v in e.items() if k not in ("by_category", "by_size")} for e in evals], latest=res, best=best,
                        checkpoint={"step": step, "t": time.time()}, gallery=gallery, worst=worst_out, sequences=[], preview_step=step)
            live.event(f"Held-out: a real cube {o['any_hit'] * 100:.0f}%, the solved cube {o['final_hit'] * 100:.0f}%, among its boxes {o['among_hit'] * 100:.0f}%, false alarms {(o['false_alarm'] or 0) * 100:.0f}%")
            cats = " ".join(f"{c['name'][:12]}={c['final_hit']:.2f}/{c['any_hit']:.2f}" for c in res["by_category"])
            print(f"step {step}: loss {loss.item():.3f} held-out any cube {o['any_hit']:.3f} solved {o['final_hit']:.3f} among {o['among_hit']:.3f} iou {o['final_iou']:.3f} false alarm {o['false_alarm']} | {cats}", flush=True)
    live.update(status="finished", step=args.steps)
    live.event("Training finished")
    (run_dir / "DONE").write_text("ok")
    print("finished; dashboard stays up until this process is stopped", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
