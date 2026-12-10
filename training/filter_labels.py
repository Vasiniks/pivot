"""Turn the teacher's raw boxes into training targets.

    python3 training/filter_labels.py [--sheet]

OWLv2's mistakes on real footage are almost all things that never change:
broadcast graphics (brackets, "Solve 3" overlays), logos, cube packaging. A
cube being solved changes between frames (hands, turning layers). So each
candidate box (score >= 0.3) is compared with the same image region 2 s
earlier and later; if the region is practically unchanged on both sides, the
box is static and becomes an *ignore* region (no loss either way, since it may
be a real cube lying still). The best remaining box is the target.

Per frame the result is one of
  target   a box around the cube being solved (+ ignore regions)
  empty    the teacher saw nothing at all (no box >= 0.1): no cube
  unsure   only weak boxes (0.1-0.3) or only static ones: not used

Writes training/data/real-labelled/targets.json and prints statistics. With
--sheet, also draws a random sample of 80 frames to check by eye.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
DIR = ROOT / "data" / "real-labelled"
STATIC_DIFF = 6.0  # mean absolute grey-level change (0-255) below which a region counts as unchanged


def region(im: np.ndarray, box) -> np.ndarray:
    h, w = im.shape
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.zeros((24, 24), np.float32)
    return np.asarray(Image.fromarray(im[y0:y1, x0:x1]).resize((24, 24), Image.BILINEAR), np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", action="store_true")
    args = ap.parse_args()
    db = json.loads((DIR / "labels.json").read_text())
    frames = db["frames"]
    by_clip = defaultdict(list)
    for k, f in frames.items():
        by_clip[f["clip"]].append(k)

    cache: dict[str, np.ndarray] = {}

    def grey(k):
        if k not in cache:
            cache[k] = np.asarray(Image.open(DIR / "frames" / f"{k}.jpg").convert("L"))
        return cache[k]

    out, stats = {}, defaultdict(int)
    for clip, keys in by_clip.items():
        keys.sort(key=lambda k: frames[k]["t"])
        cache.clear()
        for i, k in enumerate(keys):
            f = frames[k]
            cands = [b for b in f["boxes"] if b[0] >= 0.3]
            if not f["boxes"]:
                out[k] = {"kind": "empty", "ignore": []}
                stats["empty"] += 1
                continue
            neighbours = [keys[j] for j in (i - 1, i + 1) if 0 <= j < len(keys)]
            moving, static = [], []
            for sc, box in cands:
                here = region(grey(k), box)
                diffs = [float(np.abs(here - region(grey(n), box)).mean()) for n in neighbours if grey(n).shape == grey(k).shape]
                (static if diffs and max(diffs) < STATIC_DIFF else moving).append((sc, box))
            weak = [b for b in f["boxes"] if 0.1 <= b[0] < 0.3]
            if moving:
                target = moving[0]
                ignore = [b for _, b in moving[1:]] + [b for _, b in static] + [b for _, b in weak]
                out[k] = {"kind": "target", "box": target[1], "score": target[0], "ignore": ignore}
                stats["target"] += 1
            else:
                out[k] = {"kind": "unsure", "ignore": [b for _, b in static] + [b for _, b in weak]}
                stats["unsure (only static)" if static else "unsure (only weak)"] += 1
            stats["static boxes removed"] += len(static)
    for k in out:
        out[k].update({"clip": frames[k]["clip"], "category": frames[k]["category"], "t": frames[k]["t"], "w": frames[k]["w"], "h": frames[k]["h"], "held_out": frames[k]["held_out"]})
    (DIR / "targets.json").write_text(json.dumps({"static_diff": STATIC_DIFF, "frames": out}))
    print(f"{len(out)} frames: " + ", ".join(f"{k} {v}" for k, v in sorted(stats.items())))

    if args.sheet:
        keys = sorted(k for k in out if out[k]["kind"] != "unsure")
        random.seed(11)
        sample = random.sample(keys, min(80, len(keys)))
        tiles = []
        for n, k in enumerate(sample):
            t = out[k]
            im = Image.open(DIR / "frames" / f"{k}.jpg").convert("RGB")
            dr = ImageDraw.Draw(im)
            lw = max(3, im.width // 160)
            for b in t["ignore"]:
                dr.rectangle(b, outline=(140, 140, 140), width=max(2, lw // 2))
            if t["kind"] == "target":
                dr.rectangle(t["box"], outline=(255, 230, 0), width=lw)
            im.thumbnail((300, 300))
            c = Image.new("RGB", (300, 318), (30, 33, 37))
            c.paste(im, ((300 - im.width) // 2, 18 + (300 - im.height) // 2))
            ImageDraw.Draw(c).text((4, 3), f"#{n} {t['kind']} {t.get('score', 0):.2f} {t['category'][:14]}", fill=(255, 255, 255))
            tiles.append(c)
        for part in range(2):
            sub = tiles[part * 40 : (part + 1) * 40]
            sheet = Image.new("RGB", (300 * 8, 318 * 5))
            for i, tile in enumerate(sub):
                sheet.paste(tile, ((i % 8) * 300, (i // 8) * 318))
            sheet.save(DIR / f"check{part}.jpg", quality=88)
        print(f"sample sheets: {DIR / 'check0.jpg'}, {DIR / 'check1.jpg'}")


if __name__ == "__main__":
    main()
