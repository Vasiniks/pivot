"""Does looking at the 2 s before a frame pick the cube being solved more often?

    python3 training/eval_temporal.py training/runs/<run>/best.pt [--limit N]

Held-out labelled frames with a full window (extract_window.py): 11 frames,
0.2 s apart, ending at the labelled frame. Four ways to pick the cube at the
labelled frame, all first look only (no zoomed second look), so they compare
like for like:

  single      the last frame alone, with motion from 0.2 s before (as now)
  memory      the model runs through the window in order, its memory of where
              the cube was fed forward, as it was designed to run on video
  tracks      the top 5 candidates of every frame (single-frame outputs) are
              linked into tracks; the track present at the end with the most
              confident, moving evidence over the 2 s wins
  tracks+mem  the same tracks, built from the memory run's outputs

Scored against the filtered teacher labels: "solved" = the box overlaps the
chosen cube (IoU >= 0.5), "any" = it overlaps the chosen cube or another moving
cube the teacher saw (generous: those other boxes were not checked by eye).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector import CubeFinder, decode, iou, motion_map  # noqa: E402
from train_detector import REAL, Memory, Samples, batch, letterbox, to_frame  # noqa: E402

OFFSETS = [2.0, 1.8, 1.6, 1.4, 1.2, 1.0, 0.8, 0.6, 0.4]
MODES = ["single", "memory", "tracks", "tracks+mem"]


def window(key: str):
    """11 frames oldest to newest, or None if any is missing."""
    paths = [REAL / "window" / f"{key}_{int(round(o * 1000)):04d}.jpg" for o in OFFSETS] + [REAL / "prev" / f"{key}.jpg", REAL / "frames" / f"{key}.jpg"]
    if not all(p.exists() for p in paths):
        return None
    return [np.asarray(Image.open(p).convert("RGB")) for p in paths]


def inside(motion: torch.Tensor, box) -> float:
    """Mean motion (80x80 map) inside a box given in 320-px input coordinates."""
    x0, y0, x1, y1 = (int(np.clip(v / 4, 0, 80)) for v in box)
    if x1 <= x0 or y1 <= y0:
        x1, y1 = min(80, x0 + 1), min(80, y0 + 1)
    return float(motion[y0:y1, x0:x1].mean())


def pick_track(per_frame: list[list[tuple[float, list]]], motions: list[torch.Tensor]):
    """Link candidates into tracks across frames; return the winning box at the last frame (input coords) or None."""
    tracks = []  # each: {"last": box, "gap": frames since seen, "evidence": float, "boxes": {t: (score, box)}}
    for t, cands in enumerate(per_frame):
        used = set()
        for sc, box in sorted(cands, key=lambda c: -c[0]):
            best, best_d = None, None
            w = max(box[2] - box[0], box[3] - box[1], 4)
            for i, tr in enumerate(tracks):
                if i in used or tr["gap"] > 2:
                    continue
                lb = tr["last"]
                d = np.hypot((box[0] + box[2] - lb[0] - lb[2]) / 2, (box[1] + box[3] - lb[1] - lb[3]) / 2) / w
                if (iou(box, lb) >= 0.2 or d < 1.0) and (best_d is None or d < best_d):
                    best, best_d = i, d
            mv = inside(motions[t], box) if motions[t] is not None else 0.0
            if best is None:
                tracks.append({"last": box, "gap": 0, "evidence": 0.0, "boxes": {}})
                best = len(tracks) - 1
            tr = tracks[best]
            tr["last"], tr["gap"] = box, 0
            tr["evidence"] += sc * (0.5 + mv)
            tr["boxes"][t] = (sc, box)
            used.add(best)
        for i, tr in enumerate(tracks):
            if i not in used:
                tr["gap"] += 1
    end = len(per_frame) - 1
    alive = [tr for tr in tracks if end in tr["boxes"]]
    if not alive:
        return None
    win = max(alive, key=lambda tr: tr["evidence"])
    return win["boxes"][end]


@torch.no_grad()
def run(model, keys, samples, dev):
    rows = []
    for i in range(0, len(keys), 8):
        chunk = [k for k in keys[i : i + 8]]
        wins = [window(k) for k in chunk]
        chunk = [k for k, w in zip(chunk, wins) if w is not None]
        wins = [w for w in wins if w is not None]
        if not chunk:
            continue
        T = len(wins[0])
        views = [[letterbox(f) for f in w] for w in wins]
        tfs = [v[-1][1] for v in views]
        xs = [batch([v[t][0] for v in views], dev) for t in range(T)]
        mem = Memory(len(chunk), dev)
        single_c, mem_c, motions = [[] for _ in chunk], [[] for _ in chunk], [[] for _ in chunk]
        for t in range(T):
            mo = motion_map(xs[t], xs[t - 1]) if t > 0 else None
            out_s = model(xs[t], None, mo)
            out_m = model(xs[t], mem.prior(), mo)
            mem.update(*out_m)
            ds = decode(*out_s, k=5, threshold=0.1)
            dm = decode(*out_m, k=5, threshold=0.1)
            for j in range(len(chunk)):
                single_c[j].append(ds[j])
                mem_c[j].append(dm[j])
                motions[j].append(mo[j].cpu() if mo is not None else None)
        for j, k in enumerate(chunk):
            t = samples.targets[k]
            res = {
                "single": single_c[j][-1][0] if single_c[j][-1] else None,
                "memory": mem_c[j][-1][0] if mem_c[j][-1] else None,
                "tracks": pick_track(single_c[j], motions[j]),
                "tracks+mem": pick_track(mem_c[j], motions[j]),
            }
            row = {"key": k, "category": t["category"]}
            for m, b in res.items():
                if b is None or b[0] < 0.3:
                    row[m] = (False, False)
                    continue
                fb = to_frame(b[1], tfs[j])
                row[m] = (iou(fb, t["box"]) >= 0.5, max(iou(fb, q) for q in [t["box"]] + t.get("others", [])) >= 0.5)
            rows.append(row)
        print(f"{len(rows)} frames", end="\r", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location=dev, weights_only=False)
    model = CubeFinder(pretrained=False).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    samples = Samples()
    keys = [k for k in samples.held if samples.targets[k]["kind"] == "target"]
    if args.limit:
        keys = keys[:: max(1, len(keys) // args.limit)][: args.limit]
    rows = run(model, keys, samples, dev)
    n = len(rows)
    print(f"\ncheckpoint step {ck['step']}: {n} held-out frames with a cube and a full 2 s window\n")
    print(f"{'':28s}" + "".join(f"{m:>13s}" for m in MODES))
    groups = [("all", rows)] + sorted(((c, [r for r in rows if r["category"] == c]) for c in {r["category"] for r in rows}), key=lambda g: g[0])
    out = {}
    for name, rs in groups:
        for q, idx in (("solved cube", 0), ("a real cube", 1)):
            vals = [sum(r[m][idx] for r in rs) / max(1, len(rs)) for m in MODES]
            out[f"{name}/{q}"] = dict(zip(MODES, vals))
            print(f"{(name + ' (' + str(len(rs)) + ')')[:16]:16s} {q:11s}" + "".join(f"{v:13.1%}" for v in vals))
    Path(args.checkpoint).with_name("temporal.json").write_text(json.dumps({"step": ck["step"], "frames": n, "results": out}, indent=1))


if __name__ == "__main__":
    main()
