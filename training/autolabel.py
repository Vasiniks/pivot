"""Label real footage automatically with a large open-vocabulary detector (OWLv2).

    python3 training/autolabel.py [--every 2.0] [--max-side 960]

OWLv2 (google/owlv2-base-patch16-ensemble) finds objects described in text. It
is far too slow and large for the browser (~0.4 s per frame on an Apple GPU,
hundreds of MB), but good at finding a Rubik's cube in real footage, so it acts
as the teacher: it labels frames once, offline, and the small browser model
(CubeNet) learns from those labels. Its known mistakes are cube-shaped
graphics (logos) and spare cubes on tables; labels are filtered later using
agreement between neighbouring frames.

Writes training/data/real-labelled/frames/<clip>_<t>.jpg and labels.json:
every box scoring >= 0.1, per frame, in pixels of the saved frame. Resumable:
frames already in labels.json are skipped.
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
FOOTAGE = ROOT.parent / "assets" / "footage"
OUT = ROOT / "data" / "real-labelled"
QUERIES = ["a Rubik's cube", "a colourful puzzle cube"]
MODEL = "google/owlv2-base-patch16-ensemble"


def clip_id(stem: str) -> str:
    m = re.match(r"^([A-Za-z0-9_-]{11}) - ", stem)
    return m.group(1) if m else re.sub(r"[^A-Za-z0-9_-]", "_", stem)[:40]


def duration(v: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(v)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=float, default=2.0, help="seconds between labelled frames")
    ap.add_argument("--max-side", type=int, default=960)
    args = ap.parse_args()

    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    labels_path = OUT / "labels.json"
    held = json.loads((ROOT / "heldout.json").read_text())["clips"]
    db = json.loads(labels_path.read_text()) if labels_path.exists() else {"teacher": MODEL, "queries": QUERIES, "frames": {}}

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = Owlv2Processor.from_pretrained(MODEL)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL).to(dev).eval()

    videos = sorted(p for p in FOOTAGE.rglob("*") if p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".ogv"})
    t0, done = time.time(), 0
    for v in videos:
        cid = clip_id(v.stem)
        rel = v.relative_to(FOOTAGE)
        category = rel.parts[1] if rel.parts[0] == "youtube" and len(rel.parts) > 2 else rel.parts[0]
        d = duration(v)
        n = max(1, int(d / args.every))
        have = sum(1 for f in db["frames"].values() if f["clip"] == cid)
        if have >= n - 1:  # labelled in an earlier run: skip without decoding the whole video
            continue
        tmp = OUT / "frames" / f"_{cid}"
        tmp.mkdir(exist_ok=True)
        # decode all sample frames of the clip in one pass
        scale = f"scale='if(gt(iw,ih),min({args.max_side},iw),-2)':'if(gt(iw,ih),-2,min({args.max_side},ih))'"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(v), "-vf", f"fps=1/{args.every},{scale}", "-q:v", "3", str(tmp / "%05d.jpg")], check=False)
        files = sorted(tmp.glob("*.jpg"))
        for k, f in enumerate(files):
            t = round(k * args.every + args.every / 2, 2)
            key = f"{cid}_{t:08.2f}"
            dst = OUT / "frames" / f"{key}.jpg"
            f.replace(dst)
            if key in db["frames"]:
                continue
            im = Image.open(dst).convert("RGB")
            inp = proc(text=[QUERIES], images=im, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = model(**inp)
            s = max(im.size)  # OWLv2 pads to a square
            r = proc.post_process_grounded_object_detection(out, target_sizes=torch.tensor([[s, s]]), threshold=0.1)[0]
            boxes = sorted(
                ([round(float(sc), 4), [round(float(c), 1) for c in b]] for sc, b in zip(r["scores"], r["boxes"])),
                key=lambda x: -x[0],
            )[:8]
            db["frames"][key] = {"clip": cid, "category": category, "t": t, "w": im.width, "h": im.height, "held_out": any(v.stem.startswith(h) for h in held), "boxes": boxes}
            done += 1
            if done % 50 == 0:
                labels_path.write_text(json.dumps(db))
                rate = done / (time.time() - t0)
                print(f"{done} frames labelled, {rate:.2f}/s", flush=True)
        tmp.rmdir() if not any(tmp.iterdir()) else None
        print(f"{len(files):5d} frames  {category:18s} {v.stem[:70]}", flush=True)
    labels_path.write_text(json.dumps(db))
    print(f"done: {len(db['frames'])} frames", flush=True)


if __name__ == "__main__":
    main()
