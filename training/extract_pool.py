"""Unlabelled real frames for self-training.

    python3 training/extract_pool.py

Samples frames evenly through every clip in assets/footage (about one every two
seconds, 60-240 per clip), centre-cropped to a square at 384 px, into
training/data/real-pool/pool.u8 with pool.json describing each frame. Clips
listed in training/heldout.json are left out entirely so they stay unseen.
Training takes random 256 px crops at different zooms from these frames.
"""
import json
import subprocess
from pathlib import Path

import numpy as np

from extract_previews import FOOTAGE, probe, short_title

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "real-pool"
SIZE = 384


def held_out(stem: str) -> bool:
    ids = json.loads((ROOT / "heldout.json").read_text())["clips"]
    return any(stem.startswith(i) for i in ids)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    videos = sorted(p for p in FOOTAGE.rglob("*") if p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".ogv"})
    frames, meta = [], []
    for v in videos:
        if held_out(v.stem):
            print(f"held out      {short_title(v.stem)}")
            continue
        rel = v.relative_to(FOOTAGE)
        category = rel.parts[1] if rel.parts[0] == "youtube" and len(rel.parts) > 2 else rel.parts[0]
        d = probe(v)["duration"]
        n = int(min(240, max(60, d / 2)))
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(v), "-vf", f"fps={n / max(d, 1):.5f},crop='min(iw,ih)':'min(iw,ih)',scale={SIZE}:{SIZE}",
             "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True,
        )
        arr = np.frombuffer(r.stdout, np.uint8)
        k = arr.size // (SIZE * SIZE * 3)
        if not k:
            continue
        frames.append(arr[: k * SIZE * SIZE * 3].reshape(k, SIZE, SIZE, 3))
        meta += [{"clip": short_title(v.stem), "category": category, "t": round(j * d / n, 1)} for j in range(k)]
        print(f"{k:4d} frames  {category:18s} {short_title(v.stem)}")
    pool = np.concatenate(frames)
    pool.tofile(OUT / "pool.u8")
    (OUT / "pool.json").write_text(json.dumps({"size": SIZE, "count": len(pool), "frames": meta}, ensure_ascii=False))
    print(f"{len(pool)} frames from {len(frames)} clips, {pool.nbytes / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
