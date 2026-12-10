"""For each labelled frame of the held-out clips, extract the 2 s before it (10 frames, 0.2 s apart).

    python3 training/extract_window.py [--all]

Used to test choosing the cube over time: run the finder through the window
with its memory and motion, or track every candidate cube through it, and see
whether the cube being solved is picked at the labelled frame.

Same timing as extract_prev.py: decoding from start S with the fps filter gives
frames at S + every/2 + k*every, so S = every - offset gives label k+1 minus offset.
Offset 0.2 s is the existing prev/ frame and is not extracted again. Writes
training/data/real-labelled/window/<key>_<offset in ms>.jpg. Resumable.
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autolabel import FOOTAGE, OUT, clip_id  # noqa: E402

EVERY = 2.0
MAX_SIDE = 960
OFFSETS = [round(0.2 * i, 1) for i in range(2, 11)]  # 0.4 .. 2.0 s
WINDOW = OUT / "window"


def name(key: str, off: float) -> str:
    return f"{key}_{int(round(off * 1000)):04d}"


def one(clip: str, video: Path, keys: list[tuple[float, str]], off: float) -> str:
    want = {round(t, 2): k for t, k in keys}
    if all((WINDOW / f"{name(k, off)}.jpg").exists() for t, k in keys if t > EVERY):
        return f"{clip} -{off}s: done already"
    tmp = WINDOW / f"_{clip}_{int(off * 1000)}"
    tmp.mkdir(parents=True, exist_ok=True)
    scale = f"scale='if(gt(iw,ih),min({MAX_SIDE},iw),-2)':'if(gt(iw,ih),-2,min({MAX_SIDE},ih))'"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{EVERY - off:.3f}", "-i", str(video), "-vf", f"fps=1/{EVERY},{scale}", "-q:v", "3", str(tmp / "%05d.jpg")], check=False)
    n = 0
    for k, f in enumerate(sorted(tmp.glob("*.jpg"))):
        key = want.get(round((k + 1) * EVERY + EVERY / 2, 2))
        if key:
            f.replace(WINDOW / f"{name(key, off)}.jpg")
            n += 1
        else:
            f.unlink()
    tmp.rmdir()
    return f"{clip} -{off}s: {n} frames"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="all clips, not only the held-out ones")
    args = ap.parse_args()
    WINDOW.mkdir(parents=True, exist_ok=True)
    frames = json.loads((OUT / "labels.json").read_text())["frames"]
    by_clip: dict[str, list] = {}
    for k, f in frames.items():
        if args.all or f["held_out"]:
            by_clip.setdefault(f["clip"], []).append((f["t"], k))
    videos = {clip_id(p.stem): p for p in FOOTAGE.rglob("*") if p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".ogv"}}
    jobs = [(c, off) for c in by_clip if c in videos for off in OFFSETS]
    with ThreadPoolExecutor(3) as ex:
        for msg in ex.map(lambda j: one(j[0], videos[j[0]], by_clip[j[0]], j[1]), jobs):
            print(msg, flush=True)
    print(f"done: {len(list(WINDOW.glob('*.jpg')))} window frames", flush=True)


if __name__ == "__main__":
    main()
