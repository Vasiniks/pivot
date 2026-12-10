"""For every labelled frame, extract the frame 0.2 s before it (for the motion input).

    python3 training/extract_prev.py

autolabel.py saved frame k of a clip at t = k*every + every/2 (checked against a
20 fps decode: within 0.05 s). Decoding the same clip from every - GAP seconds with the same fps filter yields frames at t - GAP for labels k = 1, 2, ...
(label 0 has no earlier frame and is left without one). One ffmpeg pass per
clip. Writes training/data/real-labelled/prev/<key>.jpg at the labelled
frame's size. Resumable: clips whose prev frames all exist are skipped.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autolabel import FOOTAGE, OUT, clip_id  # noqa: E402

GAP = 0.2
EVERY = 2.0
MAX_SIDE = 960
PREV = OUT / "prev"


def one(clip: str, video: Path, keys: list[tuple[float, str]]) -> str:
    want = {round(t, 2): k for t, k in keys}
    if all((PREV / f"{k}.jpg").exists() for t, k in keys if t > EVERY):
        return f"{clip}: done already"
    tmp = PREV / f"_{clip}"
    tmp.mkdir(parents=True, exist_ok=True)
    # from start S the fps filter yields frames at S + every/2 + k*every, i.e. label k+1 minus GAP
    start = EVERY - GAP
    scale = f"scale='if(gt(iw,ih),min({MAX_SIDE},iw),-2)':'if(gt(iw,ih),-2,min({MAX_SIDE},ih))'"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", str(video), "-vf", f"fps=1/{EVERY},{scale}", "-q:v", "3", str(tmp / "%05d.jpg")], check=False)
    n = 0
    for k, f in enumerate(sorted(tmp.glob("*.jpg"))):
        t = round((k + 1) * EVERY + EVERY / 2, 2)
        key = want.get(t)
        if key:
            f.replace(PREV / f"{key}.jpg")
            n += 1
        else:
            f.unlink()
    tmp.rmdir()
    return f"{clip}: {n} of {len(keys)} frames"


def main():
    PREV.mkdir(parents=True, exist_ok=True)
    frames = json.loads((OUT / "labels.json").read_text())["frames"]
    by_clip: dict[str, list] = {}
    for k, f in frames.items():
        by_clip.setdefault(f["clip"], []).append((f["t"], k))
    videos = {clip_id(p.stem): p for p in FOOTAGE.rglob("*") if p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".ogv"}}
    with ThreadPoolExecutor(3) as ex:
        for msg in ex.map(lambda c: one(c, videos[c], by_clip[c]), [c for c in by_clip if c in videos]):
            print(msg, flush=True)
    # sizes must match the labelled frames
    bad = 0
    for k in frames:
        p = PREV / f"{k}.jpg"
        if p.exists() and Image.open(p).size != Image.open(OUT / "frames" / f"{k}.jpg").size:
            p.unlink()
            bad += 1
    have = sum(1 for k in frames if (PREV / f"{k}.jpg").exists())
    print(f"done: {have} of {len(frames)} frames have a frame {GAP} s earlier" + (f" ({bad} removed: size mismatch)" if bad else ""), flush=True)


if __name__ == "__main__":
    main()
