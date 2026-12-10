"""Pick preview frames from real footage for the training dashboard.

    python3 training/extract_previews.py

Takes a few moments spread through every clip in assets/footage (two from short
clips, four from long ones), each as a run of 8 frames at 10 fps ending at that
moment (so the model can carry memory between frames), centre-cropped to a square and scaled to 256 px,
into training/data/real-preview/, with manifest.json describing each frame and
catalogue.json describing every clip (category, length, whether a published
move reconstruction exists for it). These frames are for watching the model on
real footage only; nothing here is used for training.
"""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOOTAGE = ROOT / "assets" / "footage"
OUT = ROOT / "training" / "data" / "real-preview"
RECON = ROOT / "assets" / "labels" / "reconstructions.json"
SEQ, SEQ_FPS = 8, 10


def probe(path: Path) -> dict:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate",
         "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    j = json.loads(r.stdout or "{}")
    s = (j.get("streams") or [{}])[0]
    num, _, den = str(s.get("r_frame_rate", "0/1")).partition("/")
    return {
        "duration": float(j.get("format", {}).get("duration", 0) or 0),
        "width": s.get("width"),
        "height": s.get("height"),
        "fps": round(float(num) / float(den or 1), 2) if num else None,
    }


def short_title(stem: str) -> str:
    # "<youtube id> - <title>" -> title, trimmed
    t = re.sub(r"^[A-Za-z0-9_-]{11} - ", "", stem)
    return t if len(t) <= 60 else t[:57].rstrip() + "…"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.png"):
        old.unlink()
    recon_ids = set()
    if RECON.exists():
        for lab in json.loads(RECON.read_text())["labels"]:
            if "verified:" in lab.get("verified", "") and "not" not in lab.get("verified", "")[:24]:
                recon_ids.update(lab.get("video_ids", []))
    recon_any = set()
    if RECON.exists():
        for lab in json.loads(RECON.read_text())["labels"]:
            recon_any.update(lab.get("video_ids", []))

    clips, frames = [], []
    videos = sorted(p for p in FOOTAGE.rglob("*") if p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".ogv"})
    for v in videos:
        rel = v.relative_to(FOOTAGE)
        category = rel.parts[1] if rel.parts[0] == "youtube" and len(rel.parts) > 2 else rel.parts[0]
        info = probe(v)
        vid = v.stem[:11] if re.match(r"^[A-Za-z0-9_-]{11} - ", v.stem) else None
        channel = None
        meta = v.with_suffix(".info.json")
        if meta.exists():
            try:
                channel = json.loads(meta.read_text()).get("channel")
            except Exception:
                pass
        held = any(v.stem.startswith(i) for i in json.loads((ROOT / "training" / "heldout.json").read_text())["clips"])
        clip = {
            "held_out": held,
            "category": category,
            "title": short_title(v.stem),
            "channel": channel,
            "minutes": round(info["duration"] / 60, 2),
            "width": info["width"],
            "height": info["height"],
            "fps": info["fps"],
            "reconstruction": "verified" if vid in recon_ids else ("published" if vid in recon_any else None),
        }
        clips.append(clip)
        n = 4 if info["duration"] > 300 else 2
        for k in range(n):
            t = info["duration"] * (0.2 + 0.6 * k / max(1, n - 1))
            # a short run of frames (8 at 10 fps) ending at t, so the model can carry memory
            stem = f"{len(frames):03d}"
            start = max(0.0, t - (SEQ - 1) / SEQ_FPS)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-i", str(v), "-t", f"{SEQ / SEQ_FPS:.2f}",
                 "-vf", f"fps={SEQ_FPS},crop='min(iw,ih)':'min(iw,ih)',scale=256:256", "-frames:v", str(SEQ), str(OUT / f"{stem}_%d.png")],
                check=False,
            )
            files = [f"{stem}_{j}.png" for j in range(1, SEQ + 1) if (OUT / f"{stem}_{j}.png").exists()]
            if files:
                frames.append({"files": files, "category": category, "clip": clip["title"], "channel": channel, "t": round(t, 1), "held_out": held})
        print(f"{category:20s} {clip['minutes']:6.1f} min  {clip['title']}")
    (OUT / "manifest.json").write_text(json.dumps(frames, ensure_ascii=False, indent=1))
    (OUT / "catalogue.json").write_text(json.dumps(clips, ensure_ascii=False, indent=1))
    print(f"{len(frames)} frames from {len(clips)} clips")


if __name__ == "__main__":
    main()
