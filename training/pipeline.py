"""The whole training loop, automated.

    python3 training/pipeline.py              # one cycle
    python3 training/pipeline.py --watch      # repeat whenever new footage appears

One cycle:
  1. find footage     every video under assets/footage
  2. label            OWLv2 labels frames it has not labelled yet (training/autolabel.py)
  3. earlier frames   the frame 0.2 s before each labelled one, for motion (extract_prev.py)
  4. filter           drop static boxes, prefer the moving cube, pick targets (filter_labels.py)
  5. previews         10 fps sequences for the steadiness check (extract_previews.py)
  6. renders          make sure rendered training images exist (scripts/gen-train-data.ts)
  7. train            the cube finder, with the live dashboard (train_detector.py)
  8. report           headline numbers to training/runs/<run>/report.md; the best
                      model is recorded in training/data/latest.json

Progress is written to training/data/pipeline.json, which the dashboard shows.
The dashboard of the latest run stays up (http://127.0.0.1:<port>/) until the
next cycle starts. Drop new clips into assets/footage/... and, in --watch mode,
a new cycle starts within --poll seconds; clips are labelled once and kept.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
FOOTAGE = REPO / "assets" / "footage"
DATA = ROOT / "data"
STATUS = DATA / "pipeline.json"
VIDEO = {".mp4", ".mov", ".webm", ".mkv", ".ogv"}
STAGES = ["Find footage", "Label with the teacher", "Earlier frames", "Filter labels", "Preview sequences", "Rendered images", "Train the cube finder", "Report"]


class Status:
    def __init__(self, cycle: int):
        self.s = {"cycle": cycle, "started": time.time(), "stages": [{"name": n, "state": "waiting", "detail": ""} for n in STAGES]}
        self.save()

    def set(self, i: int, state: str, detail: str = ""):
        self.s["stages"][i].update(state=state, detail=detail)
        self.save()

    def save(self):
        DATA.mkdir(parents=True, exist_ok=True)
        STATUS.write_text(json.dumps(self.s))


def videos() -> list[Path]:
    return sorted(p for p in FOOTAGE.rglob("*") if p.suffix.lower() in VIDEO)


def run(cmd: list[str], log: Path) -> int:
    with log.open("a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        return subprocess.call(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)


def cycle(n: int, args, trainer: subprocess.Popen | None) -> subprocess.Popen | None:
    st = Status(n)
    log = DATA / f"pipeline-{n}.log"
    py = sys.executable

    vids = videos()
    st.set(0, "done", f"{len(vids)} clips")

    st.set(1, "running", "OWLv2 on new frames")
    if run([py, "-u", str(ROOT / "autolabel.py")], log) != 0:
        st.set(1, "failed", f"see {log.name}")
        return trainer
    labelled = len(json.loads((DATA / "real-labelled" / "labels.json").read_text())["frames"])
    st.set(1, "done", f"{labelled:,} frames labelled")

    st.set(2, "running")
    if run([py, str(ROOT / "extract_prev.py")], log) != 0:
        st.set(2, "failed", f"see {log.name}")
        return trainer
    have = len(list((DATA / "real-labelled" / "prev").glob("*.jpg")))
    st.set(2, "done", f"{have:,} frames")

    st.set(3, "running")
    if run([py, str(ROOT / "filter_labels.py")], log) != 0:
        st.set(3, "failed", f"see {log.name}")
        return trainer
    t = json.loads((DATA / "real-labelled" / "targets.json").read_text())["frames"]
    st.set(3, "done", f"{sum(v['kind'] == 'target' for v in t.values()):,} cube boxes, {sum(v['kind'] == 'empty' for v in t.values()):,} empty")

    st.set(4, "running")
    run([py, str(ROOT / "extract_previews.py")], log)
    st.set(4, "done")

    st.set(5, "running")
    shards = len(list((DATA / "synth").glob("shard_*.u8")))
    if shards < 24:
        run(["node", "scripts/gen-train-data.ts", "training/data/synth", str(shards), str(24 - shards)], log)
    st.set(5, "done", f"{len(list((DATA / 'synth').glob('shard_*.u8'))) * 500:,} images")

    # the previous run's dashboard holds the port: stop it now
    if trainer and trainer.poll() is None:
        trainer.terminate()
        trainer.wait(30)
    name = time.strftime("finder-%Y%m%d-%H%M")
    st.set(6, "running", f"run {name}, dashboard on port {args.port}")
    tlog = (DATA / f"{name}.log").open("w")
    trainer = subprocess.Popen([py, "-u", str(ROOT / "train_detector.py"), "--run", name, "--port", str(args.port), "--steps", str(args.steps)], cwd=REPO, stdout=tlog, stderr=subprocess.STDOUT)
    done = ROOT / "runs" / name / "DONE"
    while not done.exists():
        if trainer.poll() is not None:
            st.set(6, "failed", f"see {name}.log")
            return None
        time.sleep(10)
    st.set(6, "done", f"run {name}")

    st.set(7, "running")
    ev = json.loads((ROOT / "runs" / name / "evals.json").read_text())
    best = max(ev, key=lambda e: e["overall"]["final_hit"] - 0.5 * (e["overall"]["false_alarm"] or 0))
    o = best["overall"]
    lines = [
        f"# Cube finder run {name}",
        "",
        f"Best evaluation at step {best['step']} (model: training/runs/{name}/best.pt).",
        "",
        "Held-out clips, scored against the teacher's filtered boxes (teacher precision ~82-87% by manual check):",
        f"- cube found (IoU >= 0.5): {o['final_hit']:.1%} (first look only {o['first_hit']:.1%})",
        f"- first look without motion: {o['still_hit']:.1%}" if "still_hit" in o else "",
        f"- average box overlap: {o['final_iou']:.1%}",
        f"- false alarms on frames without a cube: {o['false_alarm']:.1%}" if o["false_alarm"] is not None else "- false alarms: no empty frames",
        f"- rendered cubes found: {best['synth_hit']:.1%}" if best["synth_hit"] is not None else "",
        "",
        "| Footage type | Frames | Found | First look |",
        "|---|---|---|---|",
        *[f"| {c['name']} | {c['frames']} | {c['final_hit']:.1%} | {c['first_hit']:.1%} |" for c in best["by_category"]],
    ]
    (ROOT / "runs" / name / "report.md").write_text("\n".join(lines) + "\n")
    (DATA / "latest.json").write_text(json.dumps({"run": name, "model": f"training/runs/{name}/best.pt", "step": best["step"], "overall": o}))
    st.set(7, "done", f"found {o['final_hit']:.0%} on held-out clips")
    return trainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--poll", type=int, default=600, help="seconds between checks for new footage in --watch mode")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--steps", type=int, default=12000)
    args = ap.parse_args()
    trainer, n = None, 1
    seen = {str(p) for p in videos()}
    trainer = cycle(n, args, trainer)
    if not args.watch:
        print("cycle finished; the dashboard stays up until this process is stopped", flush=True)
        while trainer and trainer.poll() is None:
            time.sleep(60)
        return
    while True:
        time.sleep(args.poll)
        now = {str(p) for p in videos()}
        if now - seen:
            seen = now
            n += 1
            trainer = cycle(n, args, trainer)


if __name__ == "__main__":
    main()
