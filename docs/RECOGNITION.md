# Recognition — design and measured results

## Where things stand (2026-12-09)

- **Works end to end in the browser** on video files: *Analyse video* tracks the cube in every
  frame (Web Worker), decodes the clip, and saves a solve with its video for Replay.
- **Measured only on rendered synthetic video so far** (below). No labelled real footage has
  been evaluated yet, so there is no real-world accuracy figure.
- Live webcam recognition is not wired up yet (the tracker runs at ~15–40 ms/frame; live use
  needs a fixed-lag decoder).

## Pipeline

```
video frame ──► vision front end ──► FrameObservation ──► decoder ──► move events
               (packages/vision)     (view-frame sticker    (packages/recognition)
                                      colour likelihoods,
                                      quality, pose motion)
```

1. **Vision front end** (per frame, worker): find the cube anywhere in the frame from sticker
   lattices, estimate each visible face's 3D orientation, snap the whole-cube pose to one of 24
   axis orientations (with hysteresis), map lattice cells to facelet indices in that view frame,
   and output colour likelihoods with a frame quality score and whole-cube motion evidence.
2. **Decoder** (whole clip or with a short lag when live): a beam of full cube-state hypotheses
   (including orientation). Each frame every hypothesis may stay or take one move; hypotheses are
   scored against every later frame, so a move is only kept if subsequent frames confirm it.
   Priors: known scramble (forward), and/or solved at the end (backward — works for videos
   with an unknown scramble). Output: moves with start time, duration and a model-estimated
   confidence.

## Decoder benchmark (synthetic observations)

These numbers measure **the decoder only**, fed with simulated vision output with known ground
truth (`node scripts/eval-decoder.ts`, 12 solves of ~25 moves per row, random grip, random y
rotations, pauses). They are **not** end-to-end accuracy on real video; that requires the vision
front end and labelled real footage (see below).

- *Layer-turn accuracy (canonical)*: physical layer turns, rewritten into the starting frame,
  commuting same-axis neighbours unordered. Rotations are counted separately.
- *Strict*: exact notation and order, including on which side of a rotation a turn is written.

| Condition | Mode | Layer-turn accuracy (canonical) | Strict move accuracy | Exact sequences | Missed | Inserted | Substituted | Time error (ms) | State agreement |
|---|---|---|---|---|---|---|---|---|---|
| baseline 5 TPS, 30 fps, 25% occl, 3% misread | scramble known | 100.0% | 98.2% | 9/12 | 0 | 0 | 6 | 10 | 99.8% |
| baseline 5 TPS, 30 fps, 25% occl, 3% misread | scramble unknown (backward) | 100.0% | 97.7% | 8/12 | 0 | 0 | 8 | 39 | 99.9% |
| 8 TPS, 30 fps | scramble known | 100.0% | 96.0% | 6/12 | 0 | 0 | 14 | 12 | 99.5% |
| 8 TPS, 30 fps | scramble unknown (backward) | 98.7% | 94.8% | 6/12 | 1 | 2 | 16 | 50 | 95.1% |
| 12 TPS, 30 fps | scramble known | 98.7% | 94.8% | 6/12 | 1 | 2 | 16 | 14 | 95.7% |
| 12 TPS, 30 fps | scramble unknown (backward) | 96.7% | 92.6% | 6/12 | 5 | 4 | 20 | 58 | 94.3% |
| 12 TPS, 60 fps | scramble known | 100.0% | 96.6% | 8/12 | 0 | 0 | 12 | 7 | 99.4% |
| 12 TPS, 60 fps | scramble unknown (backward) | 100.0% | 97.6% | 8/12 | 0 | 0 | 8 | 37 | 99.9% |
| 5 TPS, 50% occlusion | scramble known | 100.0% | 99.4% | 11/12 | 0 | 0 | 2 | 17 | 98.9% |
| 5 TPS, 50% occlusion | scramble unknown (backward) | 100.0% | 97.0% | 8/12 | 0 | 0 | 10 | 41 | 99.5% |
| 5 TPS, 10% misread | scramble known | 99.3% | 98.3% | 9/12 | 1 | 1 | 5 | 12 | 96.1% |
| 5 TPS, 10% misread | scramble unknown (backward) | 100.0% | 98.2% | 9/12 | 0 | 0 | 6 | 41 | 99.7% |
| 8 TPS, 50% occl, 10% misread | scramble known | 100.0% | 96.5% | 7/12 | 1 | 1 | 11 | 19 | 97.9% |
| 8 TPS, 50% occl, 10% misread | scramble unknown (backward) | 97.6% | 95.5% | 8/12 | 3 | 6 | 10 | 59 | 94.0% |
| 5 TPS, no pose evidence | scramble known | 98.2% | 94.9% | 7/12 | 1 | 4 | 14 | 10 | 96.1% |
| 5 TPS, no pose evidence | scramble unknown (backward) | 100.0% | 97.7% | 8/12 | 0 | 0 | 8 | 37 | 99.7% |

Observations: remaining strict errors are order ambiguities that produce identical states
(a rotation and a turn inside the same blurred interval). 30 fps limits 12 TPS solves; 60 fps
recovers them. Backward decoding (unknown scramble) is slightly weaker at high TPS.

## End-to-end benchmark (rendered synthetic video)

`node scripts/eval-vision.ts` (N=4 solves of ~20 moves per row, 480×360 unless stated, 30 fps):
software-rendered frames with perspective, hands occluding the cube, background clutter including
cube-coloured patches, hand wobble, y rotations, pauses, sensor noise; layer turns rendered
part-way through. Renderer -> `CubeTracker` -> `decodeVideo` -> metrics.

"Grip-free" allows one global re-labelling of the whole sequence (with random-move test solves
U/D and F/B cannot be told apart; real CFOP solves are U/R-heavy, which grip inference uses).

| Condition | Mode | Layer-turn accuracy (canonical, grip-free) | Strict | Grip matched | Time error (ms) | State agreement | Frames with ≥1 face | ms/frame |
|---|---|---|---|---|---|---|---|---|
| baseline: 4 TPS, 30 fps, hands, clutter | scramble known | 100.0% | 52.4% | 1/4 | 50 | 100.0% | 99.1% | 37.6 |
| baseline: 4 TPS, 30 fps, hands, clutter | scramble unknown (backward) | 92.4% | 49.1% | 1/4 | 52 | 77.7% | 99.1% | 37.6 |
| 7 TPS | scramble known | 100.0% | 52.4% | 1/4 | 43 | 100.0% | 98.5% | 37.0 |
| 7 TPS | scramble unknown (backward) | 100.0% | 52.4% | 1/4 | 42 | 100.0% | 98.5% | 37.0 |
| dim warm light, blur 1 | scramble known | 91.1% | 47.8% | 1/4 | 52 | 95.7% | 96.5% | 43.4 |
| dim warm light, blur 1 | scramble unknown (backward) | 89.3% | 31.5% | 0/4 | 50 | 95.7% | 96.5% | 43.4 |
| steep view (pitch 0.8), more wobble | scramble known | 89.8% | 45.5% | 1/4 | 64 | 87.2% | 97.8% | 37.3 |
| steep view (pitch 0.8), more wobble | scramble unknown (backward) | 97.7% | 52.4% | 1/4 | 44 | 99.1% | 97.8% | 37.3 |
| stickerless (thin dark seams) | scramble known | 95.3% | 38.2% | 0/4 | 44 | 98.9% | 97.2% | 36.7 |
| stickerless (thin dark seams) | scramble unknown (backward) | 95.2% | 37.5% | 0/4 | 42 | 99.5% | 97.2% | 36.7 |
| small cube in a wide frame (960px, distance 30) | scramble known | 100.0% | 52.4% | 1/4 | 57 | 100.0% | 96.7% | 32.6 |
| small cube in a wide frame (960px, distance 30) | scramble unknown (backward) | 100.0% | 52.4% | 1/4 | 52 | 100.0% | 96.7% | 32.6 |


Known weak spots in these numbers: backward decoding (no scramble) occasionally derails on one
case; dim, tinted, blurred light is ~90%. Sample size is small (4 solves per row).

How the front end got here (each step measured with `scripts/diag-frames.ts`):
static-frame sticker error 7% -> 0.3% after log-chromaticity colour; partial-lattice placement
cut dim-light errors 3.3% -> 0.4%; region-of-interest processing took the small-cube case from
~70% to 100%; model-based facelet reads took stickerless from ~35% to ~95%.

## Not yet measured

- Vision front end on rendered frames (in progress) and on real webcam footage.
- End-to-end accuracy on real solves. Plan: record webcam video while solving a Bluetooth
  smart cube, which provides exact move labels and timing (see `research/vision.md`).
- Robustness across users, cubes (stickered vs stickerless), cameras and lighting.
