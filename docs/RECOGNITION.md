# Recognition — design and measured results

## Where things stand (2026-12-10)

- **Real footage does not work yet.** On openly licensed real solve videos (below) the cube is
  found in 17–45% of frames and the decoded moves are not the real solutions. Everything that
  works is measured on rendered video only.
- **The main cube model is now stickerless** (modern speedcubes: coloured tiles, hairline
  seams, same-coloured neighbours merge into one region). On rendered stickerless video the
  pipeline recovers ~72–93% of moves at 4 TPS; it was ~20–30% before model-based tracking.
  The classic stickered cube is at 100%.
- **World-record pace is not handled yet**: at 11 TPS with overlapping turns and motion blur,
  move accuracy is low (table below), at 30 and at 60 fps.
- *Analyse video* runs this pipeline in the browser on a video file; live webcam recognition is
  not wired up.

## Pipeline

```
video frame ──► vision front end ──► FrameObservation ──► decoder ──► move events
               (packages/vision)     (view-frame sticker    (packages/recognition)
                                      colour likelihoods,
                                      quality, pose motion)
```

1. **Vision front end** (per frame, worker; `packages/vision`):
   - *Face grids*: sticker regions that are projected squares, grouped into 3×3 lattices
     (`lattice.ts`); rectangles of merged same-coloured pieces are matched as 1×2…3×3 blocks.
     Reliable on stickered cubes; on stickerless cubes too few isolated pieces remain.
   - *Model-based tracking* (`modelfit.ts`): the cube model's edges are projected with the
     predicted pose (constant velocity) and aligned to colour edges by robust Gauss–Newton.
     Every pose, from a grid or from tracking, must pass *verification* (model edges on image
     edges, uniform facelets) or the frame reports nothing. The grid repeats every cubie, so
     one-cubie-shifted poses are tested and the one whose cells are cube colours (not
     background) wins. A cold start without any grid searches 151 orientations at the
     cube-coloured region and fits the best.
   - *Turning layers*: each visible facelet's borders are checked against image edges; a layer
     whose facelets lost their edges is turning, and all its readings are dropped for that frame
     (two layers when turns overlap). Grids on a turning face are rejected against the rigid
     model.
   - Cells map to facelets by projecting the verified model, then colour likelihoods (per-video
     calibrated), a quality score and whole-cube motion evidence go to the decoder.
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

`node scripts/eval-vision.ts` (N=3 solves of ~20 moves per row, 480×360 unless stated, 30 fps):
software-rendered frames with perspective, hands occluding the cube, background clutter including
cube-coloured patches, hand wobble, y rotations, pauses, sensor noise, light compression blur;
layer turns rendered part-way through. The main model is a **stickerless** cube (tiles cover each
cubie face with rounded corners and a hairline seam, so same-coloured neighbours merge).
"WR pace" overlaps turns (the next starts at 60% of the previous) and renders motion blur over
half the frame interval. Renderer -> `CubeTracker` -> `decodeVideo` -> metrics.

"Grip-free" allows one global re-labelling of the whole sequence (with random-move test solves
U/D and F/B cannot be told apart; real CFOP solves are U/R-heavy, which grip inference uses).

| Condition | Mode | Layer-turn accuracy (canonical, grip-free) | Strict | Grip matched | Time error (ms) | State agreement | Frames with ≥1 face | ms/frame |
|---|---|---|---|---|---|---|---|---|
| baseline: stickerless, 4 TPS, 30 fps, hands, clutter | scramble known | 66.4% | 32.2% | 0/3 | 163 | 35.0% | 85.2% | 63.9 |
| baseline: stickerless, 4 TPS, 30 fps, hands, clutter | scramble unknown (backward) | 75.6% | 44.0% | 1/3 | 256 | 44.9% | 85.2% | 63.9 |
| WR pace: 11 TPS, overlapping turns, motion blur, 30 fps | scramble known | 23.3% | 15.7% | 0/3 | 282 | 47.5% | 69.1% | 111.1 |
| WR pace: 11 TPS, overlapping turns, motion blur, 30 fps | scramble unknown (backward) | 26.7% | 13.0% | 0/3 | 318 | 33.4% | 69.1% | 111.1 |
| WR pace at 60 fps | scramble known | 23.3% | 13.0% | 0/3 | 259 | 48.1% | 71.3% | 105.4 |
| WR pace at 60 fps | scramble unknown (backward) | 30.0% | 21.8% | 0/3 | 310 | 32.7% | 71.3% | 105.4 |
| 7 TPS | scramble known | 55.0% | 15.7% | 0/3 | 70 | 26.6% | 77.2% | 53.8 |
| 7 TPS | scramble unknown (backward) | 55.0% | 28.7% | 0/3 | 114 | 45.6% | 77.2% | 53.8 |
| dim warm light, heavier blur | scramble known | 45.8% | 25.2% | 1/3 | 399 | 37.0% | 85.8% | 63.5 |
| dim warm light, heavier blur | scramble unknown (backward) | 74.0% | 40.6% | 1/3 | 478 | 72.3% | 85.8% | 63.5 |
| steep view (pitch 0.8), more wobble | scramble known | 76.3% | 48.1% | 1/3 | 142 | 54.1% | 87.3% | 50.7 |
| steep view (pitch 0.8), more wobble | scramble unknown (backward) | 92.8% | 49.9% | 1/3 | 268 | 83.1% | 87.3% | 50.7 |
| small cube in a wide frame (960px, distance 30) | scramble known | 100.0% | 50.1% | 1/3 | 146 | 83.5% | 89.0% | 66.6 |
| small cube in a wide frame (960px, distance 30) | scramble unknown (backward) | 81.7% | 40.9% | 1/3 | 121 | 77.8% | 89.0% | 66.6 |
| stickered cube (classic, black borders) | scramble known | 100.0% | 54.0% | 1/3 | 52 | 100.0% | 89.0% | 45.5 |
| stickered cube (classic, black borders) | scramble unknown (backward) | 100.0% | 54.0% | 1/3 | 58 | 100.0% | 89.0% | 45.5 |

Reading this table: the classic stickered cube is solved; stickerless works partly (per-frame
sticker reading is accurate, the remaining loss is in decoding: a whole-cube rotation decoded in
the wrong place re-expresses every later move); WR pace fails. N=3 is small; rows move by ±15
points between runs.

Per-frame sticker reading (`scripts/diag-frames.ts`, stickerless, seed 1): static frames 0.37%
wrong; mid-turn frames 1.6% (a read matching the state before or after the turn counts as
right); at WR pace 3.2% (30 fps) and 2.8% (60 fps). Pose tracking through a solve: 92–95% of
frames within 2° of the true pose, never lost, outside whole-cube rotations.

How the stickerless front end got here: sticker grids alone found the cube in ~20% of frames;
model-based tracking with verification ~90%; resolving the grid's one-cubie periodicity cut
static sticker errors 4.3% -> 0.4%; dropping readings from turning layers cut mid-turn errors
6.1% -> 1.6%.

## Real footage (no ground truth; `scripts/run-real.ts` writes an overlay video)

| Clip | Cube | Frames with readings | Decoded moves |
|---|---|---|---|
| Competition solve, phone, 960×720 30 fps (Wikimedia Commons, CC BY 4.0) | stickerless | 17% | not the real solution |
| Fridrich-method solve, 640×480 30 fps (Wikimedia Commons, CC BY-SA 3.0) | stickered | 45% | not the real solution |
| A user's own solve, phone portrait 1080×1920 60 fps (not in the repo) | stickerless | 46% | not the real solution |

What fails, from the overlays: frames where one face points at the camera with merged
same-coloured regions give no grid to start from; hands cover much of the cube; tracking is
lost on fast hand-held motion and re-acquisition without a grid is not yet good enough
(enabled only for the cold start; enabling it always found the cube in 75% of the competition
clip's frames but lowered decoding accuracy on rendered video). Clips are kept in `data/real/`
(git-ignored).

## Not yet measured

- End-to-end accuracy on real solves. Plan: record webcam video while solving a Bluetooth
  smart cube, which provides exact move labels and timing (see `research/vision.md`).
- Robustness across users, cubes (stickered vs stickerless), cameras and lighting.
