# Recognition — design and measured results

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

## Not yet measured

- Vision front end on rendered frames (in progress) and on real webcam footage.
- End-to-end accuracy on real solves. Plan: record webcam video while solving a Bluetooth
  smart cube, which provides exact move labels and timing (see `research/vision.md`).
- Robustness across users, cubes (stickered vs stickerless), cameras and lighting.
