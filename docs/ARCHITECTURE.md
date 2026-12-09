# PIVOT — Architecture & Implementation Plan

PIVOT is a static-first, browser-only speedcubing instrument: capture a solve from the
laptop webcam, reconstruct every turn and rotation, replay it in sync with the footage,
and explain how it could have been better. Everything runs locally.

## Principles

1. **The event stream is the source of truth.** Video is evidence; cube states,
   analytics and analysis are *derived* from the (correctable) move-event stream and are
   always recomputable.
2. **Honest capability labels.** Nothing simulated is presented as measured. Webcam move
   recognition is experimental until it meets the acceptance bar below.
3. **Framework-independent core.** `cube-engine`, the solve/event format, analytics and
   the solver are plain TypeScript packages with no DOM or React dependency, so a future
   server (multiplayer, Elo) can import them unchanged.

## Layout

```
packages/
  cube-engine/   facelet state, notation, moves, rotations, orientation, validation  [done]
  solve-model/   event types, solve record, corrections, reconstruction, wire format [done]
  analytics/     TPS, rolling TPS, pauses, consistency, CFOP segmentation, averages [done]
  solver/        optimal cross [done]; OLL/PLL dataset [in progress]; x-cross, F2L, LL analysis [todo]
apps/
  web/           Vite + React UI: vision, recording, replay, storage, 3D view
    src/vision/      camera, calibration, sticker sampling, tracking (workers)
    src/recording/   MediaRecorder lifecycle, chunk persistence, shared timebase
    src/storage/     IndexedDB (metadata + chunk index), OPFS/IDB video chunks, import/export
    src/replay/      synchronized playback controller
    src/ui/          design system + screens
```

Stack: Vite 8 + React 19 + TypeScript (static build), three.js + React Three Fiber,
Vitest, `idb` for IndexedDB, Web Workers for vision/solver. (Vite instead of Next.js:
the app is a pure static client; Next adds nothing here.)

## Key decisions

- **Own cube engine** (not cubing.js `kpuzzle`): a 54-facelet model whose move
  permutations are *derived from 3D geometry*, so face, wide, slice moves and x/y/z
  rotations share one code path and orientation is part of state (centres move).
  Rotations are a distinct move kind and are never silently folded into face turns.
  `R2` and `R2'` are kept distinct (same state, different physical motion).
- **Own solver** (cross/x-cross IDA* with pruning tables, CFOP segmentation, OLL/PLL
  classification). csTimer and most solvers are GPL; we reimplement ideas, not code.
  OLL/PLL dataset is authored in-repo and *validated by the engine* (each alg must
  produce its case).
- **Shared timebase**: all timestamps are `performance.now()`-relative to a session
  `t0`, captured immediately before `MediaRecorder.start()`. Frame timing comes from
  `requestVideoFrameCallback` (`captureTime`/`presentationTime` share that origin). We
  store sampled (wall, media) pairs to fit offset/drift rather than assume 1:1.
- **Video storage**: MediaRecorder with a 1 s timeslice; every chunk persisted as it
  arrives (ArrayBuffer in IndexedDB — Safari has Blob-in-IDB bugs). Session record is
  written first, `finalized` last, so interrupted sessions are recoverable.
  WebM from Chrome has no duration/cues; we patch duration and seek by our own index.

## Vision strategy (staged; the main technical risk)

Prior art (see `docs/research/vision.md`): mature *state scanning* exists; *live move
recognition* has one tiny learned prototype (3 move classes, single setup) and one
browser pose-tracking prototype with no accuracy numbers. No public annotated dataset.
At 8+ TPS a move spans ~4 frames at 30 fps, and per-move errors compound
(95 % per move ⇒ ~8 % clean 50-move reconstructions).

1. **Calibration + state scan** — centre-referenced Lab colour classification,
   9-per-colour balancing, validity check via `cube-engine.validate`, manual fix-up.
2. **Slow-turn tracking** — diff stable visible-face reads against the engine's
   predicted states for each candidate move/rotation; accept the unique consistent one,
   flag ambiguity. Works for deliberate turning; measure its speed ceiling.
3. **Learned temporal model** — needs ground truth. Plan: record webcam video while
   solving a Bluetooth smart cube (Web Bluetooth, MIT drivers exist) to auto-label
   moves; train a small temporal model on crops + hand landmarks; run with ONNX
   Runtime Web in a worker. Evaluate on held-out users/cubes/cameras.

Until stage 3 meets the bar, recognised moves are labelled *experimental* and the
manual/corrected event stream is what analytics use.

## Acceptance criteria

| Area | Criterion |
|---|---|
| cube-engine | All 18 face turns, wide, slice and rotation moves match reference facelets; group identities hold; validation catches twist/flip/parity/mirror/count errors (automated). |
| solve-model | Editing any event recomputes all later states; event order is strictly by timestamp; reconstruction of a solve ends solved iff its moves solve the scramble. |
| recording | A 60 s session survives a tab kill with ≥ (duration − 1 s) of video recoverable; video/event alignment error ≤ 1 frame measured with an on-screen flash test. |
| replay | Seeking to any move shows the 3D state equal to `reconstruct(events)[i]`, video within ±1 frame of the event timestamp. |
| solver | Cross solutions are optimal (verified against brute-force BFS on random sample); every OLL/PLL alg in the dataset reproduces its case. |
| vision (stage 2) | On a recorded test set at ≤ 2 TPS: sequence accuracy, missed/duplicate moves, timestamp error and latency reported per clip; shipped as non-experimental only at ≥ 99 % per-move accuracy. |

## Roadmap status

- Phase 1 — Foundation: ✅ architecture, cube engine, design system, 3D cube, keyboard move input, validation.
- Phase 2 — Camera & recording: ✅ camera access + errors, measured frame timing, lighting check,
  centre-calibrated colour reading, chunked recording with recovery, timed webcam solves.
  ⏳ full six-face state scan; flash-test measurement of video/event alignment.
- Phase 3 — Recognition: ⛔ not started. Live move recognition is labelled unavailable in the app.
  Next step is the data pipeline (smart-cube-labelled webcam recordings), not a model.
- Phase 4 — Live analytics & replay: ✅ live TPS/turns/rotations/gap variation/CFOP splits, solve track,
  synchronised replay (video, 3D, notation, track), stepping, speed, scrub, corrections, local persistence.
- Phase 5 — Solution analysis: ✅ optimal cross with alternatives (worker). ⏳ x-cross, F2L, OLL/PLL
  recognition and alternatives, human-execution model.
- Phase 6 — Competitive platform: not started; core packages are framework-free and server-importable.

## Known limitations

- Webcam solves have no move events until the user enters them in replay (no recognition yet).
- Video media time 0 is assumed to equal session time 0; encoder start-up offset is not yet measured.
- Chrome WebM recordings lack duration/cues; seeking works but the native duration may read as unknown.
- Scrambles are random-move, not WCA random-state.
