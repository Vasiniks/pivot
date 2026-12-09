# Webcam cube recognition — prior art & feasibility (researched 2026-12-09)

## 1. Prior art: projects and papers

**Live move tracking on a physical cube (rare)**

- **felikemath/Rubik-s-Cube-Move-Detection** (UCLA student project) — the only published *learned* live-move recognizer found. Pipeline: YOLOv8 detector crops cube → YOLOv8 moving/stationary classifier segments sequences → temporal classifier (MediaPipe-hand-landmark LSTM, ConvLSTM on crops, optical-flow BiCNN, or LSTM+ConvLSTM). Recognizes **only R, U, F** (one direction each); does not read sticker colors/state. Reported (tiny test set, ~40 sequences, same background/camera/turning style, inconsistent figures between README sections): LSTM 82.35%, ConvLSTM 91.84%, combined 94.12%, BiCNN 41.42%. **No license.** Authors state models are fitted to one turning style, one cube size, one camera angle. https://github.com/felikemath/Rubik-s-Cube-Move-Detection
- **Davidaprilio/rubiks PR #1 "visual solver"** (TypeScript browser app, merged Sep 2026) — the only *browser* live tracker found. Web-worker pose estimation (PnP over sticker grids / whole-face blobs, color-region alignment), compares stickers read from estimated pose against expected state to detect twists, mirrors physical cube orientation in 3D, has capture/replay dev tooling. Runs ~once per camera frame (~30 fps claimed). **No quantitative accuracy reported** ("verified against the cube model" only); **no license visible**. https://github.com/Davidaprilio/rubiks/pull/1
- **Charles-AM/RubikVison** — prototype only: detects a face quad, perspective-warps, classifies 9 stickers (HSV + red/green ratio, center-based calibration, 5-frame voting), logs solves when all six solved faces seen. Explicitly does **not** track moves or reconstruct hidden state. No accuracy figures; no license. https://github.com/Charles-AM/RubikVison

**State scanning only (mature, many repos)**

- **kkoomen/qbr** — Python/OpenCV, scan six faces face-by-face, centers define face identity, CIEDE2000 color matching, per-cube calibration mode, Kociemba solve. MIT. README claims "99.9% guarantee" with calibration + good lighting (marketing claim, not a measurement). https://github.com/kkoomen/qbr
- **alexander-graf/rubiks-solver** — Python/OpenCV/FastAPI/three.js; photo capture per face, center-referenced colors, exactly-9-per-color constraint, flags uncertain stickers, impossible corners/edges in red, manual correction, then guided solve. MIT. No measured accuracy. https://github.com/alexander-graf/rubiks-solver
- Common pattern across many scanner repos (e.g. Szostak21/Cube_Solver, hemish-patel5): HSV or Lab sampling → balanced assignment (exactly 9 stickers/color) → solvability validation → rescan/manual fix on failure. No measured accuracies reported in most. https://github.com/Szostak21/Cube_Solver

## 2. Datasets

- **No public dataset of cube-solving video with move annotations was found** (searched GitHub, Hugging Face, Kaggle, arXiv). Kaggle/HF "cube" hits are unrelated robot-arm pick-and-place datasets. *Uncertain: absence from search results is not proof none exists.*
- **Color-recognition stills:** "Color Recognition for Rubik's Cube Robot" — 348 images (18,792 sticker blocks), 5 lighting conditions, hand-cropped faces. https://arxiv.org/html/1901.03470
- **Smart-cube logging tooling exists specifically to create such a dataset:** radomil-baran/cube-logger (MIT, browser/Web Bluetooth, JSON-Lines logs with raw GATT + decoded MOVE/FACELETS events) states it exists so contributors can record sessions "for the rubiks-move-recognition dataset" — but that dataset's repo/host and its video-pairing method were **not found**; cube-logger itself makes no mention of video synchronization. https://github.com/radomil-baran/cube-logger

## 3. Sticker color classification under varying lighting

- Fixed HSV thresholds break under lighting change; the dominant failure is **red/orange overlap from color drifting** (arXiv 1901.03470 above).
- **Center-referenced labeling** is the strongest classical result: centers known a priori (one of each color) propagate labels to nearest neighbors. Reported sticker accuracy: KNN baseline 86.45% overall, center-propagation DWLP **97.63%** (per-condition range 93.9–100%). Offline trained classifier (SB-ELM) reached ~99% *within* a lighting condition but only 84–88% mixed. https://arxiv.org/html/1901.03470
- Student-paper benchmark (Stanford, Ng): lighting compensation + classification, 94% overall, varying 87–97% by lighting (sunlight/desk lamp/flash). Not peer-reviewed; treat cautiously. https://stacks.stanford.edu/file/druid:yj296hj2790/Ng_Rubiks%20Cube_Reconstruction_from_Images.pdf
- Practical recipe from scanner repos: calibrate from the six centers (in Lab/CIEDE2000, which separates lightness from chroma), enforce exactly 9 stickers per color, per-sticker confidence + manual correction, and Kociemba solvability check as a reject/rescan signal (qbr, alexander-graf above).

## 4. Browser feasibility

- **Frame timestamps:** `requestVideoFrameCallback` gives per-frame `mediaTime`/`presentedFrames`/`expectedDisplayTime` (true presentation timestamps, unlike `currentTime`/rAF jitter); supported Chrome 83+, Safari 15.4+, Firefox 132+ per MDN — feature-detect anyway. https://developer.mozilla.org/en-US/docs/Web/API/HTMLVideoElement/requestVideoFrameCallback
- **OpenCV.js:** heavy by default (~6–11 MB raw depending on version/packaging; ~2.5–3.5 MB compressed in one measurement), trimmable to ~1–4 MB with a custom module whitelist (core+imgproc only is enough for contour/homography/color work). https://answers.opencv.org/question/229032/opencv_jswasm-is-too-large/ , https://lambda-it.ch/blog/build-opencv-js
- **MediaPipe Tasks (web):** `HandLandmarker` in `runningMode:"VIDEO"`, `detectForVideo(frame, monotonicTimestampMs)`, GPU delegate option; 21 landmarks/hand are plausible for occlusion/grip features and for gating "hand is turning a layer" (the felikemath LSTM used exactly 42×3 landmark inputs). Model/WASM sizes from secondary audit (~7.8 MB task file, ~14.7 MB shared WASM) — *uncertain, verify before budgeting*. https://developers.google.com/edge/mediapipe/solutions
- **ONNX Runtime Web:** `executionProviders:['webgpu','wasm']`; WASM multithreading + SIMD require cross-origin isolation (COOP/COEP), default threads = min(half of cores, 4). Benchmarks found are for unrelated large models (video matting, background removal): 4-thread WASM 2.6–3.0× single-thread; WebGPU faster but one report found silent WASM fallback and one silently-wrong WebGPU output — **verify backend and output correctness at runtime**. No grounded fps figure exists for a small ConvLSTM/TCN on 30–60 fps crops; a landmarks/low-res-crop temporal model is *plausibly* real-time in WASM, but this is an assumption to benchmark, not a measurement. https://onnxruntime.ai/docs/tutorials/web/performance-diagnosis.html , https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html

## 5. Realistic assessment for fast solves

- Context: elite solves run ~12–15 TPS (e.g. 2.51 s single at ~12.75 TPS; 3.91 s average with per-solve 11.5–15.7 TPS). https://ruwix.com/blog/rubiks-cube-world-record-2_51-xuanyi-geng/ , https://ruwix.com/blog/yiheng-wang-3-91-rubiks-cube-record/
- Arithmetic (not a measurement): at 8 TPS each move lasts ~125 ms → ~4 frames at 30 fps, ~7–8 at 60 fps, much of it motion-blurred and finger-occluded. **No published system demonstrates move recognition at anywhere near this speed**; the best learned result (94.12%) is 3 move classes on ~40 fixed-setup sequences.
- Error compounding (arithmetic): even at 95% per-move accuracy, P(clean 50-move reconstruction) ≈ 0.95^50 ≈ 8%. So exact state reconstruction at speed needs ≳99% per-move — far beyond demonstrated prior art. A plausible near-term product at 8+ TPS is *approximate* feedback (move counting, pause detection, phase timing), not exact reconstruction. Any specific accuracy claim beyond this would be invented — none is made here.
- Main failure modes: fingers occlude the turning layer (the defining problem — hands hold the cube); only 2–3 faces visible from a fixed camera, so hidden-face state must be maintained by integrating inferred moves (errors compound); whole-cube reorientations vs face turns are easily confused; double turns (U2) vs two U's, wide/slice moves, regrips; motion blur; auto-exposure/white-balance shifts and specular glare move colors (red/orange first); pose jitter at the moment of layer alignment.

**Staged approach**

1. **State scanning first** (mature prior art): center-calibrated Lab/HSV matching, balanced assignment, solvability validation, manual correction UI. This alone supports "scan → guided solve/timer" features.
2. **Slow-turn tracking:** between stable states, diff pose-estimated sticker reads to infer twists/rotations (Davidaprilio approach), with synthetic-render replay tests. Works only when turns are deliberate enough for stable frames — validate, don't assume, the speed ceiling.
3. **Learned temporal model:** train on smart-cube-labeled data (below), inputs = cube crops + hand landmarks + optical flow, evaluated on held-out solvers/cubes/cameras (felikemath's single-setup overfitting is the cautionary tale).

**Smart cube as ground-truth labeler (clear precedent)**

- poliva/smartcube-web-bluetooth (MIT) and afedotov/gan-web-bluetooth (MIT) decode GAN/Giiker/MoYu/QiYi/GoCube moves, facelets, and gyro over Web Bluetooth in-browser. https://github.com/poliva/smartcube-web-bluetooth , https://github.com/afedotov/gan-web-bluetooth
- Timing caveat documented by both libraries and cube-logger: host timestamps include BT latency (up to a few hundred ms) and cube clocks drift — proven fix (originated in csTimer, shipped as `cubeTimestampLinearFit()`) is recording both clocks per move and linear-fitting cube→host time. Some drivers re-anchor timestamps, so raw GATT (which cube-logger records) is the safest ground truth for offline decoding.
- **Unresolved:** the `rubiks-move-recognition` dataset itself (host, size, video sync method) could not be located; whether cube-logger sessions are actually paired with video is undocumented.
