/*
 * End-to-end recognition benchmark on rendered synthetic solve videos:
 * renderer -> CubeTracker (vision front end) -> decoder -> metrics vs truth.
 * Run: node scripts/eval-vision.ts   (N=cases, WIDTH=pixels)
 */
import { ORIENTATIONS, SOLVED, applyAlg, formatMove, statesEqual } from '@pivot/cube-engine'
import { compareUpToGrip, compareMoves } from '@pivot/recognition'
import { CubeTracker, decodeVideo, statesPerFrame, syntheticVideo, type FrameAnalysis, type SyntheticVideoConfig } from '@pivot/vision'

import { solveCase } from './lib-cases.ts'

const N = Number(process.env.N ?? 4)
const WIDTH = Number(process.env.WIDTH ?? 480)
const VERBOSE = !!process.env.VERBOSE
const ONLY = process.env.ONLY
// The main cube model is stickerless (tiles cover each cubie face, hairline
// seams, rounded corners; same-coloured neighbours merge). Light compression
// blur (radius 1) on every row, as in real video.
const BASE = { blur: 1 } as const
const rows0: { label: string; cfg: Partial<SyntheticVideoConfig> }[] = [
  { label: 'baseline: stickerless, 4 TPS, 30 fps, hands, clutter', cfg: {} },
  { label: 'WR pace: 11 TPS, overlapping turns, motion blur, 30 fps', cfg: { tps: 11, turnMs: 70, rotationMs: 160, overlapAt: 0.6, shutter: 0.5, pauseProb: 0.02 } },
  { label: 'WR pace at 60 fps', cfg: { tps: 11, turnMs: 70, rotationMs: 160, overlapAt: 0.6, shutter: 0.5, pauseProb: 0.02, fps: 60 } },
  { label: '7 TPS', cfg: { tps: 7, turnMs: 95 } },
  { label: 'dim warm light, heavier blur', cfg: { render: { tint: [1.1, 0.95, 0.7], blur: 2, noise: 9 } } },
  { label: 'steep view (pitch 0.8), more wobble', cfg: { pitch: 0.8, wobble: 0.15 } },
  { label: 'small cube in a wide frame (960px, distance 30)', cfg: { width: 960, height: 540, distance: 30 } },
  { label: 'stickered cube (classic, black borders)', cfg: { render: { style: 'stickered', blur: 0 } } },
]
const rows = ONLY ? rows0.filter((r) => r.label.startsWith(ONLY)) : rows0
const FIRST = Number(process.env.FIRST ?? 1)
const out = ['| Condition | Mode | Layer-turn accuracy (canonical, grip-free) | Strict | Grip matched | Time error (ms) | State agreement | Frames with ≥1 face | ms/frame |', '|---|---|---|---|---|---|---|---|---|']
for (const row of rows) {
  const acc = { known: [0, 0, 0, 0, 0, 0], back: [0, 0, 0, 0, 0, 0] }
  let tracked = 0, frames = 0, ms = 0
  for (let i = FIRST; i < FIRST + N; i++) {
    const { scramble, solution, held } = solveCase(i)
    const video = syntheticVideo(held, solution, { seed: i, width: WIDTH, height: Math.round(WIDTH * 0.75), ...row.cfg, render: { ...BASE, ...row.cfg.render } })
    const tracker = new CubeTracker(JSON.parse(process.env.TRACKER ?? "{}"))
    const analyses: FrameAnalysis[] = []
    const t0 = performance.now()
    for (let f = 0; f < video.frameCount; f++) {
      const a = tracker.process(video.render(f), video.frameTime(f))
      analyses.push(a)
      if (a.obs.facelets.length) tracked++
    }
    ms += performance.now() - t0
    frames += video.frameCount
    const trueStates = Array.from({ length: video.frameCount }, (_, f) => video.stateAt(f))
    const motion = Array.from({ length: video.frameCount }, (_, f) => video.inMotion(f))
    for (const mode of ['known', 'back'] as const) {
      const colourRef = { colourModel: tracker.colour, iterations: Number(process.env.ITER ?? 0) }
      const r = decodeVideo(analyses, mode === 'known' ? { initial: applyAlg(SOLVED, scramble), ...colourRef } : colourRef)
      const c = compareUpToGrip(video.truth, r.events)
      const s = compareMoves(video.truth, r.events)
      const a = acc[mode]
      a[0]! += c.moveAccuracy
      a[1]! += s.moveAccuracy
      a[2]! += c.gripMatched ? 1 : 0
      a[3]! += s.meanTimeErrorMs ?? 0
      // state agreement up to one global whole-cube rotation (grip), on frames between moves
      const dec = statesPerFrame(r, video.frameCount)
      let bestAgree = 0
      for (const o of ORIENTATIONS) {
        let ok = 0, n = 0
        for (let f = 0; f < video.frameCount; f++) {
          if (motion[f]) continue
          n++
          if (statesEqual(applyAlg(trueStates[f]!, o.rotation), dec[f]!)) ok++
        }
        bestAgree = Math.max(bestAgree, n ? ok / n : 1)
      }
      a[4]! += bestAgree
      if (VERBOSE) console.error(`${row.label} #${i} ${mode} canon=${c.moveAccuracy.toFixed(3)} miss=${c.missed} ins=${c.inserted} sub=${c.substituted} passes=${r.passes}\n T ${video.truth.map((e) => formatMove(e.move)).join(' ')}\n D ${r.events.map((e) => formatMove(e.move)).join(' ')}`)
    }
  }
  for (const mode of ['known', 'back'] as const) {
    const a = acc[mode]
    out.push(`| ${row.label} | ${mode === 'known' ? 'scramble known' : 'scramble unknown (backward)'} | ${((100 * a[0]!) / N).toFixed(1)}% | ${((100 * a[1]!) / N).toFixed(1)}% | ${a[2]}/${N} | ${(a[3]! / N).toFixed(0)} | ${((100 * a[4]!) / N).toFixed(1)}% | ${((100 * tracked) / frames).toFixed(1)}% | ${(ms / frames).toFixed(1)} |`)
    console.error(out.at(-1))
  }
}
console.log(out.join('\n'))
