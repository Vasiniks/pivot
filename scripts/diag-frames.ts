/*
 * Per-frame sticker-reading accuracy of the vision front end against ground
 * truth (best of the 24 orientations per frame, so labelling changes from
 * rotations don't count as errors). Separates vision errors from decoder errors.
 * Run: node scripts/diag-frames.ts [seed] [condition]
 */
import { ORIENTATIONS, applyAlg } from '@pivot/cube-engine'
import { CubeTracker, syntheticVideo, type SyntheticVideoConfig } from '@pivot/vision'
import { solveCase } from './lib-cases.ts'

const conds: Record<string, Partial<SyntheticVideoConfig>> = {
  base: { render: { blur: 1 } },
  dim: { render: { tint: [1.1, 0.95, 0.7], blur: 1, noise: 9 } },
  tint: { render: { tint: [1.1, 0.95, 0.7] } },
  blur: { render: { blur: 1, noise: 9 } },
  steep: { pitch: 0.8, wobble: 0.15, render: { blur: 1 } },
  wr: { tps: 11, turnMs: 70, rotationMs: 160, overlapAt: 0.6, shutter: 0.5, pauseProb: 0.02, render: { blur: 1 } },
  wr60: { tps: 11, turnMs: 70, rotationMs: 160, overlapAt: 0.6, shutter: 0.5, pauseProb: 0.02, fps: 60, render: { blur: 1 } },
  stickered: { render: { style: 'stickered' } },
}
const seed = Number(process.argv[2] ?? 1)
const cond = process.argv[3] ?? 'base'
const { solution, held } = solveCase(seed)
const v = syntheticVideo(held, solution, { seed, ...conds[cond] })
const tr = new CubeTracker()
let stat = { staticFrames: 0, staticPerfect: 0, staticStickers: 0, staticWrong: 0, movingStickers: 0, movingWrong: 0, movingWrongModel: 0, movingWrongBlob: 0, empty: 0 }
const worst: string[] = []
for (let f = 0; f < v.frameCount; f++) {
  const a = tr.process(v.render(f), v.frameTime(f))
  const fl = [...a.obs.facelets]
  if (!fl.length) { stat.empty++; continue }
  const am = fl.map((_, k) => { let b = 0; for (let c = 1; c < 6; c++) if (a.obs.probs[k * 6 + c]! > a.obs.probs[k * 6 + b]!) b = c; return b })
  let bo = 0
  for (const o of ORIENTATIONS) { const s = applyAlg(v.stateAt(f), o.rotation); bo = Math.max(bo, fl.filter((x, k) => s[x] === am[k]).length) }
  let bestS: number[] = []
  { let bm = -1; for (const o of ORIENTATIONS) { const s = applyAlg(v.stateAt(f), o.rotation); const m = fl.filter((x, k) => s[x] === am[k]).length; if (m > bm) { bm = m; bestS = [...s] } } }
  if (v.inMotion(f)) {
    // a read matching the state after the move(s) in progress is also right:
    // near the end of a turn the cube already shows the new state
    const tm = v.frameTime(f)
    const after = v.stateAt(Math.min(v.frameCount - 1, f + Math.ceil(v.config.fps * 0.4)))
    let bestPair: [number[], number[]] = [[], []], bm = -1
    for (const o of ORIENTATIONS) {
      const s0 = applyAlg(v.stateAt(f), o.rotation), s1 = applyAlg(after, o.rotation)
      const m = fl.filter((x, k) => s0[x] === am[k] || s1[x] === am[k]).length
      if (m > bm) { bm = m; bestPair = [[...s0], [...s1]] }
    }
    void tm
    fl.forEach((x, k) => { if (bestPair[0][x] !== am[k] && bestPair[1][x] !== am[k]) (a.modelRead[k] ? stat.movingWrongModel++ : stat.movingWrongBlob++) })
  }
  const wrong = fl.length - bo
  if (v.inMotion(f)) { stat.movingStickers += fl.length; stat.movingWrong += wrong }
  else {
    stat.staticFrames++; stat.staticStickers += fl.length; stat.staticWrong += wrong
    if (!wrong) stat.staticPerfect++
    else if (worst.length < 12) worst.push(`f${f} wrong ${wrong}/${fl.length} q=${a.obs.quality.toFixed(2)} faces=${a.faces.map((x) => x.lattice.count + (x.consistent ? '' : '*')).join(',')}`)
  }
}
console.log(cond, 'seed', seed, JSON.stringify(stat))
console.log(`static sticker error ${(100 * stat.staticWrong / stat.staticStickers).toFixed(2)}%, mid-turn sticker error ${(100 * (stat.movingWrongModel + stat.movingWrongBlob) / Math.max(1, stat.movingStickers)).toFixed(2)}% (a read matching the state before or after the turn counts as right)`)
console.log(worst.join('\n'))
