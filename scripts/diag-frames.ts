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
  base: {},
  dim: { render: { tint: [1.1, 0.95, 0.7], blur: 1, noise: 9 } },
  tint: { render: { tint: [1.1, 0.95, 0.7] } },
  blur: { render: { blur: 1, noise: 9 } },
  steep: { pitch: 0.8, wobble: 0.15 },
}
const seed = Number(process.argv[2] ?? 1)
const cond = process.argv[3] ?? 'base'
const { solution, held } = solveCase(seed)
const v = syntheticVideo(held, solution, { seed, ...conds[cond] })
const tr = new CubeTracker()
let stat = { staticFrames: 0, staticPerfect: 0, staticStickers: 0, staticWrong: 0, movingStickers: 0, movingWrong: 0, empty: 0 }
const worst: string[] = []
for (let f = 0; f < v.frameCount; f++) {
  const a = tr.process(v.render(f), v.frameTime(f))
  const fl = [...a.obs.facelets]
  if (!fl.length) { stat.empty++; continue }
  const am = fl.map((_, k) => { let b = 0; for (let c = 1; c < 6; c++) if (a.obs.probs[k * 6 + c]! > a.obs.probs[k * 6 + b]!) b = c; return b })
  let bo = 0
  for (const o of ORIENTATIONS) { const s = applyAlg(v.stateAt(f), o.rotation); bo = Math.max(bo, fl.filter((x, k) => s[x] === am[k]).length) }
  const wrong = fl.length - bo
  if (v.inMotion(f)) { stat.movingStickers += fl.length; stat.movingWrong += wrong }
  else {
    stat.staticFrames++; stat.staticStickers += fl.length; stat.staticWrong += wrong
    if (!wrong) stat.staticPerfect++
    else if (worst.length < 12) worst.push(`f${f} wrong ${wrong}/${fl.length} q=${a.obs.quality.toFixed(2)} faces=${a.faces.map((x) => x.lattice.count + (x.consistent ? '' : '*')).join(',')}`)
  }
}
console.log(cond, 'seed', seed, JSON.stringify(stat))
console.log(`static sticker error ${(100 * stat.staticWrong / stat.staticStickers).toFixed(2)}%, moving-frame sticker error ${(100 * stat.movingWrong / Math.max(1, stat.movingStickers)).toFixed(2)}%`)
console.log(worst.join('\n'))
