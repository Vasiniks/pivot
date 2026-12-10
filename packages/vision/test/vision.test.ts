import { describe, expect, it } from 'vitest'
import { ORIENTATIONS, SOLVED, applyAlg, isSolved, parseAlg } from '@pivot/cube-engine'
import { compareUpToGrip } from '@pivot/recognition'
import { CUBE_SYMMETRIES, CubeTracker, decodeVideo, rotationAngle, findBlobs, findLattices, matMul, renderCube, rotX, rotY, syntheticVideo, type FrameAnalysis } from '../src/index.ts'

const pose = { R: matMul(rotX(0.5), rotY(-0.6)), T: [0.8, -0.3, -12] as [number, number, number] }

// The sticker-grid detector is defined on stickered cubes (separate stickers on
// a dark body); stickerless cubes merge same-coloured pieces and rely on model
// tracking, tested below.
describe('lattice detection (stickered cube)', () => {
  it('finds the three visible faces of a held cube', () => {
    const r = renderCube(applyAlg(SOLVED, "R U R' U' F2 D"), pose, { width: 640, height: 480, seed: 3, hands: 0, style: 'stickered' })
    const lat = findLattices(findBlobs(r.image))
    expect(lat.length).toBe(3)
    // stickers seen nearly edge-on (a few px wide) may be missed
    expect(lat.reduce((n, l) => n + l.count, 0)).toBeGreaterThanOrEqual(25)
    for (const l of lat) {
      expect(l.count).toBeGreaterThanOrEqual(8)
      expect(l.residual).toBeLessThan(0.05)
    }
  })

  it('keeps only the stationary stickers of a face whose layer is mid-turn', () => {
    const r = renderCube(applyAlg(SOLVED, "R U R' U' F2 D"), pose, { width: 640, height: 480, seed: 3, style: 'stickered' }, { move: parseAlg('R')[0]!, progress: 0.35 })
    const lat = findLattices(findBlobs(r.image))
    expect(lat.length).toBeGreaterThanOrEqual(2)
    for (const l of lat) expect(l.residual).toBeLessThan(0.05)
  })
})

describe('tracker', () => {
  for (const style of ['stickered', 'stickerless'] as const)
    it(`reads every visible sticker of a static frame correctly (${style}, up to the held orientation)`, () => {
      const state = applyAlg(SOLVED, "R U R' U' F2 D L' B")
      const tr = new CubeTracker()
      const r = renderCube(state, pose, { width: 640, height: 480, seed: 5, hands: 0, style, blur: style === 'stickerless' ? 1 : 0 })
      let a: FrameAnalysis | null = null
      for (let i = 0; i < 3; i++) a = tr.process(r.image, i * 33)
      const obs = a!.obs
      // stickered: nearly every visible sticker is read; stickerless (cold
      // start, merged same-coloured pieces): measured 15 of 27, all correct
      expect(obs.facelets.length).toBeGreaterThanOrEqual(style === 'stickered' ? 25 : 12)
      const argmax = (k: number) => { let b = 0; for (let c = 1; c < 6; c++) if (obs.probs[k * 6 + c]! > obs.probs[k * 6 + b]!) b = c; return b }
      const best = Math.max(...ORIENTATIONS.map((o) => {
        const s = applyAlg(state, o.rotation)
        return [...obs.facelets].filter((f, k) => s[f] === argmax(k)).length
      }))
      // every sticker that is observed is read correctly
      expect(best).toBe(obs.facelets.length)
    })

  it('tracks the pose of a stickerless cube through a solve, including mid-turn frames', () => {
    const video = syntheticVideo(applyAlg(SOLVED, parseAlg("L' D F2 U R U' R'")), parseAlg("R U R' U' F2 D' L"), { seed: 4, width: 400, height: 300, render: { blur: 1 } })
    const tr = new CubeTracker()
    let posed = 0, accurate = 0
    for (let f = 0; f < video.frameCount; f++) {
      const a = tr.process(video.render(f), video.frameTime(f))
      if (!a.body) continue
      posed++
      const err = Math.min(...CUBE_SYMMETRIES.map((S) => rotationAngle(a.body!, matMul(video.poseAt(f).R, S))))
      if (err < (3 * Math.PI) / 180) accurate++
    }
    expect(posed / video.frameCount).toBeGreaterThan(0.8)
    // the poses the tracker reports are right (measured 96.8% within 3°)
    expect(accurate / posed).toBeGreaterThan(0.95)
  }, 60_000)
})

describe('end to end on a rendered solve', () => {
  it('recovers the move sequence from video frames with no scramble given (stickered)', () => {
    const solution = parseAlg("R U R' U' y F2 D' L")
    const video = syntheticVideo(applyAlg(SOLVED, parseAlg("L' D F2 y' U R U' R'")), solution, { seed: 3, width: 400, height: 300, render: { style: 'stickered' } })
    expect(isSolved(video.stateAt(video.frameCount - 1))).toBe(true)
    const tr = new CubeTracker()
    const analyses: FrameAnalysis[] = []
    for (let f = 0; f < video.frameCount; f++) analyses.push(tr.process(video.render(f), video.frameTime(f)))
    const r = decodeVideo(analyses, { colourModel: tr.colour })
    const c = compareUpToGrip(video.truth, r.events)
    expect(c.moveAccuracy).toBe(1)
  }, 60_000)
})
