/// <reference lib="webworker" />
import { SOLVED, applyAlg, formatMove, parseAlg, serializeState } from '@pivot/cube-engine'
import { CubeTracker, applyH, decodeVideo, type FrameAnalysis } from '@pivot/vision'

/*
 * Vision worker: runs the cube tracker on video frames as they arrive and,
 * on request, decodes the whole clip. All recognition stays off the UI
 * thread; per-frame replies carry only what the overlay draws.
 */

export type VisionRequest =
  | { kind: 'reset' }
  | { kind: 'frame'; id: number; t: number; width: number; height: number; pixels: ArrayBuffer }
  | { kind: 'decode'; scramble: string | null }

export interface OverlayFace {
  /** image-space corners of the face's 3x3 grid outline */
  outline: [number, number][]
  consistent: boolean
}

export interface FrameReply {
  kind: 'frame'
  id: number
  t: number
  ms: number
  quality: number
  faces: OverlayFace[]
  /** observed stickers: position, decoded colour id (argmax), model read or blob */
  stickers: { x: number; y: number; colour: number; model: boolean }[]
  roi: { x: number; y: number; width: number; height: number } | null
  tracked: boolean
}

export interface DecodedMove {
  move: string
  t: number
  duration: number
  confidence: number
}

export interface DecodeReply {
  kind: 'decode'
  ok: boolean
  error?: string
  moves: DecodedMove[]
  initialState: string
  finalSolved: boolean
  finalConstraintMet: boolean
  frames: number
  trackedFrames: number
  ms: number
}

let tracker = new CubeTracker()
let analyses: FrameAnalysis[] = []

function overlay(a: FrameAnalysis): Omit<FrameReply, 'kind' | 'id' | 't' | 'ms'> {
  const faces = a.faces.map((f) => ({
    // a partial lattice placed with a row/column shift spans shifted grid coordinates
    outline: ([[-1.5, -1.5], [1.5, -1.5], [1.5, 1.5], [-1.5, 1.5]] as const).map(([i, j]) =>
      applyH(f.lattice.H, i - (f.shift?.[0] ?? 0), j - (f.shift?.[1] ?? 0)),
    ),
    consistent: f.consistent,
  }))
  const stickers = a.cells.map((c, k) => {
    let best = 0
    for (let q = 1; q < 6; q++) if (a.obs.probs[k * 6 + q]! > a.obs.probs[k * 6 + best]!) best = q
    return { x: c.x, y: c.y, colour: best, model: a.modelRead[k] === 1 }
  })
  return { quality: a.obs.quality, faces, stickers, roi: a.roi, tracked: a.obs.facelets.length > 0 }
}

self.onmessage = (e: MessageEvent<VisionRequest>) => {
  const req = e.data
  const post = (m: FrameReply | DecodeReply) => (self as unknown as Worker).postMessage(m)
  if (req.kind === 'reset') {
    tracker = new CubeTracker()
    analyses = []
    return
  }
  if (req.kind === 'frame') {
    const t0 = performance.now()
    const img = { width: req.width, height: req.height, data: new Uint8ClampedArray(req.pixels) }
    const a = tracker.process(img, req.t)
    analyses.push(a)
    post({ kind: 'frame', id: req.id, t: req.t, ms: performance.now() - t0, ...overlay(a) })
    return
  }
  // decode the whole clip
  const t0 = performance.now()
  try {
    const initial = req.scramble ? applyAlg(SOLVED, parseAlg(req.scramble)) : undefined
    const r = decodeVideo(analyses, { colourModel: tracker.colour, ...(initial ? { initial } : {}) })
    const finalSolved = r.finalState.every((c, i) => c === r.finalState[Math.floor(i / 9) * 9 + 4])
    post({
      kind: 'decode',
      ok: true,
      moves: r.events.map((ev) => ({ move: formatMove(ev.move), t: ev.t, duration: ev.duration, confidence: ev.confidence })),
      initialState: serializeState(r.initialState),
      finalSolved,
      finalConstraintMet: r.finalConstraintMet,
      frames: analyses.length,
      trackedFrames: analyses.filter((a) => a.obs.facelets.length > 0).length,
      ms: performance.now() - t0,
    })
  } catch (err) {
    post({ kind: 'decode', ok: false, error: (err as Error).message, moves: [], initialState: '', finalSolved: false, finalConstraintMet: false, frames: analyses.length, trackedFrames: 0, ms: performance.now() - t0 })
  }
}
