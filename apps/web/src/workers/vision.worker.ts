/// <reference lib="webworker" />
import { SOLVED, applyAlg, formatMove, parseAlg, serializeState } from '@pivot/cube-engine'
import { CubeFinderRunner, CubeTracker, FINDER_SIZE, applyH, decodeVideo, type FinderBox, type FrameAnalysis } from '@pivot/vision'
import * as ort from 'onnxruntime-web/webgpu'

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
  /** where the learned cube finder sees the cube (null: nothing found, or finder not running) */
  box: FinderBox | null
  finder: FinderStatus
}

/** 'unavailable': no model file shipped, or it failed to load; the tracker runs without it */
export type FinderStatus = { state: 'loading' } | { state: 'unavailable' } | { state: 'ready'; backend: string; ms: number }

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

// learned cube finder (training/train_dfine.py -> export_onnx.py -> public/models)
let finderStatus: FinderStatus = { state: 'loading' }
let finder: CubeFinderRunner | null = null
let finderMs = 0
async function loadFinder() {
  const url = `${import.meta.env.BASE_URL}models/cube-finder.onnx`
  for (const backend of ['webgpu', 'wasm'] as const) {
    try {
      const session = await ort.InferenceSession.create(url, { executionProviders: [backend] })
      finder = new CubeFinderRunner(async (input) => {
        const t0 = performance.now()
        const out = await session.run({ images: new ort.Tensor('float32', input, [1, 3, FINDER_SIZE, FINDER_SIZE]) })
        const ms = performance.now() - t0
        finderMs = finderMs ? 0.8 * finderMs + 0.2 * ms : ms
        return { scores: out.scores!.data as Float32Array, boxes: out.boxes!.data as Float32Array }
      })
      finderStatus = { state: 'ready', backend, ms: 0 }
      return
    } catch (err) {
      console.warn(`[vision] cube finder: ${backend} failed`, err)
    }
  }
  finderStatus = { state: 'unavailable' }
}
const finderReady = loadFinder()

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
  return { quality: a.obs.quality, faces, stickers, roi: a.roi, tracked: a.obs.facelets.length > 0, box: null, finder: finderStatus }
}

// the client keeps at most one frame in flight, so async handling cannot reorder frames
self.onmessage = async (e: MessageEvent<VisionRequest>) => {
  const req = e.data
  const post = (m: FrameReply | DecodeReply) => (self as unknown as Worker).postMessage(m)
  if (req.kind === 'reset') {
    tracker = new CubeTracker()
    analyses = []
    finder?.reset()
    return
  }
  if (req.kind === 'frame') {
    const t0 = performance.now()
    const img = { width: req.width, height: req.height, data: new Uint8ClampedArray(req.pixels) }
    // the first frames wait for the model to load (or to fail), so every frame is treated alike
    await finderReady
    const prev = analyses.at(-1)
    const box = finder ? await finder.box(img, req.t, !prev || prev.obs.facelets.length === 0, prev?.roi ?? null) : null
    const a = tracker.process(img, req.t, { box })
    analyses.push(a)
    if (finderStatus.state === 'ready') finderStatus = { ...finderStatus, ms: finderMs }
    post({ kind: 'frame', id: req.id, t: req.t, ms: performance.now() - t0, ...overlay(a), box, finder: finderStatus })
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
