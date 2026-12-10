import { SOLVED, applyMove, moveKind, seededRandom, type CubeState, type Move } from '@pivot/cube-engine'
import type { RGBAImage } from './image.ts'
import { matMul, rotX, rotY, rotZ, type Mat3 } from './math.ts'
import { addNoise, renderCube, type MoveAnimation, type RenderOptions } from './render.ts'
import { createImage } from './image.ts'

/*
 * Synthetic solve videos with exact ground truth: a held cube with smooth
 * hand wobble and drift, layer turns rendered part-way through, whole-cube
 * rotations animated, pauses. Frames are rendered lazily.
 */

export interface SyntheticVideoConfig {
  width: number
  height: number
  fps: number
  tps: number
  turnMs: number
  rotationMs: number
  pauseProb: number
  pauseMs: number
  /** base viewing angles (radians): pitch down onto U, yaw toward the R face */
  pitch: number
  yaw: number
  /** wobble amplitude (radians) */
  wobble: number
  /** cube distance in cubie units (cube is 3 units wide) */
  distance: number
  /**
   * Corner cutting: a layer turn may start once this fraction of the previous
   * turn is done (1 = strictly sequential). Fast solvers overlap turns.
   */
  overlapAt: number
  /** exposure as a fraction of the frame interval; >0 renders motion blur */
  shutter: number
  /** sub-frames averaged per frame when shutter > 0 */
  blurSamples: number
  render: Partial<RenderOptions>
  seed: number
}

export const DEFAULT_VIDEO: SyntheticVideoConfig = {
  width: 480,
  height: 360,
  fps: 30,
  tps: 4,
  turnMs: 120,
  rotationMs: 260,
  pauseProb: 0.08,
  pauseMs: 600,
  pitch: 0.45,
  yaw: -0.55,
  wobble: 0.06,
  distance: 12,
  overlapAt: 1,
  shutter: 0,
  blurSamples: 6,
  render: {},
  seed: 1,
}

export interface TimedTruth {
  move: Move
  t: number
  duration: number
}

export interface SyntheticVideo {
  config: SyntheticVideoConfig
  frameCount: number
  frameTime(i: number): number
  render(i: number): RGBAImage
  truth: TimedTruth[]
  /** true state at frame i (state before any move still in progress) */
  stateAt(i: number): CubeState
  inMotion(i: number): boolean
  /** true cube pose at frame i: body axes in camera space (columns) and centre */
  poseAt(i: number): { R: Mat3; T: [number, number, number] }
}

export function syntheticVideo(initial: CubeState, moves: readonly Move[], cfg: Partial<SyntheticVideoConfig> = {}): SyntheticVideo {
  const c = { ...DEFAULT_VIDEO, ...cfg }
  const rand = seededRandom(c.seed)
  const truth: TimedTruth[] = []
  let t = 400
  for (const m of moves) {
    const prev = truth.at(-1)
    if (rand() < c.pauseProb) t += c.pauseMs * (0.5 + rand())
    const rot = moveKind(m.family) === 'rotation'
    const dur = rot ? c.rotationMs : c.turnMs * (Math.abs(m.amount) === 2 ? 1.6 : 1)
    // corner cutting only between layer turns
    if (prev && !rot && moveKind(prev.move.family) !== 'rotation' && c.overlapAt < 1)
      t = Math.min(t, prev.t + prev.duration * c.overlapAt)
    if (prev) t = Math.max(t, prev.t + (rot || moveKind(prev.move.family) === 'rotation' ? prev.duration : prev.duration * Math.min(1, c.overlapAt)))
    truth.push({ move: m, t, duration: dur })
    t += Math.max(dur * Math.min(1, c.overlapAt), (1000 / c.tps) * (0.6 + 0.8 * rand()))
  }
  const last = truth.at(-1)
  const end = Math.max(t, last ? last.t + last.duration : 0) + 400
  const frameCount = Math.ceil((end / 1000) * c.fps)
  const states: CubeState[] = [initial]
  for (const e of truth) states.push(applyMove(states.at(-1)!, e.move))
  const phases = [rand() * 6.28, rand() * 6.28, rand() * 6.28]
  const frameTime = (i: number) => (i * 1000) / c.fps
  // moves in progress at time t (several when turns overlap), and how many
  // are complete before the first of them
  const at = (time: number) => {
    let done = 0
    while (done < truth.length && truth[done]!.t + truth[done]!.duration <= time) done++
    const active: { move: Move; progress: number }[] = []
    for (let k = done; k < truth.length && truth[k]!.t <= time; k++) {
      const e = truth[k]!
      const p = Math.min(1, Math.max(0, (time - e.t) / e.duration))
      // ease in/out like a real turn
      active.push({ move: e.move, progress: 0.5 - 0.5 * Math.cos(Math.PI * p) })
    }
    return { done, active }
  }
  const pose = (time: number): { R: Mat3; T: [number, number, number] } => {
    const s = time / 1000
    const w = c.wobble
    const R = matMul(
      rotZ(w * 0.5 * Math.sin(1.3 * s + phases[0]!)),
      matMul(rotX(c.pitch + w * Math.sin(0.9 * s + phases[1]!)), rotY(c.yaw + w * 1.5 * Math.sin(0.7 * s + phases[2]!))),
    )
    return { R, T: [0.4 * Math.sin(0.5 * s), -0.2 + 0.25 * Math.sin(0.8 * s + 1), -c.distance] }
  }
  return {
    config: c,
    frameCount,
    frameTime,
    truth,
    stateAt: (i) => states[at(frameTime(i)).done]!,
    inMotion: (i) => at(frameTime(i)).active.length > 0,
    poseAt: (i) => pose(frameTime(i)),
    render: (i) => {
      const time = frameTime(i)
      const opts = { width: c.width, height: c.height, seed: c.seed, noiseSeed: c.seed * 100003 + i, ...c.render }
      const one = (tm: number, noise?: number) => {
        const { done, active } = at(tm)
        return renderCube(states[done]!, pose(tm), noise === undefined ? opts : { ...opts, noise }, active as MoveAnimation[]).image
      }
      if (c.shutter <= 0 || c.blurSamples < 2) return one(time)
      // motion blur: average sub-frames across the exposure, then add noise once
      const exposure = (1000 / c.fps) * c.shutter
      const acc = new Float32Array(c.width * c.height * 4)
      for (let k = 0; k < c.blurSamples; k++) {
        const img = one(time - exposure / 2 + (exposure * (k + 0.5)) / c.blurSamples, 0)
        for (let q = 0; q < acc.length; q++) acc[q]! += img.data[q]!
      }
      const out = createImage(c.width, c.height)
      for (let q = 0; q < acc.length; q++) out.data[q] = acc[q]! / c.blurSamples
      addNoise(out, c.render.noise ?? 6, opts.noiseSeed)
      return out
    },
  }
}

export { SOLVED }
