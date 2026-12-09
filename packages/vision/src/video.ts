import { SOLVED, applyMove, moveKind, seededRandom, type CubeState, type Move } from '@pivot/cube-engine'
import type { RGBAImage } from './image.ts'
import { matMul, rotX, rotY, rotZ, type Mat3 } from './math.ts'
import { renderCube, type RenderOptions } from './render.ts'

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
  /** true state at frame i (pre-move state while a move is in progress) */
  stateAt(i: number): CubeState
  inMotion(i: number): boolean
}

export function syntheticVideo(initial: CubeState, moves: readonly Move[], cfg: Partial<SyntheticVideoConfig> = {}): SyntheticVideo {
  const c = { ...DEFAULT_VIDEO, ...cfg }
  const rand = seededRandom(c.seed)
  const truth: TimedTruth[] = []
  let t = 400
  for (const m of moves) {
    if (rand() < c.pauseProb) t += c.pauseMs * (0.5 + rand())
    const dur = moveKind(m.family) === 'rotation' ? c.rotationMs : c.turnMs * (Math.abs(m.amount) === 2 ? 1.6 : 1)
    truth.push({ move: m, t, duration: dur })
    t += Math.max(dur, (1000 / c.tps) * (0.6 + 0.8 * rand()))
  }
  const end = t + 400
  const frameCount = Math.ceil((end / 1000) * c.fps)
  const states: CubeState[] = [initial]
  for (const e of truth) states.push(applyMove(states.at(-1)!, e.move))
  const phases = [rand() * 6.28, rand() * 6.28, rand() * 6.28]
  const frameTime = (i: number) => (i * 1000) / c.fps
  // the move active at time t, and how many are complete
  const at = (time: number) => {
    let done = 0
    while (done < truth.length && truth[done]!.t + truth[done]!.duration <= time) done++
    const e = truth[done]
    const active = e && e.t <= time ? e : null
    return { done, active, progress: active ? (time - active.t) / active.duration : 0 }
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
    inMotion: (i) => at(frameTime(i)).active !== null,
    render: (i) => {
      const time = frameTime(i)
      const { done, active, progress } = at(time)
      const p = pose(time)
      // ease in/out like a real turn
      const eased = active ? 0.5 - 0.5 * Math.cos(Math.PI * Math.min(1, Math.max(0, progress))) : 0
      return renderCube(states[done]!, p, { width: c.width, height: c.height, seed: c.seed, noiseSeed: c.seed * 100003 + i, ...c.render }, active ? { move: active.move, progress: eased } : undefined).image
    },
  }
}

export { SOLVED }
