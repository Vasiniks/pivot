import {
  FACELETS,
  applyMove,
  moveGeometry,
  moveKind,
  seededRandom,
  type CubeState,
  type Move,
} from '@pivot/cube-engine'
import { NUM_COLORS, type FrameObservation } from './types.ts'

/*
 * Synthetic observation streams with exact ground truth. This simulates the
 * *output of the vision front end* (per-frame sticker colour likelihoods), so
 * the decoder can be measured under controlled frame rate, speed, occlusion,
 * misreads and mid-turn blur before real footage is involved. The rendered
 * video generator (pixels) feeds the front end; this feeds the decoder.
 */

export interface SimConfig {
  fps: number
  /** Mean layer turns per second during solving. */
  tps: number
  /** Duration of a quarter turn (ms); half turns take 1.6x. */
  turnMs: number
  /** Facelets the camera can see (view frame). Default: U, F and R faces. */
  visible?: readonly number[]
  /** Fraction of visible stickers hidden by hands in each frame. */
  occlusion: number
  /** Probability that a visible sticker is read confidently as a wrong colour. */
  misread: number
  /** Probability mass the colour model puts on its chosen colour. */
  readConfidence: number
  /** Quality reported for frames during a turn. */
  midTurnQuality: number
  /** Random jitter on frame timestamps (ms). */
  frameJitterMs: number
  /** Probability of a pause (hesitation) before a move, and its mean length. */
  pauseProb: number
  pauseMs: number
  /** Emit pose-tracker rotation-motion evidence (noisy). */
  poseEvidence: boolean
  seed: number
}

export const DEFAULT_SIM: SimConfig = {
  fps: 30,
  tps: 5,
  turnMs: 110,
  occlusion: 0.25,
  misread: 0.03,
  readConfidence: 0.85,
  midTurnQuality: 0.3,
  frameJitterMs: 3,
  pauseProb: 0.08,
  pauseMs: 600,
  poseEvidence: true,
  seed: 1,
}

export const FRONT_FACES_VISIBLE = FACELETS.filter((f) => f.face === 'U' || f.face === 'F' || f.face === 'R').map((f) => f.index)

export interface TruthEvent {
  move: Move
  /** Start of the physical movement. */
  t: number
  duration: number
}

export interface SimResult {
  obs: FrameObservation[]
  truth: TruthEvent[]
  /** True state at each frame. */
  states: CubeState[]
  /** Frame is inside a physical move (the true state is in between). */
  inMotion: boolean[]
}

export function simulate(initial: CubeState, moves: readonly Move[], cfg: Partial<SimConfig> = {}): SimResult {
  const c = { ...DEFAULT_SIM, ...cfg }
  const rand = seededRandom(c.seed)
  const visible = c.visible ?? FRONT_FACES_VISIBLE

  // timeline
  const truth: TruthEvent[] = []
  let t = 400
  const meanGap = Math.max(10, 1000 / c.tps - c.turnMs)
  for (const m of moves) {
    if (rand() < c.pauseProb) t += c.pauseMs * (0.5 + rand())
    t += -Math.log(1 - rand()) * meanGap
    const duration = c.turnMs * (Math.abs(m.amount) === 2 ? 1.6 : 1) * (moveKind(m.family) === 'rotation' ? 1.8 : 1)
    truth.push({ move: m, t, duration })
    t += duration
  }
  const end = t + 400

  const obs: FrameObservation[] = []
  const states: CubeState[] = []
  const inMotion: boolean[] = []
  let state = initial
  let k = 0 // next truth event to apply
  for (let ft = 0; ft <= end; ft += 1000 / c.fps) {
    const tf = ft + (rand() - 0.5) * 2 * c.frameJitterMs
    while (k < truth.length && truth[k]!.t + truth[k]!.duration <= tf) state = applyMove(state, truth[k++]!.move)
    const active = k < truth.length && truth[k]!.t <= tf ? truth[k]! : null
    const geom = active ? moveGeometry(active.move) : null
    const rotating = active && moveKind(active.move.family) === 'rotation'

    const facelets: number[] = []
    const probs: number[] = []
    for (const fi of visible) {
      if (rand() < c.occlusion) continue
      if (rotating) continue // whole cube in motion: nothing reliable
      if (geom && geom.inLayer(FACELETS[fi]!.position)) continue // the turning layer is misaligned
      let read = state[fi]!
      if (rand() < c.misread) read = (read + 1 + Math.floor(rand() * 5)) % NUM_COLORS
      facelets.push(fi)
      for (let col = 0; col < NUM_COLORS; col++) {
        probs.push(col === read ? c.readConfidence : (1 - c.readConfidence) / (NUM_COLORS - 1))
      }
    }
    obs.push({
      t: tf,
      facelets: Uint8Array.from(facelets),
      probs: Float32Array.from(probs),
      quality: active ? c.midTurnQuality : 1,
      ...(c.poseEvidence
        ? { rotationMotion: rotating ? 0.75 + 0.2 * rand() : 0.03 + 0.1 * rand() }
        : {}),
    })
    states.push(state)
    inMotion.push(active !== null)
  }
  return { obs, truth, states, inMotion }
}
