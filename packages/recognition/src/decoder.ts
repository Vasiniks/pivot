import {
  ORIENTATIONS,
  SOLVED,
  applyAlg,
  invertMove,
  isSolved,
  movePermutation,
  moveKind,
  statesEqual,
  type CubeState,
  type Move,
  type MoveKind,
  type Permutation,
} from '@pivot/cube-engine'
import { NUM_COLORS, type FrameObservation } from './types.ts'

/*
 * Multi-hypothesis move decoder.
 *
 * Hidden state: the full cube state in the view frame (54 stickers, so it
 * includes orientation). Each frame, every surviving hypothesis may stay or
 * take one move; each resulting state is scored by how well it explains the
 * frame's sticker observations. A beam of the best distinct states is kept.
 * A move is only "believed" if later frames keep supporting the state it
 * leads to: wrong hypotheses lose score frame after frame and fall out of the
 * beam. This is the cross-frame verification; nothing is decided from a
 * single frame.
 *
 * Priors: a known start (scramble) in any of 24 held orientations, and
 * optionally a known end (solved). Decoding can also run backwards from the
 * end state when the start is unknown.
 */

export const FACE_TURNS: Move[] = (['U', 'D', 'R', 'L', 'F', 'B'] as const).flatMap((family) =>
  ([1, -1, 2] as const).map((amount) => ({ family, amount })),
)
export const SLICE_TURNS: Move[] = (['M', 'E', 'S'] as const).flatMap((family) =>
  ([1, -1, 2] as const).map((amount) => ({ family, amount })),
)
export const WIDE_TURNS: Move[] = (['Uw', 'Dw', 'Rw', 'Lw', 'Fw', 'Bw'] as const).flatMap((family) =>
  ([1, -1, 2] as const).map((amount) => ({ family, amount })),
)
export const ROTATIONS: Move[] = (['x', 'y', 'z'] as const).flatMap((family) =>
  ([1, -1, 2] as const).map((amount) => ({ family, amount })),
)
export const DEFAULT_MOVES: Move[] = [...FACE_TURNS, ...ROTATIONS, ...SLICE_TURNS.filter((m) => m.family === 'M')]

export interface DecodeOptions {
  /** Known start state (e.g. scramble applied to solved). Tried in all 24 orientations. */
  initial: CubeState
  /** Known end state. 'solved' accepts any orientation. */
  final?: CubeState | 'solved' | null
  moves?: readonly Move[]
  beamWidth?: number
  /** Negative log prior per move, by kind. Higher = moves must be better supported. */
  movePenalty?: Partial<Record<MoveKind, number>>
  /** Probability that an observed sticker is wrong for reasons the colour model can't see (hands, glare). */
  outlier?: number
  /** Minimum time between two moves of the same hypothesis (ms). */
  minGapMs?: number
  /** Window for matching events when estimating confidence (ms). */
  confidenceWindowMs?: number
  /** How far back to look for whole-cube motion evidence when scoring a rotation (ms). */
  motionWindowMs?: number
  /**
   * Same-layer moves separated by at most this gap (ms) are one continuous
   * movement and are merged (a half turn passes through the quarter-turn
   * position, which can look like two quarter turns). false disables.
   */
  mergeGapMs?: number | false
}

export interface DecodedEvent {
  move: Move
  /** Index of the first frame explained by the post-move state. */
  frame: number
  /** Estimated start of the physical movement (ms): first unreliable frame after the last clear pre-move frame. */
  t: number
  /** Estimated movement duration (ms). */
  duration: number
  /**
   * Model-estimated probability that this move is right, from the score
   * margin to the best surviving alternative without it. An estimate, not a
   * measurement.
   */
  confidence: number
}

export interface DecodeResult {
  events: DecodedEvent[]
  /** The start state in the orientation the decoder found it was held. */
  initialState: CubeState
  finalState: CubeState
  logScore: number
  /** False if no hypothesis satisfied the `final` constraint (result is then unconstrained). */
  finalConstraintMet: boolean
  /** Score gap between the best and second-best final hypotheses. */
  margin: number
}

interface Node {
  move: Move
  frame: number
  prev: Node | null
}

interface Hyp {
  root: Uint8Array
  state: Uint8Array
  score: number
  node: Node | null
  lastMoveT: number
}

function hashState(s: Uint8Array): number {
  let h1 = 0x811c9dc5
  let h2 = 0x01000193
  for (let i = 0; i < 54; i++) {
    h1 = Math.imul(h1 ^ s[i]!, 0x01000193)
    h2 = Math.imul(h2 ^ (s[i]! + i * 7), 0x5bd1e995)
  }
  return (h1 >>> 0) * 0x200000 + ((h2 >>> 0) & 0x1fffff)
}

function permute(s: Uint8Array, p: Permutation): Uint8Array {
  const out = new Uint8Array(54)
  for (let i = 0; i < 54; i++) out[i] = s[p[i]!]!
  return out
}

const DEFAULT_PENALTY: Record<MoveKind, number> = { face: 6, rotation: 7, slice: 8, wide: 8 }

/** Run the decoder forward over the observations. */
export function decode(obs: readonly FrameObservation[], opts: DecodeOptions): DecodeResult {
  const r = decodeCore(obs, opts)
  return { ...r, events: mergeContinuous(r.events, opts.mergeGapMs ?? 100) }
}

/**
 * Merge consecutive same-family events that form one continuous movement.
 * Amounts add (R' R' = R2'); a net zero removes both.
 */
export function mergeContinuous(events: readonly DecodedEvent[], gapMs: number | false): DecodedEvent[] {
  if (gapMs === false) return [...events]
  const out: DecodedEvent[] = []
  for (const e of events) {
    const p = out.at(-1)
    if (p && p.move.family === e.move.family && e.t - (p.t + p.duration) <= gapMs) {
      const sum = p.move.amount + e.move.amount
      const q = ((sum % 4) + 4) % 4
      out.pop()
      if (q === 0) continue
      const amount = (q === 2 ? (Math.abs(sum) === 2 ? sum : 2) : q === 1 ? 1 : -1) as Move['amount']
      out.push({
        move: { ...e.move, amount },
        frame: e.frame,
        t: p.t,
        duration: e.t + e.duration - p.t,
        confidence: Math.min(p.confidence, e.confidence),
      })
      continue
    }
    out.push({ ...e })
  }
  return out
}

function decodeCore(obs: readonly FrameObservation[], opts: DecodeOptions): DecodeResult {
  const moves = opts.moves ?? DEFAULT_MOVES
  const perms = moves.map((m) => movePermutation(m))
  const penalty = { ...DEFAULT_PENALTY, ...opts.movePenalty }
  const pens = moves.map((m) => penalty[moveKind(m.family)])
  const beamWidth = opts.beamWidth ?? 256
  const eps = opts.outlier ?? 0.08
  const minGap = opts.minGapMs ?? 45
  const motionWindow = opts.motionWindowMs ?? 250
  const isRot = moves.map((m) => moveKind(m.family) === 'rotation')
  // log-odds of whole-cube motion evidence in the window before each frame
  const motionLogOdds = obs.map((o, f) => {
    let p: number | null = null
    for (let g = f; g >= 0 && Math.abs(o.t - obs[g]!.t) <= motionWindow; g--) {
      const r = obs[g]!.rotationMotion
      if (r != null) p = Math.max(p ?? 0, r)
    }
    if (p == null) return 0
    const q = Math.min(0.98, Math.max(0.02, p))
    return Math.log(q / (1 - q))
  })

  // start: the known state held in any orientation
  let beam: Hyp[] = []
  const seen = new Set<number>()
  for (const o of ORIENTATIONS) {
    const s = Uint8Array.from(applyAlg(opts.initial, o.rotation))
    const k = hashState(s)
    if (seen.has(k)) continue
    seen.add(k)
    beam.push({ root: s, state: s, score: 0, node: null, lastMoveT: -Infinity })
  }

  const logE = new Float32Array(54 * NUM_COLORS)
  for (let f = 0; f < obs.length; f++) {
    const o = obs[f]!
    // per-frame emission table: log P(observation | sticker colour c)
    const n = o.facelets.length
    const w = Math.max(0, Math.min(1, o.quality))
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < NUM_COLORS; c++) {
        logE[i * NUM_COLORS + c] = w * Math.log((1 - eps) * o.probs[i * NUM_COLORS + c]! + eps / NUM_COLORS)
      }
    }
    const emit = (s: Uint8Array) => {
      let sum = 0
      for (let i = 0; i < n; i++) sum += logE[i * NUM_COLORS + s[o.facelets[i]!]!]!
      return sum
    }

    const next = new Map<number, Hyp>()
    const offer = (h: Hyp) => {
      const k = hashState(h.state)
      const cur = next.get(k)
      if (!cur || cur.score < h.score) next.set(k, h)
    }
    for (const h of beam) {
      offer(h)
      if (f === 0 || Math.abs(o.t - h.lastMoveT) < minGap) continue
      const ml = motionLogOdds[f]!
      for (let mi = 0; mi < moves.length; mi++) {
        // rotations are supported by recent whole-cube motion; layer turns are
        // made less likely while the whole cube is visibly rotating
        const motion = isRot[mi] ? ml : -Math.max(0, ml) * 0.5
        offer({
          root: h.root,
          state: permute(h.state, perms[mi]!),
          score: h.score - pens[mi]! + motion,
          node: { move: moves[mi]!, frame: f, prev: h.node },
          lastMoveT: o.t,
        })
      }
    }
    const scored = [...next.values()]
    for (const h of scored) h.score += emit(h.state)
    scored.sort((a, b) => b.score - a.score)
    beam = scored.slice(0, beamWidth)
  }

  let finalBeam = beam
  let finalConstraintMet = true
  if (opts.final) {
    const target = opts.final
    const ok = beam.filter((h) => (target === 'solved' ? isSolved(h.state) : statesEqual(h.state, target)))
    if (ok.length) finalBeam = ok
    else finalConstraintMet = false
  }
  const best = finalBeam[0]!
  const events = historyOf(best.node, obs)
  const windowMs = opts.confidenceWindowMs ?? 150
  const alts = finalBeam.slice(1).map((h) => ({ score: h.score, events: historyOf(h.node, obs) }))
  for (const e of events) {
    let altScore = -Infinity
    for (const a of alts) {
      const has = a.events.some(
        (x) => x.move.family === e.move.family && x.move.amount === e.move.amount && Math.abs(x.t - e.t) <= windowMs,
      )
      if (!has && a.score > altScore) altScore = a.score
    }
    const margin = best.score - altScore
    e.confidence = Number.isFinite(margin) ? 1 / (1 + Math.exp(-margin)) : 1
  }
  return {
    events,
    initialState: best.root,
    finalState: best.state,
    logScore: best.score,
    finalConstraintMet,
    margin: finalBeam[1] ? best.score - finalBeam[1].score : Infinity,
  }
}

function historyOf(node: Node | null, obs: readonly FrameObservation[]): DecodedEvent[] {
  const out: DecodedEvent[] = []
  for (let n = node; n; n = n.prev) out.push({ move: n.move, frame: n.frame, t: obs[n.frame]!.t, duration: 0, confidence: 1 })
  out.reverse()
  retime(out, obs)
  return out
}

/**
 * Move timing: the decoder switches state at the first frame that the new
 * state explains, which is near the end of the movement. The movement starts
 * just after the last clear (high-quality) frame before that.
 */
export function retime(events: DecodedEvent[], obs: readonly FrameObservation[], clear = 0.8) {
  for (let k = 0; k < events.length; k++) {
    const e = events[k]!
    const lo = k > 0 ? events[k - 1]!.frame : 0
    let start = e.frame
    for (let g = e.frame - 1; g >= lo; g--) {
      if (obs[g]!.quality >= clear) break
      start = g
    }
    // start is the first unclear frame; the movement began between it and the frame before
    const t1 = obs[start]!.t
    const t0 = start > 0 ? obs[start - 1]!.t : t1
    e.t = start < e.frame ? (t0 + t1) / 2 : obs[e.frame]!.t
    e.duration = Math.max(0, obs[e.frame]!.t - e.t)
  }
}

/**
 * Decode backwards from a known end state (e.g. a solve video that ends
 * solved, with an unknown scramble). Returns events in forward time.
 */
export function decodeBackward(
  obs: readonly FrameObservation[],
  opts: Omit<DecodeOptions, 'initial' | 'final'> & { final?: CubeState; initial?: CubeState | 'solved' | null },
): DecodeResult {
  const rev = [...obs].reverse()
  // reversed time: a forward move m at frame f appears as m⁻¹ between rev frames
  const r = decodeCore(rev, {
    ...opts,
    initial: opts.final ?? SOLVED,
    final: opts.initial ?? null,
  })
  const n = obs.length
  const events = r.events
    .map((e) => {
      // the post-move state in reversed time is the pre-move state in forward
      // time; the forward move happens at the frame after it.
      const forwardFrame = n - e.frame
      return { move: invertMove(e.move), frame: Math.min(n - 1, forwardFrame), t: 0, duration: 0, confidence: e.confidence }
    })
    .reverse()
  retime(events, obs)
  return { ...r, events: mergeContinuous(events, opts.mergeGapMs ?? 100), initialState: r.finalState, finalState: r.initialState }
}
