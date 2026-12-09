import { ORIENTATIONS, SOLVED, applyAlg, applyMove, familyAxis, moveKind, statesEqual, type CubeState, type Move } from '@pivot/cube-engine'
import { conjugateMove } from './grip.ts'

/*
 * Recognition accuracy metrics (the ones the spec asks for): sequence-level
 * accuracy, missed and inserted (duplicated/false) moves, substitutions,
 * timestamp error, and per-frame state agreement.
 */

export interface TimedMove {
  move: Move
  t: number
}

export interface AccuracyReport {
  truthMoves: number
  decodedMoves: number
  correct: number
  substituted: number
  missed: number
  inserted: number
  /** Decoded sequence equals truth exactly (same moves, same order). */
  sequenceExact: boolean
  /** (correct) / max(truth, decoded) */
  moveAccuracy: number
  /** Mean |t_decoded − t_truth| over correctly matched moves (ms). */
  meanTimeErrorMs: number | null
  /** Fraction of frames whose decoded state equals the true state. */
  stateAgreement: number | null
  finalStateCorrect: boolean | null
}

const sameMove = (a: Move, b: Move) => a.family === b.family && (a.amount === b.amount || (Math.abs(a.amount) === 2 && Math.abs(b.amount) === 2))

/** Edit-distance alignment between truth and decoded moves (order only, then times). */
export function compareMoves(truth: readonly TimedMove[], decoded: readonly TimedMove[]): AccuracyReport {
  const n = truth.length
  const m = decoded.length
  const d: number[][] = Array.from({ length: n + 1 }, (_, i) => Array.from({ length: m + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0)))
  for (let i = 1; i <= n; i++)
    for (let j = 1; j <= m; j++)
      d[i]![j] = Math.min(
        d[i - 1]![j]! + 1,
        d[i]![j - 1]! + 1,
        d[i - 1]![j - 1]! + (sameMove(truth[i - 1]!.move, decoded[j - 1]!.move) ? 0 : 1),
      )
  let i = n
  let j = m
  let correct = 0
  let substituted = 0
  let missed = 0
  let inserted = 0
  const dts: number[] = []
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && d[i]![j] === d[i - 1]![j - 1]! + (sameMove(truth[i - 1]!.move, decoded[j - 1]!.move) ? 0 : 1)) {
      if (sameMove(truth[i - 1]!.move, decoded[j - 1]!.move)) {
        correct++
        dts.push(Math.abs(truth[i - 1]!.t - decoded[j - 1]!.t))
      } else substituted++
      i--
      j--
    } else if (i > 0 && d[i]![j] === d[i - 1]![j]! + 1) {
      missed++
      i--
    } else {
      inserted++
      j--
    }
  }
  return {
    truthMoves: n,
    decodedMoves: m,
    correct,
    substituted,
    missed,
    inserted,
    sequenceExact: correct === n && m === n,
    moveAccuracy: Math.max(n, m) ? correct / Math.max(n, m) : 1,
    meanTimeErrorMs: dts.length ? dts.reduce((a, b) => a + b, 0) / dts.length : null,
    stateAgreement: null,
    finalStateCorrect: null,
  }
}

/** Fraction of frames at which replaying `decoded` from `initial` gives the true state. */
export function stateAgreement(
  initial: CubeState,
  decoded: readonly { move: Move; frame: number }[],
  trueStates: readonly CubeState[],
  /** Frames to skip (mid-move frames, where the true state is in between). */
  skip?: readonly boolean[],
  initialCandidates?: readonly CubeState[],
): number {
  // the decoder may start from any orientation of `initial`; pick the one matching frame 0 truth
  let s = initialCandidates?.find((c) => statesEqual(c, trueStates[0]!)) ?? initial
  let k = 0
  let agree = 0
  let counted = 0
  for (let f = 0; f < trueStates.length; f++) {
    while (k < decoded.length && decoded[k]!.frame <= f) s = applyMove(s, decoded[k++]!.move)
    if (skip?.[f]) continue
    counted++
    if (statesEqual(s, trueStates[f]!)) agree++
  }
  return counted ? agree / counted : 1
}

// ── canonical comparison ────────────────────────────────────────────────
// A face turn written after a whole-cube rotation is the same physical action
// as a differently-lettered turn before it, and adjacent turns on the same
// axis commute. The canonical form rewrites every layer turn into the
// starting frame, drops rotations (counted separately) and sorts runs of
// consecutive same-axis turns, so only genuinely different physical actions
// count as errors.

const PROBE_STATE = applyAlg(SOLVED, "R U2 F' L D B2 R' U F2 D' L2 B U' R2 F D2 L' B'")

function toStartFrame(m: Move, rotationsSoFar: readonly Move[]): Move {
  if (!rotationsSoFar.length) return m
  // find m0 with: rotations then m  ==  m0 then rotations
  const target = applyAlg(PROBE_STATE, [...rotationsSoFar, m])
  for (const family of CANDIDATE_FAMILIES) {
    const c: Move = { family, amount: m.amount }
    if (statesEqual(applyAlg(PROBE_STATE, [c, ...rotationsSoFar]), target)) return c
  }
  return m
}
const CANDIDATE_FAMILIES = ['U', 'D', 'R', 'L', 'F', 'B', 'M', 'E', 'S', 'Uw', 'Dw', 'Rw', 'Lw', 'Fw', 'Bw'] as const

export function canonicalize<T extends TimedMove>(moves: readonly T[]): { turns: T[]; rotations: number } {
  const rots: Move[] = []
  const turns: T[] = []
  for (const e of moves) {
    if (moveKind(e.move.family) === 'rotation') rots.push(e.move)
    else turns.push({ ...e, move: toStartFrame(e.move, rots) })
  }
  // sort runs of consecutive same-axis turns (they commute)
  const axis = (m: Move) => familyAxis(m.family).axis
  for (let i = 0; i < turns.length; ) {
    let j = i + 1
    while (j < turns.length && axis(turns[j]!.move) === axis(turns[i]!.move)) j++
    const run = turns.slice(i, j).sort((a, b) => (a.move.family < b.move.family ? -1 : a.move.family > b.move.family ? 1 : 0))
    turns.splice(i, j - i, ...run)
    i = j
  }
  return { turns, rotations: rots.length }
}

/** Accuracy on physical layer turns (canonical form), plus rotation counts. */
export function compareCanonical(truth: readonly TimedMove[], decoded: readonly TimedMove[]) {
  const a = canonicalize(truth)
  const b = canonicalize(decoded)
  return { ...compareMoves(a.turns, b.turns), truthRotations: a.rotations, decodedRotations: b.rotations }
}

/**
 * Physical layer-turn accuracy allowing one global change of grip (notation
 * frame) for the whole decoded sequence. A uniform re-framing cannot hide
 * individual errors; it only removes the U/D, F/B naming ambiguity.
 * `gripMatched` says whether the decoder's own grip was already the best one.
 */
export function compareUpToGrip(truth: readonly TimedMove[], decoded: readonly TimedMove[]) {
  const direct = compareCanonical(truth, decoded)
  let best = direct
  for (const o of ORIENTATIONS) {
    if (!o.rotation.length) continue
    const re = decoded.map((e) => ({ ...e, move: conjugateMove(e.move, o.rotation) }))
    const c = compareCanonical(truth, re)
    if (c.moveAccuracy > best.moveAccuracy) best = c
  }
  return { ...best, gripMatched: best === direct || best.moveAccuracy === direct.moveAccuracy }
}
