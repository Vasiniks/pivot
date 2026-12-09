import {
  ORIENTATIONS,
  SOLVED,
  applyAlg,
  moveKind,
  randomMoveScramble,
  seededRandom,
  statesEqual,
  type CubeState,
  type Move,
  type MoveFamily,
} from '@pivot/cube-engine'

/*
 * Grip inference. The vision front end labels faces from the camera's point
 * of view, which need not match what the solver calls U and F (a steep camera
 * makes top and front look alike). Every whole-cube frame gives a physically
 * identical description of the solve; we pick the one whose moves look most
 * like real solving (U/R-heavy turns, y rather than z rotations). This only
 * changes notation, never the physical sequence.
 */

/** Typical CFOP move-family frequencies (rough; used only as a notation prior). */
const FAMILY_PRIOR: Partial<Record<MoveFamily, number>> = {
  U: 0.3, R: 0.27, L: 0.1, F: 0.08, D: 0.07, B: 0.02, M: 0.02, E: 0.002, S: 0.003,
  y: 0.05, x: 0.012, z: 0.004,
  Rw: 0.01, Lw: 0.004, Uw: 0.003, Dw: 0.002, Fw: 0.002, Bw: 0.001,
}

const PROBE = applyAlg(SOLVED, randomMoveScramble(30, seededRandom(4242)))
const FAMILIES = Object.keys(FAMILY_PRIOR) as MoveFamily[]
const AMOUNTS = [1, -1, 2, -2] as const

/** m expressed in a frame rotated by `rot` (as an alg): the c with rot · c = m · rot. */
export function conjugateMove(m: Move, rot: readonly Move[]): Move {
  if (!rot.length) return m
  const target = applyAlg(PROBE, [m, ...rot])
  const kind = moveKind(m.family)
  // prefer the same amount (keeps R2 vs R2' as written)
  const amounts = [m.amount, ...AMOUNTS.filter((a) => a !== m.amount)]
  for (const amount of amounts)
    for (const family of FAMILIES) {
      if (moveKind(family) !== kind) continue
      const c: Move = { family, amount }
      if (statesEqual(applyAlg(PROBE, [...rot, c]), target)) return c
    }
  throw new Error(`no conjugate for ${m.family}${m.amount}`)
}

export function gripScore(moves: readonly Move[]): number {
  let s = 0
  for (const m of moves) s += Math.log(FAMILY_PRIOR[m.family] ?? 0.001)
  return s
}

export interface Reframed<T extends { move: Move }> {
  events: T[]
  initialState: CubeState
  finalState: CubeState
  /** whole-cube rotation from the observation frame to the inferred grip */
  rotation: readonly Move[]
}

/** Re-express a decoded solve in the most plausible grip frame. */
export function inferGrip<T extends { move: Move }>(
  events: readonly T[],
  initialState: CubeState,
  finalState: CubeState,
): Reframed<T> {
  let best: Reframed<T> = { events: [...events], initialState, finalState, rotation: [] }
  let bestScore = gripScore(events.map((e) => e.move))
  for (const o of ORIENTATIONS) {
    if (!o.rotation.length) continue
    const moves = events.map((e) => conjugateMove(e.move, o.rotation))
    const sc = gripScore(moves)
    if (sc > bestScore + 1e-9) {
      bestScore = sc
      best = {
        events: events.map((e, i) => ({ ...e, move: moves[i]! })),
        initialState: applyAlg(initialState, o.rotation),
        finalState: applyAlg(finalState, o.rotation),
        rotation: o.rotation,
      }
    }
  }
  return best
}
