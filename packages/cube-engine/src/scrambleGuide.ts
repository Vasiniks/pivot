import { applyMove, statesEqual, type CubeState } from './cube.ts'
import type { Amount, Move } from './notation.ts'

/*
 * Guided scrambling on a physical cube that reports its turns (a smart cube).
 *
 * The guide keeps the plan still to turn. A turn that matches the next step
 * ticks it off; half of a double turn (R or R' for R2) leaves the other half;
 * a turn of the right face the wrong way changes what remains of that step; a
 * turn of any other face is a mistake whose undo is put first, marked as a fix.
 * When fixes pile up, or the cube's state stops matching the plan, the guide
 * is `lost` and a fresh path must be found from the actual state (two-phase
 * solver); `replan` installs it.
 */

export interface GuideStep {
  move: Move
  /** a correction for a wrong turn, not part of the scramble */
  fix: boolean
  /** the other half of a double turn already started */
  partial?: boolean
}

export interface ScrambleGuide {
  target: CubeState
  /** the moves being followed: the scramble, or the path found after a reroute */
  script: Move[]
  plan: GuideStep[]
  /** scramble steps completed (fixes not counted) */
  done: number
  /** number of steps in the original scramble or path */
  total: number
  /** wrong turns made so far */
  mistakes: number
  /** the plan can no longer be trusted: find a new path from the cube's state */
  lost: boolean
}

const MAX_FIXES = 4

const norm = (a: number): 0 | 1 | 2 | 3 => (((a % 4) + 4) % 4) as 0 | 1 | 2 | 3
const toAmount = (q: 1 | 2 | 3): Amount => (q === 3 ? -1 : q === 2 ? 2 : 1)

export function startGuide(scramble: readonly Move[], target: CubeState): ScrambleGuide {
  return { target, script: [...scramble], plan: scramble.map((move) => ({ move, fix: false })), done: 0, total: scramble.length, mistakes: 0, lost: false }
}

/** A fresh path from the cube's current state to the target. */
export function replan(g: ScrambleGuide, path: readonly Move[]): ScrambleGuide {
  return { ...g, script: [...path], plan: path.map((move) => ({ move, fix: false })), done: 0, total: path.length, lost: false }
}

export const guideComplete = (g: ScrambleGuide, state: CubeState) => g.plan.length === 0 && statesEqual(state, g.target)

/** Advance the guide by a turn the cube reported; `after` is the cube's state after it. */
export function stepGuide(g: ScrambleGuide, move: Move, after: CubeState): ScrambleGuide {
  if (g.lost) return g
  const plan = g.plan.slice()
  let { done, mistakes } = g
  const next = plan[0]
  if (next && next.move.family === move.family) {
    const want = norm(next.move.amount), did = norm(move.amount)
    const left = norm(want - did)
    // turning part of a double turn either way is progress; anything else on this face is a mistake
    const progress = want === 2 && did !== 2 && left !== 0
    if (left === 0) {
      plan.shift()
      if (!next.fix) done++
    } else {
      plan[0] = { move: { family: move.family, amount: toAmount(left) }, fix: next.fix || !progress, partial: progress || undefined }
      if (!progress) mistakes++
    }
  } else {
    // wrong face: undo it first (merging with an undo already planned for that face)
    mistakes++
    plan.unshift({ move: { family: move.family, amount: toAmount(norm(-move.amount) as 1 | 2 | 3) }, fix: true })
  }
  const fixes = plan.filter((s) => s.fix).length
  let out: ScrambleGuide = { ...g, plan, done, mistakes }
  // the plan must still lead to the target from where the cube actually is
  if (fixes > MAX_FIXES || !leadsTo(after, plan, g.target)) out = { ...out, lost: true }
  return out
}

function leadsTo(state: CubeState, plan: readonly GuideStep[], target: CubeState): boolean {
  let s = state
  for (const step of plan) s = applyMove(s, step.move)
  return statesEqual(s, target)
}
