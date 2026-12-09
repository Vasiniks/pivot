import {
  applyMove,
  fromFaceletString,
  isSolved,
  orientationOf,
  type CubeState,
  type Orientation,
} from '@pivot/cube-engine'
import type { MoveEvent, SessionTime, SolveSession } from './types.ts'

export interface ReconstructedStep {
  readonly index: number
  readonly event: MoveEvent
  readonly before: CubeState
  readonly after: CubeState
  readonly orientationBefore: Orientation
  readonly orientationAfter: Orientation
}

export interface Reconstruction {
  readonly initial: CubeState
  readonly steps: readonly ReconstructedStep[]
  readonly final: CubeState
  /** Index of the first step after which the cube is solved (any orientation), or null. */
  readonly solvedAtStep: number | null
  /** True when the initial state is already solved. */
  readonly startsSolved: boolean
}

/**
 * Derive every intermediate cube state from an initial state and an event
 * stream. Pure and deterministic: correcting the events and calling this again
 * recomputes everything downstream.
 */
export function reconstruct(initial: CubeState | string, events: readonly MoveEvent[]): Reconstruction {
  const start = typeof initial === 'string' ? fromFaceletString(initial) : initial
  const steps: ReconstructedStep[] = []
  let state = start
  let solvedAtStep: number | null = null
  events.forEach((event, index) => {
    const after = applyMove(state, event.move)
    steps.push({
      index,
      event,
      before: state,
      after,
      orientationBefore: orientationOf(state),
      orientationAfter: orientationOf(after),
    })
    if (solvedAtStep === null && event.type === 'turn' && isSolved(after)) solvedAtStep = index
    state = after
  })
  return { initial: start, steps, final: state, solvedAtStep, startsSolved: isSolved(start) }
}

export const reconstructSession = (s: SolveSession) => reconstruct(s.initialState, s.events)

/**
 * Index of the last event that has started at or before `t`, or -1 if none.
 * Events must be sorted by `t` (see `sortEvents`).
 */
export function eventIndexAt(events: readonly { readonly t: SessionTime }[], t: SessionTime): number {
  let lo = 0
  let hi = events.length - 1
  let ans = -1
  while (lo <= hi) {
    const mid = (lo + hi) >> 1
    if (events[mid]!.t <= t) {
      ans = mid
      lo = mid + 1
    } else hi = mid - 1
  }
  return ans
}

/** Cube state at a session time: initial state plus every event started by `t`. */
export function stateAt(rec: Reconstruction, t: SessionTime): CubeState {
  const i = eventIndexAt(rec.steps.map((s) => s.event), t)
  return i < 0 ? rec.initial : rec.steps[i]!.after
}
