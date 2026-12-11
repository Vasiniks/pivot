/// <reference path="./types/cubejs.d.ts" />
import Cube from 'cubejs'
import { SOLVED, applyAlg, isSolved, parseAlg, statesEqual, toFaceletString, type CubeState, type Move } from '@pivot/cube-engine'

/*
 * Whole-cube solving (Kociemba's two-phase algorithm, via cubejs, MIT).
 * initTwoPhase() builds the lookup tables (~4-5 s): call it in a worker.
 * Solutions are at most ~22 moves; not optimal, but short enough to follow.
 */

let ready = false
export function initTwoPhase() {
  if (!ready) Cube.initSolver()
  ready = true
}
export const twoPhaseReady = () => ready

/** Moves that take `state` to solved. */
export function solveState(state: CubeState): Move[] {
  initTwoPhase()
  if (isSolved(state)) return []
  return parseAlg(Cube.fromString(toFaceletString(state)).solve())
}

/**
 * Moves that take the cube from `from` to `to`. With S taking solved to `to`
 * and M taking solved to `from`, the state solved·S⁻¹·M is solved exactly by
 * the moves A with from·A = to.
 */
export function pathBetween(from: CubeState, to: CubeState): Move[] {
  initTwoPhase()
  if (statesEqual(from, to)) return []
  const sInverse = Cube.fromString(toFaceletString(to)).solve() // S⁻¹
  const m = Cube.inverse(Cube.fromString(toFaceletString(from)).solve()) // M
  const x = new Cube().move(sInverse).move(m)
  return parseAlg(x.solve())
}

/** A scramble to a uniformly random state (as WCA scramblers do), and that state. */
export function randomStateScramble(): { alg: Move[]; state: CubeState } {
  initTwoPhase()
  const c = Cube.random()
  const alg = parseAlg(Cube.inverse(c.solve()))
  return { alg, state: applyAlg(SOLVED, alg) }
}
