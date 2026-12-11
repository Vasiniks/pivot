import { describe, expect, it } from 'vitest'
import { SOLVED, applyAlg, isSolved, statesEqual, toFaceletString } from '@pivot/cube-engine'
import Cube from 'cubejs'
import { initTwoPhase, pathBetween, randomStateScramble, solveState } from '../src/twophase.ts'

describe('two-phase solver', () => {
  it('uses the same facelet layout as the engine', () => {
    const alg = "R U2 F' L D B2"
    expect(new Cube().move(alg).asString()).toBe(toFaceletString(applyAlg(SOLVED, alg)))
  })

  it('solves states and finds paths between states', { timeout: 60_000 }, () => {
    initTwoPhase()
    const a = applyAlg(SOLVED, "R U R' U' F2 D L' B")
    expect(isSolved(applyAlg(a, solveState(a)))).toBe(true)
    const b = applyAlg(SOLVED, "L2 D' F R2 U B' R D2")
    const p = pathBetween(a, b)
    expect(statesEqual(applyAlg(a, p), b)).toBe(true)
    expect(p.length).toBeLessThanOrEqual(24)
    expect(pathBetween(b, b)).toEqual([])
  })

  it('makes random-state scrambles', { timeout: 60_000 }, () => {
    const { alg, state } = randomStateScramble()
    expect(alg.length).toBeGreaterThan(10)
    expect(statesEqual(applyAlg(SOLVED, alg), state)).toBe(true)
  })
})
