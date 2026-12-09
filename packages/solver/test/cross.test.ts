import { describe, expect, it } from 'vitest'
import {
  FACE_FAMILIES,
  SOLVED,
  applyAlg,
  randomMoveScramble,
  seededRandom,
  toCubies,
  type Color,
  type CubeState,
  type Move,
} from '@pivot/cube-engine'
import { crossDistance, solveCross } from '../src/cross.ts'

const D = 3 as Color

/** Cross on whichever face has `color` at its centre is solved (relative to centres). */
function crossSolvedOnD(s: CubeState): boolean {
  const { ep, eo } = toCubies(s)
  return [4, 5, 6, 7].every((c) => ep[c] === c && eo[c] === 0)
}

const ALL: Move[] = FACE_FAMILIES.flatMap((family) => ([1, 2, -1] as const).map((amount) => ({ family, amount })))

/** Brute force: is the D cross solvable in at most n moves? (tiny n only) */
function bruteForce(s: CubeState, n: number): boolean {
  if (crossSolvedOnD(s)) return true
  if (n === 0) return false
  return ALL.some((m) => bruteForce(applyAlg(s, [m]), n - 1))
}

describe('optimal cross', () => {
  it('solved cube needs zero moves', () => {
    expect(crossDistance(SOLVED, D)).toBe(0)
    expect(solveCross(SOLVED, D).solutions).toEqual([[]])
  })

  it('single-move scrambles are solved in one move', () => {
    for (const alg of ['R', "F'", 'D2', 'B']) {
      const s = applyAlg(SOLVED, alg)
      expect(crossDistance(s, D)).toBe(1)
    }
    expect(crossDistance(applyAlg(SOLVED, 'U'), D)).toBe(0)
  })

  it('every reported solution actually solves the cross, at the reported length', () => {
    for (let seed = 1; seed <= 15; seed++) {
      const s = applyAlg(SOLVED, randomMoveScramble(25, seededRandom(seed)))
      const r = solveCross(s, D, 5)
      expect(r.length).toBeLessThanOrEqual(8)
      expect(r.solutions.length).toBeGreaterThan(0)
      for (const sol of r.solutions) {
        expect(sol).toHaveLength(r.length)
        expect(crossSolvedOnD(applyAlg(s, sol))).toBe(true)
      }
    }
  })

  it('matches brute force on short scrambles (optimality)', () => {
    for (let seed = 100; seed < 112; seed++) {
      const s = applyAlg(SOLVED, randomMoveScramble(3, seededRandom(seed)))
      const d = crossDistance(s, D)
      expect(bruteForce(s, d)).toBe(true)
      if (d > 0) expect(bruteForce(s, d - 1)).toBe(false)
    }
  })

  it('solves crosses of other colours via a reported rotation', () => {
    const s = applyAlg(SOLVED, randomMoveScramble(25, seededRandom(7)))
    const white = solveCross(s, 0 as Color, 1)
    expect(white.rotation.length).toBeGreaterThan(0)
    const after = applyAlg(applyAlg(s, white.rotation), white.solutions[0]!)
    expect(crossSolvedOnD(after)).toBe(true)
  })
})
