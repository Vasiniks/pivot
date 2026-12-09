import { describe, expect, it } from 'vitest'
import {
  CENTER,
  FACELETS,
  SOLVED,
  applyAlg,
  invertAlg,
  isSolved,
  parseAlg,
  relativeToCenters,
  serializeState,
  statesEqual,
  type CubeState,
} from '@pivot/cube-engine'
import { OLL_CASES, PLL_CASES } from '../src/index.ts'

/**
 * Verification convention: algorithms are written for the last layer on U
 * (engine colour 0 on the U face of the solved cube). For an algorithm A,
 * S = A^-1 applied to SOLVED is the case state: its first two layers must
 * be solved (relative to centres) and A must solve it (up to a final U
 * turn). Every dataset algorithm is also required to leave the centres in
 * standard orientation.
 */

const AUFS = ['', 'U', 'U2', "U'"] as const

/** Facelets not on the U layer: D-layer and E-layer stickers. */
const F2L_IDX = FACELETS.map((f, i) => (f.position[1] !== 1 ? i : -1)).filter((i) => i >= 0)

/** The 21 last-layer facelets: U face plus the top row of each side face. */
const LL_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 18, 19, 20, 36, 37, 38, 45, 46, 47]

function f2lSolved(state: CubeState): boolean {
  const rel = relativeToCenters(state)
  return F2L_IDX.every((i) => rel[i] === SOLVED[i])
}

function uFaceOriented(state: CubeState): boolean {
  const rel = relativeToCenters(state)
  for (let i = 0; i < 9; i++) if (rel[i] !== 0) return false
  return true
}

/** Which of the 21 last-layer facelets show the U colour. */
function ollPattern(state: CubeState): string {
  const rel = relativeToCenters(state)
  return LL_IDX.map((i) => (rel[i] === 0 ? '1' : '0')).join('')
}

function ollPatternCanon(state: CubeState): string {
  return AUFS.map((a) => ollPattern(a ? applyAlg(state, a) : state)).sort()[0]!
}

function caseState(alg: string): CubeState {
  return applyAlg(SOLVED, invertAlg(parseAlg(alg)))
}

function centersStandard(state: CubeState): boolean {
  return Object.values(CENTER).every((i) => state[i] === SOLVED[i])
}

const ALL_CASES = [
  ...OLL_CASES.map((c) => ({ kind: 'OLL', id: String(c.id), alg: c.alg })),
  ...PLL_CASES.map((c) => ({ kind: 'PLL', id: c.id, alg: c.alg })),
]

describe('dataset shape', () => {
  it('has 57 OLL cases numbered 1..57 and 21 PLL cases with the canonical ids', () => {
    expect(OLL_CASES).toHaveLength(57)
    expect(OLL_CASES.map((c) => c.id).sort((a, b) => a - b)).toEqual(
      Array.from({ length: 57 }, (_, i) => i + 1),
    )
    expect(PLL_CASES.map((c) => c.id)).toEqual([
      'Aa', 'Ab', 'E', 'F', 'Ga', 'Gb', 'Gc', 'Gd', 'H', 'Ja', 'Jb', 'Na', 'Nb', 'Ra', 'Rb', 'T', 'Ua',
      'Ub', 'V', 'Y', 'Z',
    ])
  })

  it('every algorithm parses to at least one move', () => {
    for (const c of ALL_CASES) {
      const moves = parseAlg(c.alg)
      expect(moves.length, `${c.kind} ${c.id}: ${c.alg}`).toBeGreaterThan(0)
    }
  })
})

describe('every OLL and PLL algorithm solves its case state', () => {
  for (const c of ALL_CASES) {
    it(`${c.kind} ${c.id} (${c.alg})`, () => {
      const moves = parseAlg(c.alg)
      const s = caseState(c.alg)

      // First two layers solved relative to centres in the case state.
      expect(f2lSolved(s), `${c.kind} ${c.id} case state disturbs F2L`).toBe(true)

      // Applying the algorithm solves the cube, up to a final U-layer turn,
      // and leaves the centres in standard orientation.
      const solved = applyAlg(s, moves)
      expect(
        AUFS.some((a) => isSolved(applyAlg(solved, a))),
        `${c.kind} ${c.id} does not solve its case state`,
      ).toBe(true)
      expect(centersStandard(solved), `${c.kind} ${c.id} displaces centres`).toBe(true)
      expect(centersStandard(applyAlg(SOLVED, moves)), `${c.kind} ${c.id} permutes centres`).toBe(true)
    })
  }
})

describe('OLL cases', () => {
  it('each case state has an un-oriented U face, oriented by its algorithm', () => {
    for (const c of OLL_CASES) {
      const s = caseState(c.alg)
      expect(uFaceOriented(s), `OLL ${c.id} case state is already oriented`).toBe(false)
      expect(uFaceOriented(applyAlg(s, c.alg)), `OLL ${c.id} does not orient the U face`).toBe(true)
    }
  })

  it('the 57 orientation patterns are pairwise distinct up to U rotation', () => {
    const patterns = new Map<string, number>()
    for (const c of OLL_CASES) {
      const p = ollPatternCanon(caseState(c.alg))
      const prev = patterns.get(p)
      expect(prev, `OLL ${c.id} orientation pattern duplicates OLL ${prev}`).toBeUndefined()
      patterns.set(p, c.id)
    }
    expect(patterns.size).toBe(57)
  })
})

describe('PLL cases', () => {
  it('each case state has an oriented U face and is not solved under any AUF', () => {
    for (const c of PLL_CASES) {
      const s = caseState(c.alg)
      expect(uFaceOriented(s), `PLL ${c.id} case state has an un-oriented U face`).toBe(true)
      for (const a of AUFS) {
        expect(statesEqual(applyAlg(s, a), SOLVED), `PLL ${c.id} case is solved under AUF ${a}`).toBe(false)
      }
    }
  })

  it('the 21 permutations are pairwise distinct up to pre- and post-AUF', () => {
    const sets = PLL_CASES.map((c) => {
      const inv = invertAlg(parseAlg(c.alg))
      const states = new Set<string>()
      for (const a of AUFS) {
        for (const b of AUFS) {
          const seq = [...parseAlg(a), ...inv, ...parseAlg(b)]
          states.add(serializeState(applyAlg(SOLVED, seq)))
        }
      }
      return { id: c.id, states }
    })
    for (let i = 0; i < sets.length; i++) {
      for (let j = i + 1; j < sets.length; j++) {
        const overlap = [...sets[i]!.states].filter((s) => sets[j]!.states.has(s))
        expect(overlap, `PLL ${sets[i]!.id} and PLL ${sets[j]!.id} share a permutation state`).toEqual([])
      }
    }
  })
})
