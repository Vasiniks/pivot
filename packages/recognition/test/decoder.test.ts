import { describe, expect, it } from 'vitest'
import { SOLVED, applyAlg, invertAlg, parseAlg, randomMoveScramble, seededRandom, isSolved, statesEqual, type Move } from '@pivot/cube-engine'
import { compareMoves, decode, decodeBackward, simulate, stateAgreement, type SimConfig } from '../src/index.ts'

const FAMS = ['U', 'D', 'R', 'L', 'F', 'B'] as const
const PROBE = applyAlg(SOLVED, randomMoveScramble(30, seededRandom(99)))

/** The move that does physically the same thing as `m` after the whole cube is rotated by `rot`. */
function conjugate(m: Move, rot: readonly Move[]): Move {
  const target = applyAlg(PROBE, [m, ...rot])
  for (const family of FAMS) {
    const c: Move = { family, amount: m.amount }
    if (statesEqual(applyAlg(PROBE, [...rot, c]), target)) return c
  }
  throw new Error('no conjugate')
}

/** A solve-like sequence: scramble inverse with some rotations mixed in, ending solved. */
function solveCase(seed: number, len = 25) {
  const rand = seededRandom(seed)
  const scramble = randomMoveScramble(len, rand)
  // held orientation at start: yellow on top, as many solvers hold it
  const grip = parseAlg('x2')
  const held = applyAlg(applyAlg(SOLVED, scramble), grip)
  let pending = invertAlg(scramble).map((m) => conjugate(m, grip))
  const solution: Move[] = []
  while (pending.length) {
    if (rand() < 0.08) {
      const rot: Move = { family: 'y', amount: rand() < 0.5 ? 1 : -1 }
      solution.push(rot)
      pending = pending.map((m) => conjugate(m, [rot]))
    }
    solution.push(pending.shift()!)
  }
  return { scramble, solution, held }
}

function run(seed: number, cfg: Partial<SimConfig> = {}) {
  const { scramble, solution, held } = solveCase(seed)
  const sim = simulate(held, solution, { seed, ...cfg })
  expect(isSolved(sim.states.at(-1)!)).toBe(true)
  const r = decode(sim.obs, { initial: applyAlg(SOLVED, scramble), final: 'solved' })
  const rep = compareMoves(sim.truth, r.events)
  rep.stateAgreement = stateAgreement(r.initialState, r.events, sim.states, sim.inMotion)
  return { rep, r, sim }
}

describe('decoder on synthetic observations', () => {
  it('recovers a clean sequence exactly', () => {
    const { rep, r } = run(1, { occlusion: 0, misread: 0 })
    expect(r.finalConstraintMet).toBe(true)
    expect(rep.sequenceExact).toBe(true)
  })

  it('handles occlusion, misreads and rotations at 5 TPS / 30 fps', () => {
    for (const seed of [2, 3, 4]) {
      const { rep } = run(seed)
      expect(rep.moveAccuracy).toBeGreaterThan(0.97)
      expect(rep.stateAgreement!).toBeGreaterThan(0.95)
    }
  })

  it('decodes backward from the solved end when the scramble is unknown', () => {
    const { solution, held } = solveCase(5)
    const sim = simulate(held, solution, { seed: 5 })
    const r = decodeBackward(sim.obs, {})
    const rep = compareMoves(sim.truth, r.events)
    const fm = (e: { move: Move; t: number }) => `${e.move.family}${e.move.amount}@${e.t.toFixed(0)}`
    if (rep.moveAccuracy <= 0.95) throw new Error(`truth ${sim.truth.map(fm).join(' ')}\nback  ${r.events.map(fm).join(' ')}\n${JSON.stringify(rep)}`)
    expect(rep.moveAccuracy).toBeGreaterThan(0.95)
  })
})

describe('canonical comparison', () => {
  it('treats turns around rotations and commuting swaps as equal', async () => {
    const { compareCanonical } = await import('../src/index.ts')
    const tm = (alg: string) => parseAlg(alg).map((move, i) => ({ move, t: i * 100 }))
    // R after a y is the B layer in the starting frame, so it differs from a plain R
    expect(compareCanonical(tm("y F' R"), tm("R' y R")).moveAccuracy).toBe(1)
    expect(compareCanonical(tm("y F' R"), tm("R' R")).moveAccuracy).toBe(0.5)
    expect(compareCanonical(tm("y F'"), tm("R' y")).moveAccuracy).toBe(1)
    expect(compareCanonical(tm("U D' R"), tm("D' U R")).moveAccuracy).toBe(1)
    expect(compareCanonical(tm('U R'), tm('R U')).moveAccuracy).toBeLessThan(1)
  })
})

describe('grip inference', () => {
  it('recovers the solver grip from a rotated description', async () => {
    const { inferGrip, conjugateMove } = await import('../src/index.ts')
    const sol = parseAlg("y R U R' U' y' R U2 R' F R U R' U' F' U R U' R'")
    const tilt = parseAlg('x')
    const start = applyAlg(SOLVED, invertAlg(sol))
    // as a steep camera would label it: everything conjugated by x
    const seen = sol.map((m) => conjugateMove(m, invertAlg(tilt)))
    const seenStart = applyAlg(start, invertAlg(tilt))
    // the rotated description is physically the same solve
    expect(isSolved(applyAlg(seenStart, seen))).toBe(true)
    const r = inferGrip(seen.map((move) => ({ move })), seenStart, applyAlg(seenStart, seen))
    expect(r.events.map((e) => e.move)).toEqual(sol)
    expect(isSolved(r.finalState)).toBe(true)
  })
})
