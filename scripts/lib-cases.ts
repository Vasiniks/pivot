import { SOLVED, applyAlg, invertAlg, parseAlg, randomMoveScramble, seededRandom, statesEqual, type Move } from '@pivot/cube-engine'

/** A solve-like test case: a scramble, a held grip, its inverse with random y rotations mixed in. */
const FAMS = ['U', 'D', 'R', 'L', 'F', 'B'] as const
const PROBE = applyAlg(SOLVED, randomMoveScramble(30, seededRandom(99)))
function conjugate(m: Move, rot: readonly Move[]): Move {
  const target = applyAlg(PROBE, [m, ...rot])
  for (const family of FAMS) {
    const c: Move = { family, amount: m.amount }
    if (statesEqual(applyAlg(PROBE, [...rot, c]), target)) return c
  }
  throw new Error('no conjugate')
}
export function solveCase(seed: number, len = 20) {
  const rand = seededRandom(seed * 7919)
  const scramble = randomMoveScramble(len, rand)
  const grip = parseAlg(rand() < 0.5 ? 'x2' : '')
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

