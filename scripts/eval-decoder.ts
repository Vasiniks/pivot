/*
 * Decoder benchmark on synthetic observation streams (simulated vision output
 * with known ground truth). Run: node scripts/eval-decoder.ts
 * These numbers measure the decoder only, not the vision front end.
 */
import { SOLVED, applyAlg, invertAlg, parseAlg, randomMoveScramble, seededRandom, statesEqual, type Move } from '@pivot/cube-engine'
import { compareCanonical, compareMoves, decode, decodeBackward, simulate, stateAgreement, type SimConfig } from '@pivot/recognition'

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
function solveCase(seed: number) {
  const rand = seededRandom(seed * 7919)
  const scramble = randomMoveScramble(25, rand)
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

interface Row { label: string; cfg: Partial<SimConfig> }
const rows: Row[] = [
  { label: 'baseline 5 TPS, 30 fps, 25% occl, 3% misread', cfg: {} },
  { label: '8 TPS, 30 fps', cfg: { tps: 8, turnMs: 85 } },
  { label: '12 TPS, 30 fps', cfg: { tps: 12, turnMs: 65 } },
  { label: '12 TPS, 60 fps', cfg: { tps: 12, turnMs: 65, fps: 60 } },
  { label: '5 TPS, 50% occlusion', cfg: { occlusion: 0.5 } },
  { label: '5 TPS, 10% misread', cfg: { misread: 0.1 } },
  { label: '8 TPS, 50% occl, 10% misread', cfg: { tps: 8, turnMs: 85, occlusion: 0.5, misread: 0.1 } },
  { label: '5 TPS, no pose evidence', cfg: { poseEvidence: false } },
]
const N = Number(process.env.N ?? 12)
const lines = ['| Condition | Mode | Layer-turn accuracy (canonical) | Strict move accuracy | Exact sequences | Missed | Inserted | Substituted | Time error (ms) | State agreement |', '|---|---|---|---|---|---|---|---|---|---|']
for (const row of rows) {
  for (const mode of ['scramble known', 'scramble unknown (backward)'] as const) {
    let canon = 0, acc = 0, exact = 0, missed = 0, ins = 0, sub = 0, terr = 0, tn = 0, agree = 0
    for (let i = 1; i <= N; i++) {
      const { scramble, solution, held } = solveCase(i)
      const sim = simulate(held, solution, { seed: i, ...row.cfg })
      const r = mode === 'scramble known'
        ? decode(sim.obs, { initial: applyAlg(SOLVED, scramble), final: 'solved' })
        : decodeBackward(sim.obs, {})
      const rep = compareMoves(sim.truth, r.events)
      acc += rep.moveAccuracy
      canon += compareCanonical(sim.truth, r.events).moveAccuracy
      exact += rep.sequenceExact ? 1 : 0
      missed += rep.missed
      ins += rep.inserted
      sub += rep.substituted
      if (rep.meanTimeErrorMs != null) { terr += rep.meanTimeErrorMs; tn++ }
      agree += stateAgreement(r.initialState, r.events, sim.states, sim.inMotion)
    }
    lines.push(`| ${row.label} | ${mode} | ${(100 * canon / N).toFixed(1)}% | ${(100 * acc / N).toFixed(1)}% | ${exact}/${N} | ${missed} | ${ins} | ${sub} | ${(terr / Math.max(1, tn)).toFixed(0)} | ${(100 * agree / N).toFixed(1)}% |`)
    console.error(lines.at(-1))
  }
}
console.log(lines.join('\n'))
