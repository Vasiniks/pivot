import { describe, expect, it } from 'vitest'
import { formatAlg, invertAlg, parseAlg } from '@pivot/cube-engine'
import { appendEvent, createSession, makeEvent, reconstructSession, type SolveSession } from '@pivot/solve-model'
import {
  averageOf,
  bestAverage,
  confidenceSummary,
  currentAverage,
  findPauses,
  moveDistribution,
  segmentCfop,
  tpsSeries,
  tpsSummary,
  turningConsistency,
} from '../src/index.ts'

const CROSS = 'F2'
const PAIR = "U R U' R'"
const SUNE = "R U R' U R U2 R'"
const TPERM = "R U R' U' R' F R2 U' R' U' R U R' F'"
const SOLUTION = `${CROSS} ${PAIR} ${SUNE} ${TPERM}`

function build(solution: string, times?: number[], opts: Partial<Parameters<typeof makeEvent>[0]> = {}): SolveSession {
  const scramble = formatAlg(invertAlg(parseAlg(SOLUTION)))
  let s = createSession({ alg: scramble, source: 'manual' }, { id: 'x' })
  parseAlg(solution).forEach((move, i) => {
    s = appendEvent(s, makeEvent({ move, t: times?.[i] ?? i * 200, source: 'manual', ...opts }))
  })
  return s
}

describe('CFOP segmentation', () => {
  const seg = segmentCfop(reconstructSession(build(SOLUTION)))!

  it('finds the D (yellow) cross and a complete solve', () => {
    expect(seg.complete).toBe(true)
    expect(seg.crossColor).toBe(3)
  })
  it('detects an x-cross when the cross move also completes pairs', () => {
    expect(seg.stages[0]!.name).toBe('cross')
    expect(seg.stages[0]!.lastEvent).toBe(0)
    expect(seg.stages[0]!.merged).toContain('f2l1')
    expect(seg.xcross).toBe(true)
  })
  it('assigns the pair, OLL and PLL moves to their stages', () => {
    const by = Object.fromEntries(seg.stages.map((s) => [s.name, s]))
    expect(by.f2l4!.turnCount).toBe(4)
    expect(by.oll!.turnCount).toBe(7)
    expect(by.pll!.turnCount).toBe(14)
    expect(by.pll!.lastEvent).toBe(parseAlg(SOLUTION).length - 1)
  })
  it('is unaffected by whole-cube rotations inserted mid-solve', () => {
    // a y rotation before OLL with the OLL/PLL re-expressed would change letters;
    // instead check y y' pairs: stages keep their turn counts and gain rotations
    const withRot = segmentCfop(reconstructSession(build(`${CROSS} y y' ${PAIR} ${SUNE} ${TPERM}`)))!
    expect(withRot.complete).toBe(true)
    const by = Object.fromEntries(withRot.stages.map((s) => [s.name, s]))
    expect(by.oll!.turnCount).toBe(7)
    expect(withRot.stages.reduce((a, s) => a + s.rotationCount, 0)).toBe(2)
  })
  it('marks stages unreliable when they contain low-confidence events', () => {
    const s = build(SOLUTION, undefined, { source: 'vision', confidence: 0.5 })
    const stages = segmentCfop(reconstructSession(s))!.stages.filter((st) => st.lastEvent >= st.firstEvent)
    expect(stages.length).toBeGreaterThan(0)
    expect(stages.every((st) => !st.reliable)).toBe(true)
  })
  it('reports a partial segmentation for an unsolved stream', () => {
    const partial = segmentCfop(reconstructSession(build(`${CROSS} ${PAIR}`)))!
    expect(partial.complete).toBe(false)
    expect(partial.stages.map((s) => s.name)).not.toContain('pll')
  })
})

describe('TPS and timing', () => {
  it('computes turns/second over the solve window, excluding rotations', () => {
    const s = { ...build('R U y R U'), timing: { inspectionStart: null, inspectionEnd: null, solveStart: 0, solveEnd: 2000 } }
    const t = tpsSummary(s)
    expect(t.turnCount).toBe(4)
    expect(t.rotationCount).toBe(1)
    expect(t.tps).toBeCloseTo(2)
  })
  it('rolling TPS series counts turns in the trailing window', () => {
    const s = build('R U R U', [0, 100, 200, 1500])
    const series = tpsSeries(s, 1000, 100)
    expect(series.find((p) => p.t === 200)!.tps).toBe(3)
    expect(series.find((p) => p.t === 1100)!.tps).toBe(1) // only t=200 remains... (100 dropped at 1100)
    expect(series.find((p) => p.t === 1500)!.tps).toBe(1)
  })
  it('finds pauses relative to the median gap', () => {
    const s = build('R U R U R U', [0, 150, 300, 450, 1600, 1750])
    const p = findPauses(s)
    expect(p).toHaveLength(1)
    expect(p[0]!.beforeEventIndex).toBe(4)
    expect(p[0]!.duration).toBe(1150)
  })
  it('consistency excludes pauses', () => {
    const c = turningConsistency(build('R U R U R U', [0, 150, 300, 450, 1600, 1750]))!
    expect(c.meanGapMs).toBe(150)
    expect(c.cv).toBe(0)
  })
  it('move distribution and confidence summary', () => {
    const s = build("R R' U x", undefined, { source: 'vision', confidence: 0.8, flagged: false })
    expect(moveDistribution(s)).toEqual({ R: 2, U: 1, x: 1 })
    const c = confidenceSummary(s)
    expect(c.recognised).toBe(4)
    expect(c.meanConfidence).toBeCloseTo(0.8)
  })
})

describe('averages (WCA rules)', () => {
  it('ao5 drops best and worst', () => {
    expect(averageOf([10, 12, 11, 30, 9])).toBe(11)
  })
  it('one DNF is dropped, two DNFs make the average DNF', () => {
    expect(averageOf([10, 12, null, 11, 9])).toBe(11)
    expect(averageOf([10, null, null, 11, 9])).toBeNull()
  })
  it('ao12 drops one each side', () => {
    const r = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 100]
    expect(averageOf(r)).toBe(6.5)
  })
  it('current and best rolling averages', () => {
    const r = [20, 10, 10, 10, 10, 10, 30]
    expect(currentAverage(r, 5)).toBe(10)
    expect(bestAverage(r, 5)).toBe(10)
    expect(currentAverage(r.slice(0, 3), 5)).toBeUndefined()
  })
})
