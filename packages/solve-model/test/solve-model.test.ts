import { describe, expect, it } from 'vitest'
import { SOLVED, applyAlg, invertAlg, isSolved, parseAlg, serializeState, statesEqual } from '@pivot/cube-engine'
import {
  applyCorrection,
  createSession,
  eventIndexAt,
  makeEvent,
  appendEvent,
  reconstructSession,
  sessionFromWire,
  sessionToWire,
  solveDuration,
  stateAt,
  CorrectionError,
  type SolveSession,
} from '../src/index.ts'

const SCRAMBLE = "R U R' U' F2 D L' B2"

function sessionWithSolution(solution: string, step = 100): SolveSession {
  let s = createSession({ alg: SCRAMBLE, source: 'manual' }, { id: 's1', now: new Date(0) })
  parseAlg(solution).forEach((move, i) => {
    s = appendEvent(s, makeEvent({ id: `e${i}`, move, t: 1000 + i * step, source: 'manual' }))
  })
  return s
}

const solution = invertAlg(parseAlg(SCRAMBLE))
  .map((m) => `${m.family}${m.amount === 1 ? '' : m.amount === -1 ? "'" : '2'}`)
  .join(' ')

describe('session creation', () => {
  it('initial state is the scramble applied to solved', () => {
    const s = createSession({ alg: SCRAMBLE, source: 'generated' })
    expect(s.initialState).toBe(serializeState(applyAlg(SOLVED, SCRAMBLE)))
    expect(s.schemaVersion).toBe(1)
  })
})

describe('event types', () => {
  it('rotations are recorded as rotation events, turns as turn events', () => {
    expect(makeEvent({ move: { family: 'y', amount: 1 }, t: 0, source: 'manual' }).type).toBe('rotation')
    expect(makeEvent({ move: { family: 'M', amount: 1 }, t: 0, source: 'manual' }).type).toBe('turn')
  })
  it('rejects confidence outside 0..1', () => {
    expect(() => makeEvent({ move: { family: 'R', amount: 1 }, t: 0, source: 'vision', confidence: 1.2 })).toThrow()
  })
})

describe('reconstruction', () => {
  it('reconstructs every state and finds the solved step', () => {
    const rec = reconstructSession(sessionWithSolution(solution))
    expect(rec.steps).toHaveLength(8)
    expect(rec.solvedAtStep).toBe(7)
    expect(isSolved(rec.final)).toBe(true)
    rec.steps.forEach((st, i) => {
      if (i > 0) expect(statesEqual(st.before, rec.steps[i - 1]!.after)).toBe(true)
    })
  })
  it('tracks orientation through rotations without affecting solvedness', () => {
    const rec = reconstructSession(sessionWithSolution(`y ${solution} y'`))
    expect(rec.steps[0]!.event.type).toBe('rotation')
    expect(rec.steps[0]!.orientationAfter).not.toEqual(rec.steps[0]!.orientationBefore)
    // after a y, the solution letters no longer match; it must not be solved
    expect(isSolved(rec.final)).toBe(false)
  })
  it('a rotation alone never counts as the solving step', () => {
    let s = createSession({ alg: '', source: 'manual' })
    s = appendEvent(s, makeEvent({ move: { family: 'x', amount: 1 }, t: 10, source: 'manual' }))
    expect(reconstructSession(s).solvedAtStep).toBeNull()
  })
  it('stateAt returns the state after every event started by t', () => {
    const rec = reconstructSession(sessionWithSolution(solution))
    expect(statesEqual(stateAt(rec, 0), rec.initial)).toBe(true)
    expect(statesEqual(stateAt(rec, 1000), rec.steps[0]!.after)).toBe(true)
    expect(statesEqual(stateAt(rec, 1150), rec.steps[1]!.after)).toBe(true)
    expect(statesEqual(stateAt(rec, 99999), rec.final)).toBe(true)
  })
  it('eventIndexAt binary search matches linear scan', () => {
    const evs = [0, 5, 5, 9, 20].map((t) => ({ t }))
    for (let t = -1; t < 25; t++) {
      const linear = evs.reduce((acc, e, i) => (e.t <= t ? i : acc), -1)
      expect(eventIndexAt(evs, t)).toBe(linear)
    }
  })
})

describe('corrections recompute downstream states', () => {
  it('replacing a misrecognised move fixes the reconstruction', () => {
    const wrong = solution.split(' ')
    wrong[3] = 'L2'
    const s = sessionWithSolution(wrong.join(' '))
    expect(isSolved(reconstructSession(s).final)).toBe(false)
    const fixed = applyCorrection(s, { kind: 'replace', eventId: 'e3', move: parseAlg(solution.split(' ')[3]!)[0]! })
    expect(isSolved(reconstructSession(fixed).final)).toBe(true)
    expect(fixed.events[3]!.source).toBe('correction')
    expect(fixed.events[3]!.t).toBe(s.events[3]!.t)
    expect(fixed.corrections).toHaveLength(1)
    expect(s.events[3]!.move.family).toBe('L') // original untouched
  })
  it('inserting a missed move and deleting a duplicate', () => {
    const parts = solution.split(' ')
    const missing = [...parts.slice(0, 2), ...parts.slice(3)].join(' ')
    let s = sessionWithSolution(missing)
    s = appendEvent(s, makeEvent({ id: 'dup', move: { family: 'U', amount: 2 }, t: 5000, source: 'vision', confidence: 0.4 }))
    s = applyCorrection(s, { kind: 'delete', eventId: 'dup' })
    s = applyCorrection(s, {
      kind: 'insert',
      event: makeEvent({ id: 'ins', move: parseAlg(parts[2]!)[0]!, t: 1150, source: 'correction' }),
    })
    expect(s.events.map((e) => e.id).indexOf('ins')).toBe(2)
    expect(isSolved(reconstructSession(s).final)).toBe(true)
  })
  it('retiming keeps the stream sorted', () => {
    const s = applyCorrection(sessionWithSolution(solution), { kind: 'retime', eventId: 'e0', t: 1250 })
    const ts = s.events.map((e) => e.t)
    expect([...ts].sort((a, b) => a - b)).toEqual(ts)
    expect(s.events[2]!.id).toBe('e0')
  })
  it('errors on unknown ids and duplicate inserts', () => {
    const s = sessionWithSolution(solution)
    expect(() => applyCorrection(s, { kind: 'delete', eventId: 'nope' })).toThrow(CorrectionError)
    expect(() => applyCorrection(s, { kind: 'insert', event: s.events[0]! })).toThrow(CorrectionError)
  })
})

describe('wire format', () => {
  it('round-trips a session', () => {
    let s = sessionWithSolution(`${solution} y R2'`)
    s = appendEvent(
      s,
      makeEvent({
        id: 'v',
        move: { family: 'M', amount: -1 },
        t: 9000,
        source: 'vision',
        confidence: 0.731,
        flagged: true,
        duration: 80,
        alternatives: [{ move: { family: 'R', amount: -1 }, confidence: 0.2 }],
      }),
    )
    const json = JSON.parse(JSON.stringify(sessionToWire(s)))
    expect(sessionFromWire(json)).toEqual(s)
  })
  it('rejects out-of-order events and bad schema', () => {
    const w = sessionToWire(sessionWithSolution(solution))
    expect(() => sessionFromWire({ ...w, schemaVersion: 99 })).toThrow()
    expect(() => sessionFromWire({ ...w, events: [...w.events].reverse() })).toThrow(/order/)
  })
})

describe('duration', () => {
  it('applies +2 and DNF', () => {
    const base = { ...sessionWithSolution(solution), timing: { inspectionStart: 0, inspectionEnd: 900, solveStart: 1000, solveEnd: 11000 } }
    expect(solveDuration(base)).toBe(10000)
    expect(solveDuration({ ...base, penalty: '+2' })).toBe(12000)
    expect(solveDuration({ ...base, penalty: 'dnf' })).toBeNull()
  })
})
