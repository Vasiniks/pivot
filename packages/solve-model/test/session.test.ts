import { describe, expect, it } from 'vitest'
import { formatMove, parseAlg } from '@pivot/cube-engine'
import { appendMeasuredTurn, createSession, makeEvent } from '../src/session.ts'

describe('appendMeasuredTurn', () => {
  const q = (move: string, t: number) => makeEvent({ move: parseAlg(move)[0]!, t, source: 'smartcube' })
  it('merges two quick same-way quarter turns into a double turn', () => {
    let s = createSession({ alg: 'R', source: 'generated' })
    s = appendMeasuredTurn(s, q('R', 1000))
    s = appendMeasuredTurn(s, q('R', 1090))
    expect(s.events.map((e) => formatMove(e.move))).toEqual(['R2'])
    expect(s.events[0]!.t).toBe(1000)
    expect(s.events[0]!.duration).toBe(90)
  })
  it('keeps slow, opposite or third quarter turns apart', () => {
    let s = createSession({ alg: 'R', source: 'generated' })
    for (const [m, t] of [['R', 0], ['R', 500], ["R'", 560], ['U', 600], ['U', 650], ['U', 700]] as const) s = appendMeasuredTurn(s, q(m, t))
    expect(s.events.map((e) => formatMove(e.move))).toEqual(['R', 'R', "R'", 'U2', 'U'])
  })
})
