import { formatMove, parseAlg, type Move } from '@pivot/cube-engine'
import { SCHEMA_VERSION, type MoveEvent, type SolveSession } from './types.ts'

/**
 * Compact, portable wire format: moves as notation strings. Used for
 * export/import and is intended to be what a future server receives
 * (movement events, not video).
 */
export interface WireEvent {
  id: string
  m: string // notation, e.g. "R2'"
  t: number
  d?: number
  c?: number
  s: MoveEvent['source']
  f?: 1
  alt?: { m: string; c: number }[]
}

export interface WireSession extends Omit<SolveSession, 'events'> {
  events: WireEvent[]
}

const moveToWire = (m: Move) => formatMove(m)

function moveFromWire(s: string): Move {
  const moves = parseAlg(s)
  if (moves.length !== 1) throw new SyntaxError(`Expected a single move, got "${s}"`)
  return moves[0]!
}

export function eventToWire(e: MoveEvent): WireEvent {
  const w: WireEvent = { id: e.id, m: moveToWire(e.move), t: round(e.t), s: e.source }
  if (e.duration != null) w.d = round(e.duration)
  if (e.confidence != null) w.c = Math.round(e.confidence * 1000) / 1000
  if (e.flagged) w.f = 1
  if (e.alternatives?.length) w.alt = e.alternatives.map((a) => ({ m: moveToWire(a.move), c: a.confidence }))
  return w
}

export function eventFromWire(w: WireEvent): MoveEvent {
  const move = moveFromWire(w.m)
  return {
    id: w.id,
    type: /^[xyz]/.test(w.m) ? 'rotation' : 'turn',
    move,
    t: w.t,
    duration: w.d ?? null,
    confidence: w.c ?? null,
    source: w.s,
    flagged: w.f === 1,
    ...(w.alt ? { alternatives: w.alt.map((a) => ({ move: moveFromWire(a.m), confidence: a.c })) } : {}),
  }
}

const round = (n: number) => Math.round(n * 100) / 100

export function sessionToWire(s: SolveSession): WireSession {
  return { ...s, events: s.events.map(eventToWire) }
}

export function sessionFromWire(raw: unknown): SolveSession {
  if (typeof raw !== 'object' || raw === null) throw new SyntaxError('Session must be an object')
  const w = raw as WireSession
  if (w.schemaVersion !== SCHEMA_VERSION) throw new SyntaxError(`Unsupported schema version ${String(w.schemaVersion)}`)
  if (typeof w.id !== 'string' || typeof w.initialState !== 'string' || w.initialState.length !== 54) {
    throw new SyntaxError('Session is missing id or a valid initialState')
  }
  if (!Array.isArray(w.events)) throw new SyntaxError('Session events must be an array')
  const events = w.events.map(eventFromWire)
  for (let i = 1; i < events.length; i++) {
    if (events[i]!.t < events[i - 1]!.t) throw new SyntaxError('Events are not in time order')
  }
  return { ...w, events }
}
