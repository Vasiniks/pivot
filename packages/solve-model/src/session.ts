import { SOLVED, applyAlg, isRotation, parseAlg, serializeState, type Move } from '@pivot/cube-engine'
import {
  SCHEMA_VERSION,
  type Correction,
  type CorrectionOp,
  type EventSource,
  type MoveEvent,
  type ScrambleInfo,
  type SessionTime,
  type SolveSession,
} from './types.ts'

// Web Crypto exists in browsers, workers and Node 19+; typed locally so core packages need no DOM lib.
export const newId = (): string => (globalThis as unknown as { crypto: { randomUUID(): string } }).crypto.randomUUID()

export function createSession(scramble: ScrambleInfo, opts: { id?: string; initialState?: string; now?: Date } = {}): SolveSession {
  return {
    schemaVersion: SCHEMA_VERSION,
    id: opts.id ?? newId(),
    createdAt: (opts.now ?? new Date()).toISOString(),
    scramble,
    initialState: opts.initialState ?? serializeState(applyAlg(SOLVED, parseAlg(scramble.alg))),
    timing: { inspectionStart: null, inspectionEnd: null, solveStart: null, solveEnd: null },
    events: [],
    corrections: [],
    video: null,
    status: 'recording',
    penalty: 'none',
    tags: [],
    notes: '',
  }
}

export interface EventInput {
  move: Move
  t: SessionTime
  source: EventSource
  duration?: number | null
  confidence?: number | null
  flagged?: boolean
  alternatives?: MoveEvent['alternatives']
  id?: string
}

/** Build an event; its type (turn vs rotation) is derived from the move, never guessed. */
export function makeEvent(input: EventInput): MoveEvent {
  if (input.confidence != null && (input.confidence < 0 || input.confidence > 1)) {
    throw new RangeError('confidence must be within 0..1')
  }
  return {
    id: input.id ?? newId(),
    type: isRotation(input.move) ? 'rotation' : 'turn',
    move: input.move,
    t: input.t,
    duration: input.duration ?? null,
    confidence: input.confidence ?? null,
    source: input.source,
    flagged: input.flagged ?? false,
    ...(input.alternatives ? { alternatives: input.alternatives } : {}),
  }
}

/** Stable sort by start time (ties keep their existing order). */
export function sortEvents(events: readonly MoveEvent[]): MoveEvent[] {
  return events
    .map((e, i) => [e, i] as const)
    .sort((a, b) => a[0].t - b[0].t || a[1] - b[1])
    .map(([e]) => e)
}

/** Insert an event keeping time order; an event at an equal time goes after existing ones. */
export function insertEvent(events: readonly MoveEvent[], event: MoveEvent): MoveEvent[] {
  let i = events.length
  while (i > 0 && events[i - 1]!.t > event.t) i--
  return [...events.slice(0, i), event, ...events.slice(i)]
}

export function appendEvent(session: SolveSession, event: MoveEvent): SolveSession {
  return { ...session, events: insertEvent(session.events, event) }
}

/**
 * Append a measured quarter turn, merging it with the previous turn into a
 * double turn when it is the same face turned the same way within `windowMs`
 * (a smart cube reports R2 as two quarter turns; notation counts one move).
 * The merged event keeps the first quarter's start and its id.
 */
export function appendMeasuredTurn(session: SolveSession, event: MoveEvent, windowMs = 200): SolveSession {
  const last = session.events.at(-1)
  if (
    last && last.type === 'turn' && event.type === 'turn' && last.source === event.source &&
    last.move.family === event.move.family && Math.abs(last.move.amount) === 1 && last.move.amount === event.move.amount &&
    event.t >= last.t && event.t - last.t <= windowMs
  ) {
    const merged: MoveEvent = { ...last, move: { family: last.move.family, amount: 2 }, duration: event.t - last.t }
    return { ...session, events: [...session.events.slice(0, -1), merged] }
  }
  return appendEvent(session, event)
}

export class CorrectionError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'CorrectionError'
  }
}

function applyOp(events: readonly MoveEvent[], op: CorrectionOp): MoveEvent[] {
  const find = (id: string) => {
    const i = events.findIndex((e) => e.id === id)
    if (i < 0) throw new CorrectionError(`No event ${id}`)
    return i
  }
  switch (op.kind) {
    case 'insert':
      if (events.some((e) => e.id === op.event.id)) throw new CorrectionError(`Duplicate event id ${op.event.id}`)
      return insertEvent(events, op.event)
    case 'delete': {
      const i = find(op.eventId)
      return [...events.slice(0, i), ...events.slice(i + 1)]
    }
    case 'replace': {
      const i = find(op.eventId)
      const old = events[i]!
      const replaced = makeEvent({
        id: old.id,
        move: op.move,
        t: old.t,
        duration: old.duration,
        confidence: null,
        source: 'correction',
      })
      return events.map((e, j) => (j === i ? replaced : e))
    }
    case 'retime': {
      const i = find(op.eventId)
      const moved = { ...events[i]!, t: op.t }
      return insertEvent([...events.slice(0, i), ...events.slice(i + 1)], moved)
    }
    case 'unflag': {
      const i = find(op.eventId)
      return events.map((e, j) => (j === i ? { ...e, flagged: false } : e))
    }
  }
}

/**
 * Apply a user correction. Returns a new session with the edited event stream
 * and the correction appended to the audit log. Derived data (states,
 * analytics) must be recomputed from the result; nothing is patched in place.
 */
export function applyCorrection(session: SolveSession, op: CorrectionOp, now: Date = new Date()): SolveSession {
  const correction: Correction = { at: now.toISOString(), op }
  return { ...session, events: applyOp(session.events, op), corrections: [...session.corrections, correction] }
}

/** Solve duration (with +2 applied), or null for DNF / unfinished. */
export function solveDuration(s: SolveSession): number | null {
  if (s.penalty === 'dnf' || s.status === 'dnf') return null
  const { solveStart, solveEnd } = s.timing
  if (solveStart == null || solveEnd == null) return null
  return solveEnd - solveStart + (s.penalty === '+2' ? 2000 : 0)
}
