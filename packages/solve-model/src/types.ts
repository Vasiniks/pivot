import type { Move } from '@pivot/cube-engine'

/**
 * All times are milliseconds on the session timebase: `performance.now()`
 * minus the session's `t0`, captured immediately before recording starts.
 * Video media time, movement events, states and analytics share this base.
 */
export type SessionTime = number

export const SCHEMA_VERSION = 1

/** Where an event came from. Only `vision` events are machine-recognised; `smartcube` events are measured by a Bluetooth cube. */
export type EventSource = 'vision' | 'manual' | 'keyboard' | 'correction' | 'smartcube'

/**
 * One physical action. Layer turns and whole-cube rotations are distinct
 * event types and are never converted into one another.
 */
export interface MoveEvent {
  readonly id: string
  readonly type: 'turn' | 'rotation'
  readonly move: Move
  /** Start of the movement. */
  readonly t: SessionTime
  /** Movement duration if measured, else null. */
  readonly duration: number | null
  /** Recognition confidence 0..1; null for human-entered events. */
  readonly confidence: number | null
  readonly source: EventSource
  /** Flagged as uncertain/ambiguous and awaiting review. */
  readonly flagged: boolean
  /** Alternative interpretations offered by the recogniser, best first. */
  readonly alternatives?: readonly { move: Move; confidence: number }[]
}

export type SessionStatus = 'recording' | 'complete' | 'dnf' | 'interrupted'

export interface SessionTiming {
  inspectionStart: SessionTime | null
  inspectionEnd: SessionTime | null
  /** Timer start (first movement or inspection end, depending on start mode). */
  solveStart: SessionTime | null
  /** Moment the cube was detected/declared solved. */
  solveEnd: SessionTime | null
}

export interface ScrambleInfo {
  /** Scramble in notation as presented to the user. */
  readonly alg: string
  readonly source: 'generated' | 'manual' | 'scanned'
  readonly seed?: number
}

export interface VideoRef {
  readonly recordingId: string
  readonly mimeType: string
  /** Session time corresponding to media time 0 of the recording. */
  readonly mediaOffset: SessionTime
  readonly width?: number
  readonly height?: number
}

/** Audit record of a user edit to the event stream. */
export interface Correction {
  readonly at: string // ISO wall-clock time of the edit
  readonly op: CorrectionOp
}

export type CorrectionOp =
  | { kind: 'insert'; event: MoveEvent }
  | { kind: 'delete'; eventId: string }
  | { kind: 'replace'; eventId: string; move: Move }
  | { kind: 'retime'; eventId: string; t: SessionTime }
  | { kind: 'unflag'; eventId: string }

export interface SolveSession {
  readonly schemaVersion: typeof SCHEMA_VERSION
  readonly id: string
  /** ISO wall-clock time the session started. */
  readonly createdAt: string
  readonly scramble: ScrambleInfo
  /**
   * Facelet string (54 chars, URFDLB) of the physical cube when solving began,
   * in the orientation it was held. Usually scramble applied to solved, but
   * may come from a scan.
   */
  readonly initialState: string
  readonly timing: SessionTiming
  /** Ordered by `t`, ties broken by array order. */
  readonly events: readonly MoveEvent[]
  readonly corrections: readonly Correction[]
  readonly video: VideoRef | null
  readonly status: SessionStatus
  /** Optional penalty in WCA terms. */
  readonly penalty: 'none' | '+2' | 'dnf'
  readonly tags: readonly string[]
  readonly notes: string
}
