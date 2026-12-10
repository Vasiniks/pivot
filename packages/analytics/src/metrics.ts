import type { MoveFamily } from '@pivot/cube-engine'
import type { MoveEvent, SessionTime, SolveSession } from '@pivot/solve-model'

/**
 * All analytics here are computed from the recorded event stream. They are
 * measurements of that stream: if events were misrecognised, the numbers
 * reflect that until the stream is corrected.
 */

const turns = (events: readonly MoveEvent[]) => events.filter((e) => e.type === 'turn')

export interface TpsSummary {
  /** Layer turns (STM: each face/wide/slice turn counts 1, rotations 0). */
  turnCount: number
  rotationCount: number
  durationMs: number
  /** Turns per second over the whole solve; null if duration is unknown or zero. */
  tps: number | null
}

/** Solve window: timing.solveStart..solveEnd, else first..last event. */
export function solveWindow(s: SolveSession): { start: SessionTime; end: SessionTime } | null {
  const { solveStart, solveEnd } = s.timing
  const first = s.events[0]?.t
  const last = s.events[s.events.length - 1]
  const start = solveStart ?? first
  const end = solveEnd ?? (last ? last.t + (last.duration ?? 0) : undefined)
  if (start == null || end == null || end < start) return null
  return { start, end }
}

export function tpsSummary(s: SolveSession): TpsSummary {
  const w = solveWindow(s)
  const turnCount = turns(s.events).length
  const durationMs = w ? w.end - w.start : 0
  return {
    turnCount,
    rotationCount: s.events.length - turnCount,
    durationMs,
    tps: durationMs > 0 ? turnCount / (durationMs / 1000) : null,
  }
}

export interface TpsPoint {
  t: SessionTime
  tps: number
}

/**
 * Rolling TPS: number of turns started in the trailing window, per second,
 * sampled every `stepMs` across the solve window. Used for the TPS graph.
 */
export function tpsSeries(s: SolveSession, windowMs = 1000, stepMs = 100): TpsPoint[] {
  const w = solveWindow(s)
  if (!w) return []
  const ts = turns(s.events).map((e) => e.t)
  const out: TpsPoint[] = []
  let lo = 0
  let hi = 0
  for (let t = w.start; t <= w.end + 1e-9; t += stepMs) {
    while (hi < ts.length && ts[hi]! <= t) hi++
    while (lo < hi && ts[lo]! <= t - windowMs) lo++
    out.push({ t, tps: (hi - lo) / (windowMs / 1000) })
  }
  return out
}

export interface Pause {
  start: SessionTime
  end: SessionTime
  duration: number
  /** Index of the event that ends the pause. */
  beforeEventIndex: number
}

/**
 * Gaps between consecutive movements that are unusually long: at least
 * `minMs`, and at least `factor` times the median gap of this solve.
 */
export function findPauses(s: SolveSession, minMs = 400, factor = 2.5): Pause[] {
  const ev = s.events
  if (ev.length < 2) return []
  const gaps = ev.slice(1).map((e, i) => e.t - (ev[i]!.t + (ev[i]!.duration ?? 0)))
  const sorted = [...gaps].sort((a, b) => a - b)
  const median = sorted[Math.floor(sorted.length / 2)]!
  const threshold = Math.max(minMs, factor * median)
  const out: Pause[] = []
  gaps.forEach((g, i) => {
    if (g >= threshold) {
      const start = ev[i]!.t + (ev[i]!.duration ?? 0)
      out.push({ start, end: ev[i + 1]!.t, duration: g, beforeEventIndex: i + 1 })
    }
  })
  return out
}

export interface Consistency {
  meanGapMs: number
  stdGapMs: number
  /** Coefficient of variation of inter-turn gaps; lower is steadier. */
  cv: number
}

/** Turning consistency from inter-turn gaps, excluding detected pauses. */
export function turningConsistency(s: SolveSession): Consistency | null {
  const ts = turns(s.events).map((e) => e.t)
  if (ts.length < 3) return null
  const pauseEnds = new Set(findPauses(s).map((p) => s.events[p.beforeEventIndex]!.t))
  const gaps = ts.slice(1).map((t, i) => [t, t - ts[i]!] as const).filter(([t]) => !pauseEnds.has(t)).map(([, g]) => g)
  if (gaps.length < 2) return null
  const mean = gaps.reduce((a, b) => a + b, 0) / gaps.length
  const std = Math.sqrt(gaps.reduce((a, g) => a + (g - mean) ** 2, 0) / gaps.length)
  return { meanGapMs: mean, stdGapMs: std, cv: mean > 0 ? std / mean : 0 }
}

export function moveDistribution(s: SolveSession): Partial<Record<MoveFamily, number>> {
  const out: Partial<Record<MoveFamily, number>> = {}
  for (const e of s.events) out[e.move.family] = (out[e.move.family] ?? 0) + 1
  return out
}

export interface ConfidenceSummary {
  recognised: number
  manual: number
  flagged: number
  corrected: number
  /** measured by a Bluetooth smart cube */
  measured: number
  minConfidence: number | null
  meanConfidence: number | null
}

export function confidenceSummary(s: SolveSession): ConfidenceSummary {
  const recognised = s.events.filter((e) => e.confidence != null)
  const confs = recognised.map((e) => e.confidence!)
  return {
    recognised: recognised.length,
    manual: s.events.filter((e) => e.source === 'manual' || e.source === 'keyboard').length,
    flagged: s.events.filter((e) => e.flagged).length,
    corrected: s.events.filter((e) => e.source === 'correction').length,
    measured: s.events.filter((e) => e.source === 'smartcube').length,
    minConfidence: confs.length ? Math.min(...confs) : null,
    meanConfidence: confs.length ? confs.reduce((a, b) => a + b, 0) / confs.length : null,
  }
}
