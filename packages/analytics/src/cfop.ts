import {
  CORNER_FACELETS,
  CORNER_POSITIONS,
  EDGE_FACELETS,
  EDGE_POSITIONS,
  FACES,
  isSolved,
  type Color,
  type CubeState,
} from '@pivot/cube-engine'
import type { MoveEvent, Reconstruction } from '@pivot/solve-model'

/*
 * CFOP segmentation from reconstructed states.
 *
 * Every predicate is evaluated relative to the current centres, so it is
 * unaffected by whole-cube rotations. Stages are found sequentially: each is
 * complete at the first state, at or after the previous stage's completion,
 * where its predicate holds. (A "stays solved until the end" rule does not
 * work: ordinary F2L inserts such as R U R' lift a cross edge temporarily.)
 *
 * The cross colour is the one whose cross-plus-four-slots (complete F2L)
 * appears earliest, which ignores crosses that occur by accident in a scramble.
 */

const faceOfFacelet = (i: number) => Math.floor(i / 9)
const piecesSolved = (s: CubeState, facelets: readonly number[]) =>
  facelets.every((f) => s[f] === s[faceOfFacelet(f) * 9 + 4])

/** Index (0..5, URFDLB) of the face whose centre currently has colour `c`. */
const faceWithCenter = (s: CubeState, c: Color) => FACES.findIndex((_, f) => s[f * 9 + 4] === c)

const AXIS_OF_FACE = [1, 0, 2, 1, 0, 2] as const // U R F D L B -> y x z y x z
const SIGN_OF_FACE = [1, 1, 1, -1, -1, -1] as const

function piecesTouching(face: number) {
  const a = AXIS_OF_FACE[face]!
  const sgn = SIGN_OF_FACE[face]!
  return {
    edges: EDGE_POSITIONS.map((p, i) => [p, i] as const).filter(([p]) => p[a] === sgn).map(([, i]) => i),
    corners: CORNER_POSITIONS.map((p, i) => [p, i] as const).filter(([p]) => p[a] === sgn).map(([, i]) => i),
  }
}

/** For a corner on the cross face, the middle-layer edge that forms its F2L slot. */
function slotEdgeFor(cornerIdx: number, face: number): number {
  const a = AXIS_OF_FACE[face]!
  const p = CORNER_POSITIONS[cornerIdx]!
  return EDGE_POSITIONS.findIndex((e) => e[a] === 0 && [0, 1, 2].every((k) => k === a || e[k] === p[k]))
}

export function crossSolved(s: CubeState, crossColor: Color): boolean {
  const face = faceWithCenter(s, crossColor)
  return piecesTouching(face).edges.every((e) => piecesSolved(s, EDGE_FACELETS[e]!))
}

/** Number of solved F2L slots (corner + middle edge) around the cross face. */
export function solvedSlots(s: CubeState, crossColor: Color): number {
  const face = faceWithCenter(s, crossColor)
  return piecesTouching(face).corners.filter(
    (c) => piecesSolved(s, CORNER_FACELETS[c]!) && piecesSolved(s, EDGE_FACELETS[slotEdgeFor(c, face)]!),
  ).length
}

/** Last layer oriented: the face opposite the cross is a single colour. */
export function lastLayerOriented(s: CubeState, crossColor: Color): boolean {
  const face = faceWithCenter(s, crossColor)
  const opp = (face + 3) % 6
  for (let i = 0; i < 9; i++) if (s[opp * 9 + i] !== s[opp * 9 + 4]) return false
  return true
}

export type StageName = 'cross' | 'f2l1' | 'f2l2' | 'f2l3' | 'f2l4' | 'oll' | 'pll'

export interface Stage {
  name: StageName
  /** Inclusive event index range [firstEvent, lastEvent]; empty stages have lastEvent < firstEvent. */
  firstEvent: number
  lastEvent: number
  turnCount: number
  rotationCount: number
  /** Time from end of previous stage's last event to this stage's last event (ms), if events exist. */
  durationMs: number | null
  /** Stage also completed the following stage(s), e.g. an x-cross. */
  merged: StageName[]
  /** All events in this stage are human-entered or recognised with confidence ≥ threshold and unflagged. */
  reliable: boolean
}

export interface CfopSegmentation {
  crossColor: Color
  stages: Stage[]
  /** True if the reconstructed solve ends solved. Segmentation of unsolved streams is partial. */
  complete: boolean
  xcross: boolean
}

const STAGES: StageName[] = ['cross', 'f2l1', 'f2l2', 'f2l3', 'f2l4', 'oll', 'pll']

/** First index >= from where pred holds; Infinity if never. */
function firstFrom(states: readonly CubeState[], from: number, pred: (s: CubeState) => boolean): number {
  for (let i = from; i < states.length; i++) if (pred(states[i]!)) return i
  return Infinity
}

function stageCompletions(states: readonly CubeState[], cc: Color): number[] {
  const preds: ((s: CubeState) => boolean)[] = [
    (s) => crossSolved(s, cc),
    ...[1, 2, 3, 4].map((n) => (s: CubeState) => crossSolved(s, cc) && solvedSlots(s, cc) >= n),
    (s) => crossSolved(s, cc) && solvedSlots(s, cc) === 4 && lastLayerOriented(s, cc),
    isSolved,
  ]
  const out: number[] = []
  let from = 0
  for (const p of preds) {
    const k = firstFrom(states, from, p)
    out.push(k)
    if (k === Infinity) {
      while (out.length < preds.length) out.push(Infinity)
      break
    }
    from = k
  }
  return out
}

/**
 * Segment a reconstruction into CFOP stages. `states[k]` is the state after
 * event k-1 (states[0] = initial). Returns null if there are no events.
 */
export function segmentCfop(
  rec: Reconstruction,
  opts: { crossColor?: Color; startTime?: number; reliableConfidence?: number } = {},
): CfopSegmentation | null {
  const events = rec.steps.map((s) => s.event)
  if (!events.length) return null
  const states = [rec.initial, ...rec.steps.map((s) => s.after)]
  const minConf = opts.reliableConfidence ?? 0.9

  let cc = opts.crossColor
  let completion: number[] = []
  if (cc === undefined) {
    let bestKey: [number, number] = [Infinity, Infinity]
    for (let c = 0 as Color; c < 6; c = (c + 1) as Color) {
      const comp = stageCompletions(states, c)
      const key: [number, number] = [comp[4]!, comp[0]!]
      if (cc === undefined || key[0] < bestKey[0] || (key[0] === bestKey[0] && key[1] < bestKey[1])) {
        bestKey = key
        cc = c
        completion = comp
      }
    }
  } else completion = stageCompletions(states, cc)
  const crossColor = cc as Color

  const stages: Stage[] = []
  let prevEnd = 0 // state index where previous stage completed
  for (let j = 0; j < STAGES.length; j++) {
    const done = completion[j]!
    if (!Number.isFinite(done)) break // never completed
    const firstEvent = prevEnd
    const lastEvent = done - 1
    const seg = events.slice(firstEvent, lastEvent + 1)
    const merged: StageName[] = []
    for (let k = j + 1; k < STAGES.length && completion[k] === done; k++) merged.push(STAGES[k]!)
    const prevT = firstEvent === 0 ? (opts.startTime ?? events[0]!.t) : endTime(events[firstEvent - 1]!)
    stages.push({
      name: STAGES[j]!,
      firstEvent,
      lastEvent,
      turnCount: seg.filter((e) => e.type === 'turn').length,
      rotationCount: seg.filter((e) => e.type === 'rotation').length,
      durationMs: seg.length ? endTime(seg[seg.length - 1]!) - prevT : 0,
      merged,
      reliable: seg.every((e) => !e.flagged && (e.confidence == null || e.confidence >= minConf)),
    })
    prevEnd = done
  }
  return {
    crossColor,
    stages,
    complete: isSolved(states[states.length - 1]!),
    xcross: Number.isFinite(completion[0]!) && completion[0] === completion[1] && completion[1]! < completion[6]!,
  }
}

const endTime = (e: MoveEvent) => e.t + (e.duration ?? 0)
