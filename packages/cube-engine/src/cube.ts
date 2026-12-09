import {
  CENTER,
  FACES,
  IDENTITY,
  compose,
  layerPermutation,
  type Face,
  type Permutation,
  type Vec3,
} from './geometry.ts'
import { familyAxis, parseAlg, type Move, type MoveFamily } from './notation.ts'

/**
 * Sticker colours, named by the face they belong to in the solved,
 * standard-orientation cube (white U, green F with the Western scheme).
 * Colour id === index of that face in FACES.
 */
export const COLOR = { U: 0, R: 1, F: 2, D: 3, L: 4, B: 5 } as const
export type Color = 0 | 1 | 2 | 3 | 4 | 5

export const COLOR_NAMES: Record<Color, string> = {
  0: 'white',
  1: 'red',
  2: 'green',
  3: 'yellow',
  4: 'orange',
  5: 'blue',
}

/** Immutable 54-facelet cube state. Values are colours 0..5. */
export type CubeState = Readonly<Uint8Array>

export const SOLVED: CubeState = Uint8Array.from({ length: 54 }, (_, i) => Math.floor(i / 9))

const AXIS_INDEX = { x: 0, y: 1, z: 2 } as const

/** Which coordinate values along the move's axis are turned. */
function layersFor(family: MoveFamily): ((v: number) => boolean) {
  const { sign } = familyAxis(family)
  // the "outer" side of the face: U/R/F are +1, D/L/B are -1
  const outer = -sign
  if (family === 'x' || family === 'y' || family === 'z') return () => true
  if (family === 'M' || family === 'E' || family === 'S') return (v) => v === 0
  if (family.endsWith('w')) return (v) => v === outer || v === 0
  return (v) => v === outer
}

const PERM_CACHE = new Map<string, Permutation>()

export function movePermutation(move: Move): Permutation {
  const k = `${move.family}${move.amount}`
  let p = PERM_CACHE.get(k)
  if (!p) {
    const { axis, sign } = familyAxis(move.family)
    const inLayer = layersFor(move.family)
    const ai = AXIS_INDEX[axis]
    p = layerPermutation(axis, sign * move.amount, (pos: Vec3) => inLayer(pos[ai]))
    PERM_CACHE.set(k, p)
  }
  return p
}

export function algPermutation(moves: readonly Move[]): Permutation {
  return moves.reduce<Permutation>((acc, m) => compose(acc, movePermutation(m)), IDENTITY)
}

export function applyPermutation(state: CubeState, p: Permutation): CubeState {
  const out = new Uint8Array(54)
  for (let i = 0; i < 54; i++) out[i] = state[p[i]!]!
  return out
}

export function applyMove(state: CubeState, move: Move): CubeState {
  return applyPermutation(state, movePermutation(move))
}

export function applyAlg(state: CubeState, alg: readonly Move[] | string): CubeState {
  const moves = typeof alg === 'string' ? parseAlg(alg) : alg
  return applyPermutation(state, algPermutation(moves))
}

export function statesEqual(a: CubeState, b: CubeState): boolean {
  for (let i = 0; i < 54; i++) if (a[i] !== b[i]) return false
  return true
}

/** Solved in any orientation: every face is a single colour. */
export function isSolved(state: CubeState): boolean {
  for (let f = 0; f < 6; f++) {
    const c = state[f * 9 + 4]
    for (let i = 0; i < 9; i++) if (state[f * 9 + i] !== c) return false
  }
  return true
}

/** Whole-cube orientation, described by the colours on the U and F centres. */
export interface Orientation {
  readonly top: Color
  readonly front: Color
}

export function orientationOf(state: CubeState): Orientation {
  return { top: state[CENTER.U] as Color, front: state[CENTER.F] as Color }
}

export const orientationKey = (o: Orientation) => `${o.top}${o.front}`

/** Colour currently at the centre of each face. */
export function centerColors(state: CubeState): Record<Face, Color> {
  return Object.fromEntries(FACES.map((f) => [f, state[CENTER[f]] as Color])) as Record<Face, Color>
}

/**
 * Relabel stickers so each colour is named after the face whose centre it is
 * currently on. Two states that differ only by a whole-cube rotation become
 * comparable this way, and analysis can work in a fixed frame.
 */
export function relativeToCenters(state: CubeState): CubeState {
  const map = new Uint8Array(6)
  for (let f = 0; f < 6; f++) map[state[f * 9 + 4]!] = f
  return state.map((c) => map[c]!)
}

/** Facelet string in Kociemba format (URFDLB letters), relative to centres. */
export function toFaceletString(state: CubeState): string {
  return Array.from(relativeToCenters(state), (c) => FACES[c]).join('')
}

export function fromFaceletString(s: string): CubeState {
  if (s.length !== 54) throw new Error('Facelet string must have 54 characters')
  return Uint8Array.from(s, (ch) => {
    const i = FACES.indexOf(ch as Face)
    if (i < 0) throw new Error(`Invalid facelet "${ch}"`)
    return i
  })
}

/**
 * Raw serialisation: each sticker as the letter of the face its colour
 * belongs to in the standard scheme (U=white, F=green...). Unlike
 * `toFaceletString` this preserves orientation. Inverse of `fromFaceletString`.
 */
export function serializeState(state: CubeState): string {
  return Array.from(state, (c) => FACES[c]).join('')
}

/**
 * Geometry of a move for rendering/animation: the axis, the signed angle in
 * quarter turns (right-hand rule about +axis), and which cubie positions turn.
 */
export function moveGeometry(move: Move): {
  axis: 'x' | 'y' | 'z'
  quarterTurns: number
  inLayer: (position: Vec3) => boolean
} {
  const { axis, sign } = familyAxis(move.family)
  const pred = layersFor(move.family)
  const ai = AXIS_INDEX[axis]
  return { axis, quarterTurns: sign * move.amount, inLayer: (p) => pred(p[ai]) }
}
