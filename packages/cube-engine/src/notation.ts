import type { Axis } from './geometry.ts'

/**
 * Move families in WCA-style notation.
 *  - face turns:   U D R L F B
 *  - wide turns:   Uw Dw Rw Lw Fw Bw (also written u d r l f b)
 *  - slice turns:  M E S
 *  - rotations:    x y z
 */
export const FACE_FAMILIES = ['U', 'D', 'R', 'L', 'F', 'B'] as const
export const WIDE_FAMILIES = ['Uw', 'Dw', 'Rw', 'Lw', 'Fw', 'Bw'] as const
export const SLICE_FAMILIES = ['M', 'E', 'S'] as const
export const ROTATION_FAMILIES = ['x', 'y', 'z'] as const

export type FaceFamily = (typeof FACE_FAMILIES)[number]
export type WideFamily = (typeof WIDE_FAMILIES)[number]
export type SliceFamily = (typeof SLICE_FAMILIES)[number]
export type RotationFamily = (typeof ROTATION_FAMILIES)[number]
export type MoveFamily = FaceFamily | WideFamily | SliceFamily | RotationFamily

/**
 * Signed number of quarter turns, in the family's clockwise sense.
 * 1 = R, -1 = R', 2 = R2, -2 = R2' (kept distinct: the physical direction of a
 * half turn matters for recording and execution analysis, not for state).
 */
export type Amount = 1 | -1 | 2 | -2

export interface Move {
  readonly family: MoveFamily
  readonly amount: Amount
}

export type MoveKind = 'face' | 'wide' | 'slice' | 'rotation'

export function moveKind(family: MoveFamily): MoveKind {
  if ((ROTATION_FAMILIES as readonly string[]).includes(family)) return 'rotation'
  if ((SLICE_FAMILIES as readonly string[]).includes(family)) return 'slice'
  if (family.endsWith('w')) return 'wide'
  return 'face'
}

/** Whole-cube rotations are never layer turns. */
export const isRotation = (m: Move) => moveKind(m.family) === 'rotation'

/** Axis a family turns about, and the sign of its clockwise direction. */
export function familyAxis(family: MoveFamily): { axis: Axis; sign: 1 | -1 } {
  const base = family[0]!
  switch (base) {
    case 'R': case 'r': case 'x':
      return { axis: 'x', sign: -1 }
    case 'L': case 'l': case 'M':
      return { axis: 'x', sign: 1 }
    case 'U': case 'u': case 'y':
      return { axis: 'y', sign: -1 }
    case 'D': case 'd': case 'E':
      return { axis: 'y', sign: 1 }
    case 'F': case 'f': case 'S': case 'z':
      return { axis: 'z', sign: -1 }
    case 'B': case 'b':
      return { axis: 'z', sign: 1 }
  }
  throw new Error(`Unknown family ${family}`)
}

const LOWER_WIDE: Record<string, WideFamily> = { u: 'Uw', d: 'Dw', r: 'Rw', l: 'Lw', f: 'Fw', b: 'Bw' }
const ALL_FAMILIES = new Set<string>([...FACE_FAMILIES, ...WIDE_FAMILIES, ...SLICE_FAMILIES, ...ROTATION_FAMILIES])

export class NotationError extends Error {
  readonly position: number
  constructor(message: string, position: number) {
    super(message)
    this.name = 'NotationError'
    this.position = position
  }
}

const TOKEN = /([UDRLFBudrlfbMESxyz]w?)(2|3)?('?)/y

/**
 * Parse an algorithm string into moves. Accepts whitespace, parentheses
 * (ignored, they only group for readability) and `//` line comments.
 * Lowercase face letters are normalised to wide moves (r -> Rw).
 */
export function parseAlg(input: string): Move[] {
  const src = input.replace(/\/\/[^\n]*/g, (m) => ' '.repeat(m.length))
  const moves: Move[] = []
  let i = 0
  while (i < src.length) {
    const ch = src[i]!
    if (/\s|\(|\)/.test(ch)) {
      i++
      continue
    }
    TOKEN.lastIndex = i
    const m = TOKEN.exec(src)
    if (!m) throw new NotationError(`Unexpected "${ch}" at ${i}`, i)
    let fam = m[1]!
    if (fam.length === 2 && fam[0] !== fam[0]!.toUpperCase()) {
      throw new NotationError(`"${fam}" is not valid; use ${fam[0]!.toUpperCase()}w or ${fam[0]}`, i)
    }
    if (LOWER_WIDE[fam]) fam = LOWER_WIDE[fam]!
    if (!ALL_FAMILIES.has(fam)) throw new NotationError(`Unknown move "${fam}"`, i)
    const n = m[2] === '2' ? 2 : m[2] === '3' ? 3 : 1
    const prime = m[3] === "'"
    let amount: number = n === 3 ? -1 : n
    if (prime) amount = -amount
    moves.push({ family: fam as MoveFamily, amount: amount as Amount })
    i = TOKEN.lastIndex
    // a move must be followed by a separator or another move start
  }
  return moves
}

export function formatMove(m: Move): string {
  const suffix = m.amount === 1 ? '' : m.amount === -1 ? "'" : m.amount === 2 ? '2' : "2'"
  return m.family + suffix
}

export const formatAlg = (moves: readonly Move[]) => moves.map(formatMove).join(' ')

export const invertMove = (m: Move): Move => ({ family: m.family, amount: -m.amount as Amount })

export const invertAlg = (moves: readonly Move[]): Move[] => [...moves].reverse().map(invertMove)

/** Net quarter turns modulo 4 as a normalised amount, or null if identity. */
function normaliseQuarterTurns(q: number, preferPrime = false): Amount | null {
  const r = ((q % 4) + 4) % 4
  if (r === 0) return null
  if (r === 1) return 1
  if (r === 3) return -1
  return preferPrime ? -2 : 2
}

/**
 * Merge adjacent moves of the same family (R R -> R2, R R' -> nothing).
 * Does not reorder commuting moves; that is a solver concern.
 */
export function simplify(moves: readonly Move[]): Move[] {
  const out: Move[] = []
  for (const m of moves) {
    const last = out[out.length - 1]
    if (last && last.family === m.family) {
      out.pop()
      const merged = normaliseQuarterTurns(last.amount + m.amount)
      if (merged !== null) out.push({ family: m.family, amount: merged })
    } else {
      out.push(m)
    }
  }
  return out
}

export type Metric = 'HTM' | 'QTM' | 'STM' | 'ETM'

/**
 * Move count in a metric.
 *  HTM: face/wide turn = 1, slice = 2, rotation = 0
 *  QTM: quarter turns, half turn = 2, slice doubled, rotation = 0
 *  STM: any layer turn (incl. slice) = 1, rotation = 0
 *  ETM: every executed action including rotations = 1
 */
export function countMoves(moves: readonly Move[], metric: Metric = 'HTM'): number {
  let n = 0
  for (const m of moves) {
    const kind = moveKind(m.family)
    const quarters = Math.abs(m.amount)
    switch (metric) {
      case 'ETM':
        n += 1
        break
      case 'STM':
        n += kind === 'rotation' ? 0 : 1
        break
      case 'HTM':
        n += kind === 'rotation' ? 0 : kind === 'slice' ? 2 : 1
        break
      case 'QTM':
        n += kind === 'rotation' ? 0 : quarters * (kind === 'slice' ? 2 : 1)
        break
    }
  }
  return n
}
