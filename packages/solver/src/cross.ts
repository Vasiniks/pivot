import {
  EDGE_FACELETS,
  FACE_FAMILIES,
  invert,
  movePermutation,
  orientationOf,
  reorient,
  toCubies,
  type Color,
  type CubeState,
  type FaceFamily,
  type Move,
} from '@pivot/cube-engine'

/*
 * Optimal cross solver.
 *
 * The cross is the four edges around one centre. Each edge is tracked as
 * (slot 0..11, flip 0..1) = 24 values; the joint state is encoded in
 * 24^4 = 331,776 cells. A breadth-first search from the solved cross fills an
 * exact distance table (HTM, face turns only), then iterative deepening
 * enumerates every shortest solution. Distances are exact, not heuristic.
 *
 * The solver always solves the cross on D; other colours are handled by
 * reorienting the state first, and the rotation is reported with the result.
 */

const FACE_MOVES: Move[] = FACE_FAMILIES.flatMap((family: FaceFamily) =>
  ([1, 2, -1] as const).map((amount) => ({ family, amount })),
)

/** edgeMove[m][slot*2+flip] -> slot*2+flip after move m */
const edgeMove: Uint8Array[] = FACE_MOVES.map((m) => {
  const inv = invert(movePermutation(m))
  const table = new Uint8Array(24)
  for (let s = 0; s < 12; s++) {
    for (let f = 0; f < 2; f++) {
      const dest = inv[EDGE_FACELETS[s]![f]!]!
      const s2 = EDGE_FACELETS.findIndex((fs) => fs.includes(dest))
      const f2 = EDGE_FACELETS[s2]!.indexOf(dest)
      table[s * 2 + f] = s2 * 2 + f2
    }
  }
  return table
})

// Cross edges are cubies DR, DF, DL, DB (indices 4..7), solved in slots 4..7 with flip 0.
const CROSS_EDGES = [4, 5, 6, 7]
const encode = (e: readonly number[]) => ((e[0]! * 24 + e[1]!) * 24 + e[2]!) * 24 + e[3]!
const SOLVED_CODE = encode(CROSS_EDGES.map((c) => c * 2))

let distTable: Uint8Array | null = null

function table(): Uint8Array {
  if (distTable) return distTable
  const dist = new Uint8Array(24 ** 4).fill(255)
  dist[SOLVED_CODE] = 0
  let frontier = [SOLVED_CODE]
  let depth = 0
  while (frontier.length) {
    const next: number[] = []
    for (const code of frontier) {
      const e = [Math.floor(code / 13824), Math.floor(code / 576) % 24, Math.floor(code / 24) % 24, code % 24]
      for (const mt of edgeMove) {
        const n = encode(e.map((v) => mt[v]!))
        if (dist[n] === 255) {
          dist[n] = depth + 1
          next.push(n)
        }
      }
    }
    frontier = next
    depth++
  }
  distTable = dist
  return dist
}

const AXIS: Record<string, number> = { U: 0, D: 0, R: 1, L: 1, F: 2, B: 2 }
const FACE_ORDER: Record<string, number> = { U: 0, D: 1, R: 0, L: 1, F: 0, B: 1 }

/** Skip redundant sequences: same face twice, or opposite faces in the non-canonical order. */
function allowed(prev: FaceFamily | null, next: FaceFamily): boolean {
  if (!prev) return true
  if (prev === next) return false
  if (AXIS[prev] === AXIS[next] && FACE_ORDER[prev]! > FACE_ORDER[next]!) return false
  return true
}

export interface CrossSolution {
  crossColor: Color
  /** Whole-cube rotation applied before the moves (empty if the cross colour is already on D). */
  rotation: readonly Move[]
  /** Optimal move count (HTM). */
  length: number
  /** All optimal solutions found, up to the limit, in the rotated frame. */
  solutions: Move[][]
}

/** Edge (slot, flip) codes of the cross edges, for a state already oriented with the cross colour on D. */
function crossEdges(oriented: CubeState): number[] {
  const { ep, eo } = toCubies(oriented)
  return CROSS_EDGES.map((cubie) => {
    const slot = ep.indexOf(cubie)
    return slot * 2 + eo[slot]!
  })
}

/** Rotation that brings `crossColor` to D while keeping as much of the current orientation as possible. */
function orientForCross(state: CubeState, crossColor: Color): CubeState {
  const o = orientationOf(state)
  const top = ((crossColor + 3) % 6) as Color
  if (o.top === top) return state
  // keep the current front if it is not on the cross axis, else pick a neighbour
  const onAxis = (c: Color) => c === top || c === crossColor
  const candidates = [o.front, o.top, ...([0, 1, 2, 3, 4, 5] as Color[])]
  const front = candidates.find((c) => !onAxis(c))!
  return reorient(state, { top, front })
}

/** Exact optimal cross length for a colour, without enumerating solutions. */
export function crossDistance(state: CubeState, crossColor: Color): number {
  return table()[encode(crossEdges(orientForCross(state, crossColor)))]!
}

export function solveCross(state: CubeState, crossColor: Color, limit = 12): CrossSolution {
  const oriented = orientForCross(state, crossColor)
  const dist = table()
  const start = crossEdges(oriented)
  const length = dist[encode(start)]!
  const solutions: Move[][] = []
  const path: Move[] = []

  const search = (e: number[], depth: number, prev: FaceFamily | null) => {
    if (solutions.length >= limit) return
    if (depth === 0) {
      if (encode(e) === SOLVED_CODE) solutions.push([...path])
      return
    }
    for (let mi = 0; mi < FACE_MOVES.length; mi++) {
      const m = FACE_MOVES[mi]!
      if (!allowed(prev, m.family as FaceFamily)) continue
      const mt = edgeMove[mi]!
      const n = e.map((v) => mt[v]!)
      if (dist[encode(n)]! > depth - 1) continue
      path.push(m)
      search(n, depth - 1, m.family as FaceFamily)
      path.pop()
    }
  }
  search(start, length, null)

  const before = orientationOf(state)
  const after = orientationOf(oriented)
  const rotation = before.top === after.top && before.front === after.front ? [] : rotationBetween(state, oriented)
  return { crossColor, rotation, length, solutions }
}

/** A shortest x/y/z rotation sequence taking the orientation of `a` to that of `b`. */
function rotationBetween(a: CubeState, b: CubeState): Move[] {
  const target = orientationOf(b)
  const rots: Move[] = (['x', 'y', 'z'] as const).flatMap((family) => ([1, 2, -1] as const).map((amount) => ({ family, amount })))
  const matches = (s: CubeState) => {
    const o = orientationOf(s)
    return o.top === target.top && o.front === target.front
  }
  for (const r1 of rots) {
    if (matches(reorientBy(a, [r1]))) return [r1]
  }
  for (const r1 of rots) for (const r2 of rots) if (matches(reorientBy(a, [r1, r2]))) return [r1, r2]
  throw new Error('No rotation found')
}

function reorientBy(s: CubeState, moves: Move[]): CubeState {
  let out = s
  for (const m of moves) {
    const p = movePermutation(m)
    out = Uint8Array.from({ length: 54 }, (_, i) => out[p[i]!]!)
  }
  return out
}
