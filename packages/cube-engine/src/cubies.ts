import { CORNER_FACELETS, EDGE_FACELETS } from './geometry.ts'
import { SOLVED, relativeToCenters, type CubeState } from './cube.ts'
import { VALID_CENTER_KEYS } from './orientation.ts'

/**
 * Piece-level view of a state, relative to the current centres.
 *  cp[i] = which corner cubie sits in corner slot i, co[i] = its twist (0..2)
 *  ep[i] = which edge cubie sits in edge slot i,   eo[i] = its flip (0..1)
 */
export interface Cubies {
  cp: number[]
  co: number[]
  ep: number[]
  eo: number[]
}

const colorsKey = (cols: number[]) => [...cols].sort().join('')

const SOLVED_CORNER_COLORS = CORNER_FACELETS.map((fs) => fs.map((f) => SOLVED[f]!))
const SOLVED_EDGE_COLORS = EDGE_FACELETS.map((fs) => fs.map((f) => SOLVED[f]!))
const CORNER_BY_KEY = new Map(SOLVED_CORNER_COLORS.map((c, i) => [colorsKey(c), i]))
const EDGE_BY_KEY = new Map(SOLVED_EDGE_COLORS.map((c, i) => [colorsKey(c), i]))

export class InvalidCubeError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'InvalidCubeError'
  }
}

/** Decompose a facelet state into cubies. Throws if a piece does not exist. */
export function toCubies(state: CubeState): Cubies {
  const s = relativeToCenters(state)
  const cp: number[] = []
  const co: number[] = []
  const ep: number[] = []
  const eo: number[] = []
  for (const fs of CORNER_FACELETS) {
    const cols = fs.map((f) => s[f]!)
    const id = CORNER_BY_KEY.get(colorsKey(cols))
    if (id === undefined) throw new InvalidCubeError(`No such corner: colours ${cols.join(',')}`)
    cp.push(id)
    // twist = position of the U/D-coloured sticker (colours 0 or 3)
    co.push(cols.findIndex((c) => c === 0 || c === 3))
  }
  for (const fs of EDGE_FACELETS) {
    const cols = fs.map((f) => s[f]!)
    const id = EDGE_BY_KEY.get(colorsKey(cols))
    if (id === undefined) throw new InvalidCubeError(`No such edge: colours ${cols.join(',')}`)
    ep.push(id)
    eo.push(cols[0] === SOLVED_EDGE_COLORS[id]![0] ? 0 : 1)
  }
  return { cp, co, ep, eo }
}

export function permutationParity(p: readonly number[]): 0 | 1 {
  const seen = new Array<boolean>(p.length).fill(false)
  let parity = 0
  for (let i = 0; i < p.length; i++) {
    if (seen[i]) continue
    let len = 0
    for (let j = i; !seen[j]; j = p[j]!) {
      seen[j] = true
      len++
    }
    parity ^= (len - 1) & 1
  }
  return parity as 0 | 1
}

export interface ValidationResult {
  valid: boolean
  errors: string[]
}

/**
 * Check that a facelet state is reachable on a real 3x3:
 * correct sticker counts, valid centres, every piece present exactly once,
 * corner twist sum = 0 mod 3, edge flip sum = 0 mod 2, matching parities.
 */
export function validate(state: CubeState): ValidationResult {
  const errors: string[] = []
  if (state.length !== 54) return { valid: false, errors: ['State must have 54 facelets'] }

  const counts = new Array(6).fill(0)
  for (const c of state) {
    if (c > 5) return { valid: false, errors: [`Invalid colour id ${c}`] }
    counts[c]++
  }
  counts.forEach((n, c) => {
    if (n !== 9) errors.push(`Colour ${c} appears ${n} times (expected 9)`)
  })

  const centers = [4, 13, 22, 31, 40, 49].map((i) => state[i]!)
  if (new Set(centers).size !== 6) errors.push('Centres are not six distinct colours')
  else if (!VALID_CENTER_KEYS.has(centers.join(''))) errors.push('Centre arrangement is mirrored (impossible colour scheme)')
  if (errors.length) return { valid: false, errors }

  let cubies: Cubies
  try {
    cubies = toCubies(state)
  } catch (e) {
    return { valid: false, errors: [(e as Error).message] }
  }
  if (new Set(cubies.cp).size !== 8) errors.push('A corner piece appears more than once')
  if (new Set(cubies.ep).size !== 12) errors.push('An edge piece appears more than once')
  if (errors.length) return { valid: false, errors }

  if (cubies.co.reduce((a, b) => a + b, 0) % 3 !== 0) errors.push('Twisted corner (corner orientation sum not divisible by 3)')
  if (cubies.eo.reduce((a, b) => a + b, 0) % 2 !== 0) errors.push('Flipped edge (edge orientation parity is odd)')
  if (permutationParity(cubies.cp) !== permutationParity(cubies.ep)) errors.push('Permutation parity mismatch (two pieces swapped)')
  return { valid: errors.length === 0, errors }
}
