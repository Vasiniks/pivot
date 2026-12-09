/**
 * Facelet geometry for a 3x3 cube.
 *
 * Every sticker ("facelet") is identified by an index 0..53, laid out face by
 * face in the order U, R, F, D, L, B (Kociemba order), 9 per face, row-major
 * as seen when looking straight at that face in the standard net:
 *
 *              U0 U1 U2
 *              U3 U4 U5
 *              U6 U7 U8
 *   L0 L1 L2   F0 F1 F2   R0 R1 R2   B0 B1 B2
 *   L3 L4 L5   F3 F4 F5   R3 R4 R5   B3 B4 B5
 *   L6 L7 L8   F6 F7 F8   R6 R7 R8   B6 B7 B8
 *              D0 D1 D2
 *              D3 D4 D5
 *              D6 D7 D8
 *
 * Each facelet also has a 3D position (cubie coordinates in {-1,0,1}^3) and an
 * outward normal. Axes: +x = R, +y = U, +z = F. All move permutations are
 * derived from rotating these coordinates, so there are no hand-written
 * permutation tables to get wrong.
 */

export type Vec3 = readonly [number, number, number]

export const FACES = ['U', 'R', 'F', 'D', 'L', 'B'] as const
export type Face = (typeof FACES)[number]

export const FACE_NORMALS: Record<Face, Vec3> = {
  U: [0, 1, 0],
  R: [1, 0, 0],
  F: [0, 0, 1],
  D: [0, -1, 0],
  L: [-1, 0, 0],
  B: [0, 0, -1],
}

export interface FaceletGeometry {
  readonly index: number
  readonly face: Face
  readonly position: Vec3
  readonly normal: Vec3
}

function faceletPosition(face: Face, r: number, c: number): Vec3 {
  switch (face) {
    case 'U':
      return [c - 1, 1, r - 1]
    case 'R':
      return [1, 1 - r, 1 - c]
    case 'F':
      return [c - 1, 1 - r, 1]
    case 'D':
      return [c - 1, -1, 1 - r]
    case 'L':
      return [-1, 1 - r, c - 1]
    case 'B':
      return [1 - c, 1 - r, -1]
  }
}

export const FACELETS: readonly FaceletGeometry[] = FACES.flatMap((face, f) =>
  Array.from({ length: 9 }, (_, i) => ({
    index: f * 9 + i,
    face,
    position: faceletPosition(face, Math.floor(i / 3), i % 3),
    normal: FACE_NORMALS[face],
  })),
)

const key = (p: Vec3, n: Vec3) => `${p.join(',')}|${n.join(',')}`
const FACELET_BY_KEY = new Map(FACELETS.map((f) => [key(f.position, f.normal), f.index]))

export function faceletAt(position: Vec3, normal: Vec3): number {
  const idx = FACELET_BY_KEY.get(key(position, normal))
  if (idx === undefined) throw new Error(`No facelet at ${key(position, normal)}`)
  return idx
}

export type Axis = 'x' | 'y' | 'z'

/** Rotate an integer vector by quarterTurns * 90deg about an axis (right-hand rule). */
export function rotateVec(v: Vec3, axis: Axis, quarterTurns: number): Vec3 {
  const q = ((quarterTurns % 4) + 4) % 4
  let [x, y, z] = v
  for (let i = 0; i < q; i++) {
    // +90deg about axis: cos=0, sin=1
    if (axis === 'x') [y, z] = [-z, y]
    else if (axis === 'y') [x, z] = [z, -x]
    else [x, y] = [-y, x]
  }
  // normalise -0 to 0 so keys compare equal
  return [x + 0, y + 0, z + 0]
}

/**
 * A facelet permutation `p` acts on a state as `next[i] = prev[p[i]]`.
 */
export type Permutation = Uint8Array

export const IDENTITY: Permutation = Uint8Array.from({ length: 54 }, (_, i) => i)

/**
 * Build the permutation produced by rotating every facelet whose position
 * satisfies `inLayer` by `quarterTurns` about `axis`.
 */
export function layerPermutation(
  axis: Axis,
  quarterTurns: number,
  inLayer: (p: Vec3) => boolean,
): Permutation {
  const perm = Uint8Array.from(IDENTITY)
  for (const f of FACELETS) {
    if (!inLayer(f.position)) continue
    const dest = faceletAt(rotateVec(f.position, axis, quarterTurns), rotateVec(f.normal, axis, quarterTurns))
    perm[dest] = f.index
  }
  return perm
}

/** Compose permutations: result applies `a` first, then `b`. */
export function compose(a: Permutation, b: Permutation): Permutation {
  const out = new Uint8Array(54)
  for (let i = 0; i < 54; i++) out[i] = a[b[i]!]!
  return out
}

export function invert(p: Permutation): Permutation {
  const out = new Uint8Array(54)
  for (let i = 0; i < 54; i++) out[p[i]!] = i
  return out
}

/** Centre facelet index of each face. */
export const CENTER: Record<Face, number> = { U: 4, R: 13, F: 22, D: 31, L: 40, B: 49 }

/**
 * Corner and edge cubies as ordered facelet triples/pairs.
 * Corners list the U/D facelet first, then the other two clockwise as seen
 * from outside the corner. Edges list the U/D facelet first, else the F/B one.
 * Order of cubies follows Kociemba: URF UFL ULB UBR DFR DLF DBL DRB,
 * and UR UF UL UB DR DF DL DB FR FL BL BR.
 */
const det = (a: Vec3, b: Vec3, c: Vec3) =>
  a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])

function cubieFacelets(pos: Vec3): number[] {
  const normals: Vec3[] = []
  if (pos[1] !== 0) normals.push([0, pos[1], 0])
  if (pos[2] !== 0) normals.push([0, 0, pos[2]])
  if (pos[0] !== 0) normals.push([pos[0], 0, 0])
  if (normals.length === 3) {
    const [a, b, c] = normals as [Vec3, Vec3, Vec3]
    if (det(a, b, c) !== -1) normals.splice(1, 2, c, b)
  }
  return normals.map((n) => faceletAt(pos, n))
}

const CORNER_POSITIONS: Vec3[] = [
  [1, 1, 1], [-1, 1, 1], [-1, 1, -1], [1, 1, -1],
  [1, -1, 1], [-1, -1, 1], [-1, -1, -1], [1, -1, -1],
]
const EDGE_POSITIONS: Vec3[] = [
  [1, 1, 0], [0, 1, 1], [-1, 1, 0], [0, 1, -1],
  [1, -1, 0], [0, -1, 1], [-1, -1, 0], [0, -1, -1],
  [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1],
]

export const CORNER_NAMES = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'] as const
export const EDGE_NAMES = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'] as const

export const CORNER_FACELETS: readonly (readonly [number, number, number])[] = CORNER_POSITIONS.map(
  (p) => cubieFacelets(p) as [number, number, number],
)
export const EDGE_FACELETS: readonly (readonly [number, number])[] = EDGE_POSITIONS.map(
  (p) => cubieFacelets(p) as [number, number],
)
export { CORNER_POSITIONS, EDGE_POSITIONS }
