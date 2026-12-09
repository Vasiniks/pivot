import { SOLVED, applyAlg, orientationKey, orientationOf, type CubeState, type Orientation } from './cube.ts'
import { parseAlg, type Move } from './notation.ts'
import { CENTER } from './geometry.ts'

/**
 * The 24 whole-cube orientations, each paired with a canonical rotation
 * sequence that produces it from the standard orientation (white U, green F).
 */
const ROTATION_PREFIXES = ['', 'z', 'z2', "z'", 'x', "x'"]
const ROTATION_SUFFIXES = ['', 'y', 'y2', "y'"]

export interface OrientationEntry {
  readonly orientation: Orientation
  readonly rotation: readonly Move[]
  readonly centers: string
}

export const ORIENTATIONS: readonly OrientationEntry[] = ROTATION_PREFIXES.flatMap((pre) =>
  ROTATION_SUFFIXES.map((suf) => {
    const rotation = parseAlg(`${pre} ${suf}`)
    const s = applyAlg(SOLVED, rotation)
    return {
      orientation: orientationOf(s),
      rotation,
      centers: Object.values(CENTER).map((i) => s[i]).join(''),
    }
  }),
)

export const VALID_CENTER_KEYS = new Set(ORIENTATIONS.map((o) => o.centers))

const BY_KEY = new Map(ORIENTATIONS.map((o) => [orientationKey(o.orientation), o]))

/** Rotation sequence taking the standard orientation to `o`. */
export function rotationTo(o: Orientation): readonly Move[] {
  const e = BY_KEY.get(orientationKey(o))
  if (!e) throw new Error(`Impossible orientation top=${o.top} front=${o.front}`)
  return e.rotation
}

/** Rotate a state (any orientation) so that it has orientation `target`. */
export function reorient(state: CubeState, target: Orientation): CubeState {
  // undo current orientation, then apply target
  const current = BY_KEY.get(orientationKey(orientationOf(state)))
  if (!current) throw new Error('State has an invalid centre arrangement')
  const undo = [...current.rotation].reverse().map((m) => ({ family: m.family, amount: -m.amount }) as Move)
  return applyAlg(applyAlg(state, undo), rotationTo(target))
}
