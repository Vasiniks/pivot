import type { Vec3 } from '@pivot/cube-engine'
import type { Homography } from './lattice.ts'
import { cross, dot, matMul, normalize, rotationAngle, type Mat3 } from './math.ts'

/*
 * Camera model: pinhole, principal point at the image centre, camera looking
 * down -z with +y up (image y grows downward). A face lattice's homography
 * maps grid units (one sticker pitch = one cubie) to pixels; decomposing it
 * gives the face's in-plane axes and outward normal in camera space.
 */

export interface Camera {
  width: number
  height: number
  focal: number
}

export interface FaceFrame {
  /** camera-space unit vectors of the grid's i and j directions */
  r1: Vec3
  r2: Vec3
  /** outward normal (toward the camera side) */
  n: Vec3
  /** face centre in camera space, in cubie units */
  t: Vec3
  /** right-handed rotation whose columns are body-aligned axes */
  R: Mat3
}

/** Pixel homography -> normalised camera rays (rows of M = K^-1 H). */
function toCameraRows(H: Homography, cam: Camera): number[] {
  const cx = cam.width / 2, cy = cam.height / 2, f = cam.focal
  const r0 = [0, 1, 2].map((k) => (H[k]! - cx * H[6 + k]!) / f)
  const r1 = [0, 1, 2].map((k) => -(H[3 + k]! - cy * H[6 + k]!) / f)
  const r2 = [0, 1, 2].map((k) => -H[6 + k]!)
  return [...r0, ...r1, ...r2]
}

export function decomposeFace(H: Homography, cam: Camera): FaceFrame | null {
  const M = toCameraRows(H, cam)
  const col = (k: number): Vec3 => [M[k]!, M[3 + k]!, M[6 + k]!]
  const m1 = col(0), m2 = col(1), m3 = col(2)
  const n1 = Math.hypot(...m1), n2 = Math.hypot(...m2)
  if (!n1 || !n2) return null
  let lam = 2 / (n1 + n2)
  if (lam * m3[2] > 0) lam = -lam // face must be in front of the camera (z < 0)
  const a = normalize([m1[0] * lam, m1[1] * lam, m1[2] * lam])
  const b = normalize([m2[0] * lam, m2[1] * lam, m2[2] * lam])
  // symmetric orthonormalisation of the two in-plane axes
  const s = normalize([a[0] + b[0], a[1] + b[1], a[2] + b[2]])
  const d = normalize([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
  const r1: Vec3 = normalize([s[0] + d[0], s[1] + d[1], s[2] + d[2]])
  const r2: Vec3 = normalize([s[0] - d[0], s[1] - d[1], s[2] - d[2]])
  const t: Vec3 = [m3[0] * lam, m3[1] * lam, m3[2] * lam]
  let n = cross(r1, r2)
  let R: Mat3
  if (dot(n, t) > 0) {
    n = [-n[0], -n[1], -n[2]]
    R = [r2[0], r1[0], n[0], r2[1], r1[1], n[1], r2[2], r1[2], n[2]]
  } else {
    R = [r1[0], r2[0], n[0], r1[1], r2[1], n[1], r1[2], r2[2], n[2]]
  }
  return { r1, r2, n, t, R }
}

/**
 * Focal length from one lattice's homography (orthogonal, equal-length grid
 * axes), or null when the face is too frontal for the constraint to be
 * informative.
 */
export function focalFromHomography(H: Homography, cam: { width: number; height: number }): number | null {
  const cx = cam.width / 2, cy = cam.height / 2
  const h = (r: number, c: number) => (r === 0 ? H[c]! - cx * H[6 + c]! : r === 1 ? H[3 + c]! - cy * H[6 + c]! : H[6 + c]!)
  const ests: number[] = []
  const num1 = -(h(0, 0) * h(0, 1) + h(1, 0) * h(1, 1))
  const den1 = h(2, 0) * h(2, 1)
  const num2 = -(h(0, 0) ** 2 + h(1, 0) ** 2 - h(0, 1) ** 2 - h(1, 1) ** 2)
  const den2 = h(2, 0) ** 2 - h(2, 1) ** 2
  // scale-free check that the perspective terms are significant
  const scale = Math.hypot(h(0, 0), h(1, 0), h(0, 1), h(1, 1))
  const persp = Math.hypot(h(2, 0), h(2, 1)) * Math.max(cam.width, cam.height)
  if (persp / scale < 0.02) return null
  if (Math.abs(den1) > 1e-12 && num1 / den1 > 0) ests.push(Math.sqrt(num1 / den1))
  if (Math.abs(den2) > 1e-12 && num2 / den2 > 0) ests.push(Math.sqrt(num2 / den2))
  if (!ests.length) return null
  const f = ests.reduce((x, y) => x + y, 0) / ests.length
  const m = Math.max(cam.width, cam.height)
  return f > 0.3 * m && f < 5 * m ? f : null
}

// ── the 24 proper signed permutation matrices (cube symmetry) ──────────────

export const CUBE_SYMMETRIES: Mat3[] = (() => {
  const out: Mat3[] = []
  const perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]
  for (const p of perms)
    for (let sgn = 0; sgn < 8; sgn++) {
      const m = new Array<number>(9).fill(0)
      for (let r = 0; r < 3; r++) m[r * 3 + p[r]!] = sgn & (1 << r) ? -1 : 1
      const det =
        m[0]! * (m[4]! * m[8]! - m[5]! * m[7]!) - m[1]! * (m[3]! * m[8]! - m[5]! * m[6]!) + m[2]! * (m[3]! * m[7]! - m[4]! * m[6]!)
      if (det > 0) out.push(m as unknown as Mat3)
    }
  return out
})()

/** The symmetry-equivalent of `R` closest to `ref`, and the angle between them. */
export function alignTo(ref: Mat3, R: Mat3): { R: Mat3; angle: number } {
  let best: Mat3 = R, ba = Infinity
  for (const S of CUBE_SYMMETRIES) {
    const C = matMul(R, S)
    const a = rotationAngle(ref, C)
    if (a < ba) { ba = a; best = C }
  }
  return { R: best, angle: ba }
}

/** Nearest rotation to a 3x3 matrix (iterative polar decomposition). */
export function orthonormalize(M: Mat3): Mat3 {
  let X = M
  for (let it = 0; it < 12; it++) {
    // inverse transpose via cofactors
    const [a, b, c, d, e, f, g, h, i] = X
    const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if (Math.abs(det) < 1e-12) break
    const invT: Mat3 = [
      (e * i - f * h) / det, -(d * i - f * g) / det, (d * h - e * g) / det,
      -(b * i - c * h) / det, (a * i - c * g) / det, -(a * h - b * g) / det,
      (b * f - c * e) / det, -(a * f - c * d) / det, (a * e - b * d) / det,
    ]
    X = X.map((v, k) => (v + invT[k]!) / 2) as unknown as Mat3
  }
  return X
}
