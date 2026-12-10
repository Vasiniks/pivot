import type { Vec3 } from '@pivot/cube-engine'
import type { Homography } from './lattice.ts'
import { cross, dot, matMul, matVec, normalize, rotationAngle, type Mat3 } from './math.ts'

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

// ── joint body pose from all faces ────────────────────────────────────────

export interface FaceAxes {
  H: Homography
  /** signed body axes (unit, body coordinates) of the grid's i and j directions */
  bi: Vec3
  bj: Vec3
  weight: number
}

/** Local image Jacobian of a homography at grid (0, 0), and that point's pixel position. */
export function jacobianAtCentre(H: Homography): { J: [number, number, number, number]; x: number; y: number } {
  const W = H[8]!
  const X = H[2]!, Y = H[5]!
  return {
    J: [(H[0]! * W - X * H[6]!) / (W * W), (H[1]! * W - X * H[7]!) / (W * W), (H[3]! * W - Y * H[6]!) / (W * W), (H[4]! * W - Y * H[7]!) / (W * W)],
    x: X / W,
    y: Y / W,
  }
}

export function rodrigues(w: Vec3): Mat3 {
  const th = Math.hypot(w[0], w[1], w[2])
  if (th < 1e-12) return [1, 0, 0, 0, 1, 0, 0, 0, 1]
  const k = [w[0] / th, w[1] / th, w[2] / th]
  const c = Math.cos(th), s = Math.sin(th), v = 1 - c
  return [
    c + k[0]! * k[0]! * v, k[0]! * k[1]! * v - k[2]! * s, k[0]! * k[2]! * v + k[1]! * s,
    k[1]! * k[0]! * v + k[2]! * s, c + k[1]! * k[1]! * v, k[1]! * k[2]! * v - k[0]! * s,
    k[2]! * k[0]! * v - k[1]! * s, k[2]! * k[1]! * v + k[0]! * s, c + k[2]! * k[2]! * v,
  ]
}

/**
 * Refine the body rotation (camera <- body) so that every face's grid steps
 * match the local perspective projection of its two body axes:
 *   J_f e_i ≈ k_f · A_f · B · b_i,   A_f = [[1, 0, ax], [0, -1, ay]]
 * with (ax, ay) the face point's normalised image offset and k_f = f / depth.
 * Gauss–Newton over a rotation increment, closed-form scales.
 */
export function refineBody(B0: Mat3, faces: readonly FaceAxes[], cam: Camera, iterations = 8): { B: Mat3; rms: number } {
  let B = B0
  const data = faces.map((f) => {
    const { J, x, y } = jacobianAtCentre(f.H)
    return { m: [[J[0], J[2]], [J[1], J[3]]] as [number, number][], b: [f.bi, f.bj], ax: (x - cam.width / 2) / cam.focal, ay: (y - cam.height / 2) / cam.focal, w: f.weight }
  })
  const projA = (ax: number, ay: number, p: Vec3): [number, number] => [p[0] + ax * p[2], -p[1] + ay * p[2]]
  let rms = 0
  for (let it = 0; it < iterations; it++) {
    const N = [0, 0, 0, 0, 0, 0, 0, 0, 0]
    const g = [0, 0, 0]
    let se = 0, sn = 0
    for (const d of data) {
      const ps = d.b.map((b) => matVec(B, b))
      const qs = ps.map((p) => projA(d.ax, d.ay, p))
      let num = 0, den = 0
      for (let a = 0; a < 2; a++) { num += d.m[a]![0] * qs[a]![0] + d.m[a]![1] * qs[a]![1]; den += qs[a]![0] ** 2 + qs[a]![1] ** 2 }
      const k = den > 0 ? num / den : 0
      const norm = Math.max(1e-9, Math.hypot(...d.m[0]!) + Math.hypot(...d.m[1]!)) / 2
      for (let a = 0; a < 2; a++) {
        const p = ps[a]!
        // d(B b)/dω = -[p]x  =>  d(A p)/dω for the three ω components
        // derivative of p = B b wrt the rotation increment ω_c is e_c × p
        const dcols = [cross([1, 0, 0], p), cross([0, 1, 0], p), cross([0, 0, 1], p)]
        const r = [d.m[a]![0] - k * qs[a]![0], d.m[a]![1] - k * qs[a]![1]].map((v) => v / norm)
        const Jr = dcols.map((dc) => projA(d.ax, d.ay, dc).map((v) => (k * v) / norm))
        for (let u = 0; u < 2; u++) {
          se += d.w * r[u]! ** 2
          sn += d.w
          for (let c1 = 0; c1 < 3; c1++) {
            g[c1]! += d.w * Jr[c1]![u]! * r[u]!
            for (let c2 = 0; c2 < 3; c2++) N[c1 * 3 + c2]! += d.w * Jr[c1]![u]! * Jr[c2]![u]!
          }
        }
      }
    }
    rms = Math.sqrt(se / Math.max(1, sn))
    for (let c = 0; c < 3; c++) N[c * 4]! += 1e-6
    const det =
      N[0]! * (N[4]! * N[8]! - N[5]! * N[7]!) - N[1]! * (N[3]! * N[8]! - N[5]! * N[6]!) + N[2]! * (N[3]! * N[7]! - N[4]! * N[6]!)
    if (Math.abs(det) < 1e-15) break
    // solve N ω = g (Cramer)
    const solve3 = (col: number) => {
      const M = [...N]
      for (let r = 0; r < 3; r++) M[r * 3 + col] = g[r]!
      return (M[0]! * (M[4]! * M[8]! - M[5]! * M[7]!) - M[1]! * (M[3]! * M[8]! - M[5]! * M[6]!) + M[2]! * (M[3]! * M[7]! - M[4]! * M[6]!)) / det
    }
    const w: Vec3 = [solve3(0), solve3(1), solve3(2)]
    B = orthonormalize(matMul(rodrigues(w), B))
    if (Math.hypot(...w) < 1e-6) break
  }
  return { B, rms }
}

/**
 * Image-space agreement of a face lattice with a body pose: the predicted
 * directions of the body axes at the face's image position (local
 * perspective) against the lattice's measured grid directions. Returns the
 * best axis association and the larger of the two direction errors (radians).
 * Precise even when the face's own 3D normal is poorly determined.
 */
export function faceAgreement(
  H: Homography,
  B: Mat3,
  cam: Camera,
  /** fixed association (from the face's 3D frame); 2D-only association is ambiguous for some views */
  assoc?: { bi: Vec3; bj: Vec3 },
): { bi: Vec3; bj: Vec3; err: number } {
  const { J, x, y } = jacobianAtCentre(H)
  const ax = (x - cam.width / 2) / cam.focal, ay = (y - cam.height / 2) / cam.focal
  const u: [number, number] = [J[0], J[2]]
  const v: [number, number] = [J[1], J[3]]
  const dirs = [0, 1, 2].map((k) => {
    const p: Vec3 = [B[k]!, B[3 + k]!, B[6 + k]!]
    return [p[0] + ax * p[2], -p[1] + ay * p[2]] as [number, number]
  })
  const ang = (a: [number, number], b: [number, number]) => {
    const c = (a[0] * b[0] + a[1] * b[1]) / (Math.hypot(...a) * Math.hypot(...b) || 1)
    return Math.acos(Math.max(-1, Math.min(1, c)))
  }
  if (assoc) {
    const pick = (b: Vec3): [number, number] => {
      const k = b[0] ? 0 : b[1] ? 1 : 2
      const s = b[k]!
      return [s * dirs[k]![0], s * dirs[k]![1]]
    }
    return { ...assoc, err: Math.max(ang(u, pick(assoc.bi)), ang(v, pick(assoc.bj))) }
  }
  let best = { bi: [1, 0, 0] as Vec3, bj: [0, 1, 0] as Vec3, err: Infinity }
  for (let k1 = 0; k1 < 3; k1++)
    for (let k2 = 0; k2 < 3; k2++) {
      if (k1 === k2) continue
      for (const s1 of [1, -1])
        for (const s2 of [1, -1]) {
          const d1: [number, number] = [s1 * dirs[k1]![0], s1 * dirs[k1]![1]]
          const d2: [number, number] = [s2 * dirs[k2]![0], s2 * dirs[k2]![1]]
          const err = Math.max(ang(u, d1), ang(v, d2))
          if (err < best.err) {
            const bi: [number, number, number] = [0, 0, 0]
            const bj: [number, number, number] = [0, 0, 0]
            bi[k1] = s1
            bj[k2] = s2
            best = { bi, bj, err }
          }
        }
    }
  return best
}

/**
 * Camera-space position of a lattice's grid point (0, 0), from the fitted
 * body pose: depth from the local projection scale (pixels per cubie at that
 * point), lateral position from the pixel position.
 */
export function gridPoint(H: Homography, B: Mat3, bi: Vec3, bj: Vec3, cam: Camera): { P: Vec3; pitchPx: number } {
  const { J, x, y } = jacobianAtCentre(H)
  const ax = (x - cam.width / 2) / cam.focal, ay = (y - cam.height / 2) / cam.focal
  const q = [bi, bj].map((b) => {
    const p = matVec(B, b)
    return [p[0] + ax * p[2], -p[1] + ay * p[2]]
  })
  const m = [[J[0], J[2]], [J[1], J[3]]]
  let num = 0, den = 0
  for (let a = 0; a < 2; a++) { num += m[a]![0]! * q[a]![0]! + m[a]![1]! * q[a]![1]!; den += q[a]![0]! ** 2 + q[a]![1]! ** 2 }
  const k = num / den // = f / depth
  const depth = cam.focal / k
  return { P: [ax * depth, -ay * depth, -depth], pitchPx: (Math.hypot(J[0], J[2]) + Math.hypot(J[1], J[3])) / 2 }
}

export function projectPoint(P: Vec3, cam: Camera): [number, number] {
  return [cam.width / 2 + (cam.focal * P[0]) / -P[2], cam.height / 2 - (cam.focal * P[1]) / -P[2]]
}
