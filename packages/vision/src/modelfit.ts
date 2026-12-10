import type { Vec3 } from '@pivot/cube-engine'
import type { RGBAImage } from './image.ts'
import { cross, dot, matMul, matVec, normalize, type Mat3 } from './math.ts'
import { rodrigues, type Camera } from './pose.ts'

/*
 * Model-based pose refinement (edge alignment). The cube model's edges, the
 * face outlines and the piece boundaries, are projected with the current
 * pose; from points along them we search perpendicular to the edge for the
 * strongest colour change and solve, by robust Gauss-Newton, for the small
 * rotation and translation that best moves the model edges onto the image
 * edges.
 *
 * It needs no isolated stickers, so it keeps working where sticker grouping
 * fails: stickerless cubes whose same-coloured pieces merge, a solved cube,
 * fingers over part of the cube. Points on a layer that is mid-turn, or under
 * a finger, find no consistent edge and are down-weighted (Tukey), so the
 * rigid part of the cube decides the pose.
 */

export interface CubePose {
  /** body axes in camera space (columns) */
  B: Mat3
  /** cube centre in camera space (cubie units; the cube spans ±1.5) */
  c: Vec3
}

export interface ModelFitResult extends CubePose {
  /** sample points considered / with an edge found / inliers after the final iteration */
  points: number
  found: number
  inliers: number
  /** RMS residual of inliers, px */
  rms: number
  /** mean projected pitch (one cubie), px */
  pitchPx: number
}

export interface ModelFitOptions {
  /** search radius per iteration, as a fraction of the cubie pitch */
  radii?: readonly number[]
  /** minimum colour step (sum of |ΔR|+|ΔG|+|ΔB| across 2 px) for an edge */
  minStep?: number
}

const AXES: Vec3[] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]

function inPlane(a: Vec3): [Vec3, Vec3] {
  if (a[0]) return [[0, 1, 0], [0, 0, 1]]
  if (a[1]) return [[1, 0, 0], [0, 0, 1]]
  return [[1, 0, 0], [0, 1, 0]]
}

interface EdgePoint {
  /** body coordinates */
  p: Vec3
  /** body direction of the edge line */
  d: Vec3
}

/** Model edge points of every face: 4 + 4 grid lines per face, sampled every quarter cubie. */
function modelPoints(): { axis: Vec3; pts: EdgePoint[] }[] {
  return AXES.map((a) => {
    const [u, v] = inPlane(a)
    const pts: EdgePoint[] = []
    for (const k of [-1.5, -0.5, 0.5, 1.5])
      for (let s = -1.375; s <= 1.3751; s += 0.25) {
        pts.push({ p: [1.5 * a[0] + k * u[0] + s * v[0], 1.5 * a[1] + k * u[1] + s * v[1], 1.5 * a[2] + k * u[2] + s * v[2]], d: v })
        pts.push({ p: [1.5 * a[0] + s * u[0] + k * v[0], 1.5 * a[1] + s * u[1] + k * v[1], 1.5 * a[2] + s * u[2] + k * v[2]], d: u })
      }
    return { axis: a, pts }
  })
}
const MODEL = modelPoints()

function project(P: Vec3, cam: Camera): [number, number] {
  return [cam.width / 2 - (cam.focal * P[0]) / P[2], cam.height / 2 + (cam.focal * P[1]) / P[2]]
}

/** Colour step across position (x, y) along unit image direction (nx, ny): |I(+1) − I(−1)|. */
function step(img: RGBAImage, x: number, y: number, nx: number, ny: number): number {
  const xa = Math.round(x + nx), ya = Math.round(y + ny), xb = Math.round(x - nx), yb = Math.round(y - ny)
  const { width: w, height: h, data } = img
  if (xa < 0 || ya < 0 || xb < 0 || yb < 0 || xa >= w || xb >= w || ya >= h || yb >= h) return 0
  const oa = (ya * w + xa) * 4, ob = (yb * w + xb) * 4
  return Math.abs(data[oa]! - data[ob]!) + Math.abs(data[oa + 1]! - data[ob + 1]!) + Math.abs(data[oa + 2]! - data[ob + 2]!)
}

/** Faces whose outward normal points toward the camera, with how squarely (|cos|). */
export function visibleFaces(pose: CubePose): { axis: Vec3; facing: number }[] {
  const out: { axis: Vec3; facing: number }[] = []
  for (const a of AXES) {
    const n = matVec(pose.B, a)
    const centre: Vec3 = [pose.c[0] + 1.5 * n[0], pose.c[1] + 1.5 * n[1], pose.c[2] + 1.5 * n[2]]
    const facing = -dot(n, normalize(centre))
    if (facing > 0) out.push({ axis: a, facing })
  }
  return out
}

export function fitModel(img: RGBAImage, cam: Camera, start: CubePose, opts: ModelFitOptions = {}): ModelFitResult | null {
  const radii = opts.radii ?? [0.45, 0.45, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1]
  const minStep = opts.minStep ?? 45
  let B = start.B
  let c: Vec3 = [...start.c]
  let last: Omit<ModelFitResult, 'B' | 'c'> | null = null
  for (const rf of radii) {
    if (c[2] > -1) return null
    const faces = visibleFaces({ B, c }).filter((f) => f.facing > 0.12)
    if (!faces.length) return null
    const pitchPx = cam.focal / -c[2]
    const R = Math.max(2, Math.round(rf * pitchPx))
    // normal equations for Δ = (ω, t); point P' = c + t + (I + [ω]x)(P − c)
    const A = new Float64Array(36)
    const g = new Float64Array(6)
    const rows: { J: number[]; d: number }[] = []
    let points = 0
    for (const f of faces) {
      const set = MODEL.find((m) => m.axis === f.axis)!
      for (const ep of set.pts) {
        const r = matVec(B, ep.p)
        const P: Vec3 = [c[0] + r[0], c[1] + r[1], c[2] + r[2]]
        if (P[2] > -0.5) continue
        const [x, y] = project(P, cam)
        if (x < 1 || y < 1 || x >= cam.width - 1 || y >= cam.height - 1) continue
        // image direction of the edge, and its normal
        const dc = matVec(B, ep.d)
        const Q: Vec3 = [P[0] + 0.1 * dc[0], P[1] + 0.1 * dc[1], P[2] + 0.1 * dc[2]]
        const [x2, y2] = project(Q, cam)
        let tx = x2 - x, ty = y2 - y
        const tl = Math.hypot(tx, ty)
        if (tl < 1e-6) continue
        tx /= tl; ty /= tl
        const nx = -ty, ny = tx
        points++
        // strongest colour step along the normal, mildly preferring the closest
        let best = 0, bs = minStep
        for (let s = -R; s <= R; s++) {
          const v = step(img, x + s * nx, y + s * ny, nx, ny) * (1 - (0.3 * Math.abs(s)) / (R + 1))
          if (v > bs) { bs = v; best = s }
        }
        if (bs <= minStep) continue
        // Jacobian of the image point along the normal w.r.t. (ω, t)
        const Z = P[2]
        const dxdP = [-cam.focal / Z, 0, (cam.focal * P[0]) / (Z * Z)]
        const dydP = [0, cam.focal / Z, (-cam.focal * P[1]) / (Z * Z)]
        const dn = [nx * dxdP[0]! + ny * dydP[0]!, nx * dxdP[1]! + ny * dydP[1]!, nx * dxdP[2]! + ny * dydP[2]!] as Vec3
        // d(ω x r)/dω · v = r x v  =>  dn · (ω x r) = ω · (r x dn)
        const jw = cross(r, dn)
        rows.push({ J: [jw[0], jw[1], jw[2], dn[0], dn[1], dn[2]], d: best })
      }
    }
    if (rows.length < 12) return null
    // robust scale: Tukey with c = max(1.5 px, half the search radius)
    const tc = Math.max(1.5, R / 2)
    let inliers = 0, se = 0
    for (const row of rows) {
      const u = row.d / tc
      const w = Math.abs(u) < 1 ? (1 - u * u) ** 2 : 0
      if (!w) continue
      inliers++
      se += row.d * row.d
      for (let i = 0; i < 6; i++) {
        g[i]! += w * row.J[i]! * row.d
        for (let j = 0; j < 6; j++) A[i * 6 + j]! += w * row.J[i]! * row.J[j]!
      }
    }
    last = { points, found: rows.length, inliers, rms: Math.sqrt(se / Math.max(1, inliers)), pitchPx }
    if (inliers < 10) return null
    // Levenberg damping keeps the update well-posed when few edges constrain depth
    for (let i = 0; i < 6; i++) A[i * 6 + i]! += 1e-3 * (A[i * 6 + i]! + 1)
    const delta = solve6(A, g)
    if (!delta) return null
    const w: Vec3 = [delta[0]!, delta[1]!, delta[2]!]
    const ang = Math.hypot(...w)
    if (ang > 0.5) return null
    B = matMul(rodrigues(w), B)
    c = [c[0] + delta[3]!, c[1] + delta[4]!, c[2] + delta[5]!]
  }
  return last ? { B, c, ...last } : null
}

/** Solve the 6x6 system A x = b (Gaussian elimination with partial pivoting). */
function solve6(A0: Float64Array, b0: Float64Array): number[] | null {
  const A = Array.from({ length: 6 }, (_, i) => [...A0.slice(i * 6, i * 6 + 6), b0[i]!])
  for (let col = 0; col < 6; col++) {
    let piv = col
    for (let r = col + 1; r < 6; r++) if (Math.abs(A[r]![col]!) > Math.abs(A[piv]![col]!)) piv = r
    if (Math.abs(A[piv]![col]!) < 1e-12) return null
    ;[A[col], A[piv]] = [A[piv]!, A[col]!]
    for (let r = 0; r < 6; r++) {
      if (r === col) continue
      const k = A[r]![col]! / A[col]![col]!
      for (let q = col; q < 7; q++) A[r]![q]! -= k * A[col]![q]!
    }
  }
  return A.map((row, i) => row[6]! / row[i]!)
}

export interface PoseScore {
  /** fraction of projected model edge points lying on an image colour edge (±1 px) */
  edge: number
  /** fraction of visible facelets whose interior is one uniform colour */
  uniform: number
  /** visible facelets checked */
  facelets: number
  score: number
}

/**
 * Verification of a pose against the image, independent of how it was found:
 * a correctly placed model has its edges on image edges and every facelet
 * interior uniform. A grid shifted by a fraction of a piece straddles piece
 * boundaries and fails both.
 */
export function scorePose(img: RGBAImage, cam: Camera, pose: CubePose, minStep = 45, isCube?: (r: number, g: number, b: number) => boolean): PoseScore {
  const { B, c } = pose
  let ePts = 0, eHit = 0, fN = 0, fU = 0
  const px = (P: Vec3) => project(P, cam)
  const read = (x: number, y: number): [number, number, number] | null => {
    const xi = Math.round(x), yi = Math.round(y)
    if (xi < 0 || yi < 0 || xi >= img.width || yi >= img.height) return null
    const o = (yi * img.width + xi) * 4
    return [img.data[o]!, img.data[o + 1]!, img.data[o + 2]!]
  }
  for (const f of visibleFaces(pose)) {
    if (f.facing < 0.2) continue
    const set = MODEL.find((m) => m.axis === f.axis)!
    for (const ep of set.pts) {
      const r = matVec(B, ep.p)
      const P: Vec3 = [c[0] + r[0], c[1] + r[1], c[2] + r[2]]
      const dc = matVec(B, ep.d)
      const [x, y] = px(P)
      const [x2, y2] = px([P[0] + 0.1 * dc[0], P[1] + 0.1 * dc[1], P[2] + 0.1 * dc[2]])
      const tl = Math.hypot(x2 - x, y2 - y)
      if (tl < 1e-6) continue
      const nx = -(y2 - y) / tl, ny = (x2 - x) / tl
      ePts++
      if (Math.max(step(img, x, y, nx, ny), step(img, x + nx, y + ny, nx, ny), step(img, x - nx, y - ny, nx, ny)) > minStep) eHit++
    }
    const [u, v] = inPlane(f.axis)
    for (const a of [-1, 0, 1])
      for (const b of [-1, 0, 1]) {
        const samples: [number, number, number][] = []
        for (const [du, dv] of [[0, 0], [0.28, 0.28], [-0.28, 0.28], [0.28, -0.28], [-0.28, -0.28]] as const) {
          const p: Vec3 = [0, 1, 2].map((k) => 1.5 * f.axis[k]! + (a + du) * u[k]! + (b + dv) * v[k]!) as unknown as Vec3
          const r = matVec(B, p)
          const [x, y] = px([c[0] + r[0], c[1] + r[1], c[2] + r[2]])
          const s = read(x, y)
          if (s) samples.push(s)
        }
        if (samples.length < 5) continue
        fN++
        let spread = 0
        for (let k = 0; k < 3; k++) {
          const vs = samples.map((s) => s[k]!)
          spread = Math.max(spread, Math.max(...vs) - Math.min(...vs))
        }
        if (spread < 60) {
          if (!isCube) fU++
          else {
            const m = [0, 1, 2].map((k) => samples.reduce((acc, q) => acc + q[k]!, 0) / samples.length)
            if (isCube(m[0]!, m[1]!, m[2]!)) fU++
          }
        }
      }
  }
  const edge = ePts ? eHit / ePts : 0
  const uniform = fN ? fU / fN : 0
  return { edge, uniform, facelets: fN, score: 0.5 * edge + 0.5 * uniform }
}

export interface TrackResult extends ModelFitResult {
  quality: PoseScore
  /** true when the pose came from a re-acquisition search rather than the prediction */
  reacquired: boolean
}

/**
 * One tracking step: fit from the constant-velocity prediction; if the result
 * fails verification, search fits started from the prediction rotated by up
 * to ±40° about each axis (larger turns are equivalent up to the cube's
 * symmetry) and keep the best-verified one. Returns null if nothing verifies.
 */
export function trackModel(img: RGBAImage, cam: Camera, pose: CubePose, previous: CubePose | null, opts: { accept?: number } = {}): TrackResult | null {
  const accept = opts.accept ?? 0.55
  let pred = pose
  if (previous) {
    const dR = matMul(pose.B, transposeM(previous.B))
    pred = { B: orthoM(matMul(dR, pose.B)), c: [2 * pose.c[0] - previous.c[0], 2 * pose.c[1] - previous.c[1], 2 * pose.c[2] - previous.c[2]] }
  }
  let best: TrackResult | null = null
  const consider = (start: CubePose, reacquired: boolean) => {
    const r = fitModel(img, cam, start)
    if (!r) return
    const quality = scorePose(img, cam, r)
    if (!best || quality.score > best.quality.score) best = { ...r, quality, reacquired }
  }
  consider(pred, false)
  if (best && (best as TrackResult).quality.score >= accept) return best
  if (previous) consider(pose, false)
  if (best && (best as TrackResult).quality.score >= accept) return best
  for (const axis of [[1, 0, 0], [0, 1, 0], [0, 0, 1]] as Vec3[])
    for (const deg of [-40, -20, 20, 40]) {
      const a = (deg * Math.PI) / 180
      consider({ B: matMul(rodrigues([axis[0] * a, axis[1] * a, axis[2] * a]), pose.B), c: pose.c }, true)
    }
  const b = best as TrackResult | null
  return b && b.quality.score >= accept ? b : null
}

function transposeM(m: Mat3): Mat3 {
  return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
}
function orthoM(m: Mat3): Mat3 {
  // Gram-Schmidt on columns
  const c0 = normalize([m[0], m[3], m[6]])
  let c1: Vec3 = [m[1], m[4], m[7]]
  const d = dot(c0, c1)
  c1 = normalize([c1[0] - d * c0[0], c1[1] - d * c0[1], c1[2] - d * c0[2]])
  const c2 = cross(c0, c1)
  return [c0[0], c1[0], c2[0], c0[1], c1[1], c2[1], c0[2], c1[2], c2[2]]
}

/**
 * Resolve the grid's one-cubie periodicity: a model shifted by a whole cubie
 * still has most edges on piece boundaries and uniform cells, but part of it
 * hangs off the cube onto background. Tests the six one-cubie shifts along the
 * body axes and returns the pose whose cells are most often uniform cube
 * colours (with `isCube`), when clearly better than the input.
 */
export function resolveShift(img: RGBAImage, cam: Camera, pose: CubePose, isCube: (r: number, g: number, b: number) => boolean, margin = 0.08): { pose: CubePose; shifted: boolean } {
  const score = (p: CubePose) => {
    const q = scorePose(img, cam, p, 45, isCube)
    return 0.6 * q.uniform + 0.4 * q.edge
  }
  const base = score(pose)
  let best = pose, bs = base
  for (let k = 0; k < 3; k++)
    for (const sgn of [-1, 1]) {
      const d: Vec3 = [pose.B[k]! * sgn, pose.B[3 + k]! * sgn, pose.B[6 + k]! * sgn]
      const start: CubePose = { B: pose.B, c: [pose.c[0] + d[0], pose.c[1] + d[1], pose.c[2] + d[2]] }
      const r = fitModel(img, cam, start, { radii: [0.25, 0.15, 0.1] })
      if (!r) continue
      const sc = score(r)
      if (sc > bs) { bs = sc; best = { B: r.B, c: r.c } }
    }
  return bs > base + margin ? { pose: best, shifted: true } : { pose, shifted: false }
}

/**
 * Edge support of one facelet: the fraction of points along its four borders
 * (3 per border) where the image has a colour step across the border. A
 * facelet on a layer that is turning is displaced against the rigid model and
 * loses its support. Facelet given in the pose's frame: sticker centre p and
 * outward normal n (cubie units).
 */
export function faceletSupport(img: RGBAImage, cam: Camera, pose: CubePose, p: Vec3, n: Vec3, minStep = 35): number {
  const [u, v] = inPlane(n)
  let hits = 0, tot = 0
  for (const [axis, other] of [[u, v], [v, u]] as const)
    for (const side of [-0.5, 0.5])
      for (const s of [-0.3, 0, 0.3]) {
        const q: Vec3 = [0, 1, 2].map((k) => p[k]! + side * axis[k]! + s * other[k]!) as unknown as Vec3
        const r = matVec(pose.B, q)
        const P: Vec3 = [pose.c[0] + r[0], pose.c[1] + r[1], pose.c[2] + r[2]]
        if (P[2] > -0.5) continue
        const [x, y] = project(P, cam)
        const a = matVec(pose.B, axis)
        const [x2, y2] = project([P[0] + 0.1 * a[0], P[1] + 0.1 * a[1], P[2] + 0.1 * a[2]], cam)
        const l = Math.hypot(x2 - x, y2 - y)
        if (l < 1e-6) continue
        const nx = (x2 - x) / l, ny = (y2 - y) / l
        tot++
        if (Math.max(step(img, x, y, nx, ny), step(img, x + nx, y + ny, nx, ny), step(img, x - nx, y - ny, nx, ny)) > minStep) hits++
      }
  return tot ? hits / tot : 0
}

/**
 * Orientations covering all cube poses up to the cube's 24 symmetries, at
 * roughly `spacingDeg` apart (deterministic: a Fibonacci-like quaternion
 * sequence, thinned so no two are closer than the spacing modulo symmetry).
 */
export function orientationSamples(symmetries: readonly Mat3[], spacingDeg = 14, tries = 6000): Mat3[] {
  const out: Mat3[] = []
  const lim = (spacingDeg * Math.PI) / 180
  const phi = (1 + Math.sqrt(5)) / 2
  for (let i = 0; i < tries && out.length < 400; i++) {
    // low-discrepancy point on S3 via three irrational rotations
    const u1 = (i * 0.5 + 0.5) / tries, u2 = (i / phi) % 1, u3 = (i / (phi * phi + 0.5)) % 1
    const a = Math.sqrt(1 - u1), b = Math.sqrt(u1)
    const q = [a * Math.sin(2 * Math.PI * u2), a * Math.cos(2 * Math.PI * u2), b * Math.sin(2 * Math.PI * u3), b * Math.cos(2 * Math.PI * u3)] as const
    const [x, y, z, w] = q
    const R: Mat3 = [
      1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
      2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
      2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ]
    let near = false
    for (const o of out) {
      for (const S of symmetries) {
        const M = matMul(o, S)
        // angle between R and M
        const tr = R[0] * M[0] + R[3] * M[3] + R[6] * M[6] + R[1] * M[1] + R[4] * M[4] + R[7] * M[7] + R[2] * M[2] + R[5] * M[5] + R[8] * M[8]
        if (Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2))) < lim) { near = true; break }
      }
      if (near) break
    }
    if (!near) out.push(R)
  }
  return out
}

/**
 * Global acquisition without a face grid: at each candidate image location
 * (with an estimated cubie pitch), screen every sampled orientation by its
 * verification score, fit the best few to the image edges and return the
 * best verified pose, or null.
 */
export function acquirePose(
  img: RGBAImage,
  cam: Camera,
  candidates: readonly { x: number; y: number; pitchPx: number }[],
  orientations: readonly Mat3[],
  isCube: (r: number, g: number, b: number) => boolean,
  opts: { accept?: number; refine?: number } = {},
): TrackResult | null {
  const accept = opts.accept ?? 0.6
  let best: TrackResult | null = null
  const results: TrackResult[] = []
  for (const cd of candidates) {
    const depth = cam.focal / cd.pitchPx
    const ray: Vec3 = [(cd.x - cam.width / 2) / cam.focal, -(cd.y - cam.height / 2) / cam.focal, -1]
    // the visible surface is about one cubie in front of the centre
    const c: Vec3 = [ray[0] * (depth + 1), ray[1] * (depth + 1), -(depth + 1)]
    // place each orientation so that its visible facelets are centred on the candidate
    const placed = (B: Mat3): Vec3 => {
      let mx = 0, my = 0, n = 0
      for (const f of visibleFaces({ B, c })) {
        if (f.facing < 0.2) continue
        const [u, v] = inPlane(f.axis)
        for (const a of [-1, 0, 1])
          for (const b of [-1, 0, 1]) {
            const p: Vec3 = [0, 1, 2].map((k) => 1.5 * f.axis[k]! + a * u[k]! + b * v[k]!) as unknown as Vec3
            const r = matVec(B, p)
            const [x, y] = project([c[0] + r[0], c[1] + r[1], c[2] + r[2]], cam)
            mx += x; my += y; n++
          }
      }
      if (!n) return c
      const k = -c[2] / cam.focal
      return [c[0] + (cd.x - mx / n) * k, c[1] - (cd.y - my / n) * k, c[2]]
    }
    const screened = orientations
      .map((B) => {
        const cB = placed(B)
        return { B, c: cB, s: scorePose(img, cam, { B, c: cB }, 45, isCube).score }
      })
      .sort((p, q) => q.s - p.s)
      .slice(0, opts.refine ?? 6)
    for (const sc of screened) {
      let r = fitModel(img, cam, { B: sc.B, c: sc.c })
      if (!r) continue
      // the placement is only approximate: resolve whole-cubie offsets
      const rs = resolveShift(img, cam, r, isCube, 0.03)
      if (rs.shifted) r = { ...r, B: rs.pose.B, c: rs.pose.c }
      const quality = scorePose(img, cam, r, 45, isCube)
      const tr: TrackResult = { ...r, quality, reacquired: true }
      results.push(tr)
      if (!best || quality.score > best.quality.score) best = tr
    }
  }
  // local refinement of the best few: small rotations, fit, resolve shifts
  const top = results.sort((p, q) => q.quality.score - p.quality.score).slice(0, 3)
  for (const t0 of top)
    for (const axis of [[1, 0, 0], [0, 1, 0], [0, 0, 1]] as Vec3[])
      for (const deg of [-10, 10]) {
        const a = (deg * Math.PI) / 180
        let r = fitModel(img, cam, { B: matMul(rodrigues([axis[0] * a, axis[1] * a, axis[2] * a]), t0.B), c: t0.c })
        if (!r) continue
        const rs = resolveShift(img, cam, r, isCube, 0.03)
        if (rs.shifted) r = { ...r, B: rs.pose.B, c: rs.pose.c }
        const quality = scorePose(img, cam, r, 45, isCube)
        if (!best || quality.score > best.quality.score) best = { ...r, quality, reacquired: true }
      }
  return best && best.quality.score >= accept ? best : null
}
