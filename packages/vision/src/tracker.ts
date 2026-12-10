import { FACELETS, type Vec3 } from '@pivot/cube-engine'
import type { FrameObservation } from '@pivot/recognition'
import { ColourModel, colourFeature, type ColourModelOptions, type Feature } from './colour.ts'
import type { RGBAImage, Rect } from './image.ts'
import { applyH, findLattices, type Lattice } from './lattice.ts'
import { cross, dot, matMul, matVec, rotationAngle, transpose, type Mat3 } from './math.ts'
import { CUBE_SYMMETRIES, alignTo, decomposeFace, faceAgreement, focalFromHomography, gridPoint, jacobianAtCentre, orthonormalize, projectPoint, refineBody, type Camera, type FaceAxes, type FaceFrame } from './pose.ts'
import { findBlobs, findBlobsIn, type SegmentOptions } from './segment.ts'
import { sampleFacelets } from './sample.ts'
import { acquirePose, faceletSupport, orientationSamples, resolveShift, trackModel, type CubePose } from './modelfit.ts'
import type { Blob } from './segment.ts'

let ORIENTATION_SET: Mat3[] | null = null

/** Side length of a blob as a projected square, from its covariance's major axis (unaffected by foreshortening). */
function blobSide(b: Blob): number {
  const tr = b.sxx + b.syy, det = b.sxx * b.syy - b.sxy * b.sxy
  const l1 = tr / 2 + Math.sqrt(Math.max(0, (tr * tr) / 4 - det))
  return Math.sqrt(12 * l1)
}

/** Image locations where cube-coloured sticker regions cluster, with candidate cubie pitches. */
export function cubeCandidates(blobs: readonly Blob[], isCube: (b: Blob) => boolean, max = 2): { x: number; y: number; pitchPx: number }[] {
  const cs = blobs.filter(isCube)
  const side = cs.map(blobSide)
  const scored = cs
    .map((b, i) => ({ i, nb: cs.filter((o) => Math.hypot(o.cx - b.cx, o.cy - b.cy) < 2.6 * side[i]!) }))
    .sort((p, q) => q.nb.length - p.nb.length)
  const out: { x: number; y: number; pitchPx: number }[] = []
  const centres: { x: number; y: number; p: number }[] = []
  for (const s of scored) {
    if (s.nb.length < 3 || centres.length >= max) break
    const x = s.nb.reduce((a, b) => a + b.cx, 0) / s.nb.length, y = s.nb.reduce((a, b) => a + b.cy, 0) / s.nb.length
    // merged pieces are larger than one cubie: the median single-ish side
    const ps = s.nb.map(blobSide).sort((a, b) => a - b)
    const p = ps[Math.floor(ps.length / 2)]! / 0.95
    if (centres.some((o) => Math.hypot(o.x - x, o.y - y) < 4 * p)) continue
    centres.push({ x, y, p })
    for (const k of [0.8, 1, 1.25]) out.push({ x, y, pitchPx: p * k })
  }
  return out
}

/*
 * Per-frame cube tracking: sticker lattices anywhere in the frame -> face
 * frames -> a consensus body frame (faces that disagree, e.g. a layer that is
 * mid-turn, are left out) -> a view frame chosen with hysteresis (U = body
 * axis most up in the image, F = most toward the camera) -> observed facelets
 * with colour likelihoods. Whole-cube angular speed is reported as rotation
 * motion evidence for the decoder.
 */

export interface TrackerOptions {
  /** diagnostics: called with per-frame model-tracking details */
  debug?: (info: { frame: number; candidates: { from: 'carry' | 'grid'; score: number | null; edge?: number; uniform?: number }[]; chosen: boolean }) => void
  /**
   * Search for the cube without a face grid. Default: only until the cube is
   * first found (cold start). `true` also re-acquires after tracking is lost,
   * which is experimental (measured to hurt decoding so far); `false` never.
   */
  acquire?: boolean
  /** model-based edge tracking between and across face detections (default on) */
  modelTracking?: boolean
  /** Fixed focal length in pixels; estimated from the lattices when omitted. */
  focal?: number
  segment?: SegmentOptions
  colour?: ColourModelOptions
  /** Faces spun further than this (degrees, in-plane) from the consensus are treated as moving. */
  consensusDeg?: number
  /** Tolerance (degrees) for a face normal's disagreement, which is noisy under perspective. */
  tiltDeg?: number
  /** Angle margin (degrees) by which another orientation must fit better before relabelling. */
  relabelMarginDeg?: number
  /** Read facelets from the projected cube model where no sticker blob was found (default on). */
  modelSampling?: boolean
}

export interface TrackedFace {
  lattice: Lattice
  frame: FaceFrame
  consistent: boolean
  /** body axes (body coordinates) of the lattice's i and j directions, when fitted */
  bi?: Vec3
  bj?: Vec3
  /** grid offset correcting a partial lattice that was placed in the wrong rows/columns */
  shift?: [number, number]
}

export interface FrameAnalysis {
  obs: FrameObservation
  faces: TrackedFace[]
  /** consensus body frame (columns = body axes in camera space), or null if lost */
  body: Mat3 | null
  /** view-frame axes in camera space */
  view: { R: Vec3; U: Vec3; F: Vec3 } | null
  /** facelet index per observed cell, parallel to obs.facelets, with image positions */
  cells: { facelet: number; x: number; y: number }[]
  /** colour feature per observed facelet (3 per entry, parallel to obs.facelets; see colourFeature) */
  features: Float32Array
  /** 1 where the facelet was read from the projected cube model rather than a detected sticker */
  modelRead: Uint8Array
  /** region processed this frame (null = full frame) */
  roi: Rect | null
  focal: number
  angularSpeed: number | null
  /** cube centre in camera space when the pose is known this frame */
  centre: Vec3 | null
}

const FACELET_KEY = new Map<string, number>()
for (const f of FACELETS) FACELET_KEY.set([...f.position, ...f.normal].join(','), f.index)

function col(M: Mat3, k: number): Vec3 {
  return [M[k]!, M[3 + k]!, M[6 + k]!]
}

/** Body axes of a face's grid directions, from its 3D frame (null if degenerate). */
function associate(B: Mat3, f: FaceFrame): { bi: Vec3; bj: Vec3 } | null {
  const T = transpose(B)
  const bi = snapAxis(matVec(T, f.r1))
  const bj = snapAxis(matVec(T, f.r2))
  return dot(bi, bj) === 0 ? { bi, bj } : null
}

/** Nearest signed unit axis. */
function snapAxis(v: Vec3): Vec3 {
  const a = [Math.abs(v[0]), Math.abs(v[1]), Math.abs(v[2])]
  const k = a[0]! >= a[1]! && a[0]! >= a[2]! ? 0 : a[1]! >= a[2]! ? 1 : 2
  const out: [number, number, number] = [0, 0, 0]
  out[k] = Math.sign(v[k]!) || 1
  return out
}

/** Body->view labelling for a body frame: U = most up, F = most toward camera, R = U x F. */
function initialLabel(body: Mat3): Mat3 {
  const signed = [0, 1, 2].flatMap((k) => [1, -1].map((s) => ({ k, s })))
  const score = (a: { k: number; s: number }, dir: Vec3) => a.s * dot(col(body, a.k), dir)
  const u = signed.reduce((p, q) => (score(q, [0, 1, 0]) > score(p, [0, 1, 0]) ? q : p))
  const rest = signed.filter((a) => a.k !== u.k)
  const f = rest.reduce((p, q) => (score(q, [0, 0, 1]) > score(p, [0, 0, 1]) ? q : p))
  const eU: Vec3 = [0, 0, 0].map((_, i) => (i === u.k ? u.s : 0)) as unknown as Vec3
  const eF: Vec3 = [0, 0, 0].map((_, i) => (i === f.k ? f.s : 0)) as unknown as Vec3
  const eR: Vec3 = [eU[1] * eF[2] - eU[2] * eF[1], eU[2] * eF[0] - eU[0] * eF[2], eU[0] * eF[1] - eU[1] * eF[0]]
  // columns: R, U, F (body coordinates)
  return [eR[0], eU[0], eF[0], eR[1], eU[1], eF[1], eR[2], eU[2], eF[2]]
}

export class CubeTracker {
  readonly colour: ColourModel
  private opts: TrackerOptions
  private focals: number[] = []
  private body: Mat3 | null = null
  private lastT: number | null = null
  private recentCounts: number[] = []
  private refView: Mat3 | null = null
  private label: Mat3 | null = null

  constructor(opts: TrackerOptions = {}) {
    this.opts = opts
    this.colour = new ColourModel(opts.colour)
  }

  private centre: { c: Vec3; t: number } | null = null
  /** last two tracked poses with their frame numbers, for velocity prediction */
  private poses: { pose: CubePose; frame: number; t: number }[] = []
  private frameNo = -1

  private resolveShifts(faces: TrackedFace[], B: Mat3, cam: Camera, t: number) {
    const span = (f: TrackedFace) => {
      const is = new Set<number>(), js = new Set<number>()
      f.lattice.cells.forEach((c, k) => { if (c) { is.add((k % 3) - 1); js.add(Math.floor(k / 3) - 1) } })
      return { is, js }
    }
    const normalOf = (f: TrackedFace): Vec3 => {
      let nb = cross(f.bi!, f.bj!)
      if (dot(matVec(B, nb), f.frame.t) > 0) nb = [-nb[0], -nb[1], -nb[2]]
      return matVec(B, nb)
    }
    // cube centre from complete faces
    const cs: Vec3[] = []
    for (const f of faces) {
      const { is, js } = span(f)
      if (is.size < 3 || js.size < 3) continue
      const { P } = gridPoint(f.lattice.H, B, f.bi!, f.bj!, cam)
      const n = normalOf(f)
      cs.push([P[0] - 1.5 * n[0], P[1] - 1.5 * n[1], P[2] - 1.5 * n[2]])
    }
    if (cs.length) {
      const c: Vec3 = [0, 1, 2].map((k) => cs.reduce((s, v) => s + v[k]!, 0) / cs.length) as unknown as Vec3
      this.centre = { c, t }
    }
    const centre = this.centre && t - this.centre.t < 400 ? this.centre.c : null
    if (!centre) return
    for (const f of faces) {
      const { is, js } = span(f)
      if (is.size === 3 && js.size === 3) continue
      const n = normalOf(f)
      const ui = matVec(B, f.bi!), uj = matVec(B, f.bj!)
      const { J, x, y } = jacobianAtCentre(f.lattice.H)
      const pitch = (Math.hypot(J[0], J[2]) + Math.hypot(J[1], J[3])) / 2
      const opts = (present: Set<number>) => [-1, 0, 1].filter((d) => [...present].every((v) => Math.abs(v + d) <= 1))
      let best: [number, number] = [0, 0], bd = Infinity, d0 = Infinity
      for (const di of opts(is))
        for (const dj of opts(js)) {
          const P: Vec3 = [0, 1, 2].map((k) => centre[k]! + 1.5 * n[k]! + di * ui[k]! + dj * uj[k]!) as unknown as Vec3
          const [px, py] = projectPoint(P, cam)
          const d = Math.hypot(px - x, py - y) / pitch
          if (di === 0 && dj === 0) d0 = d
          if (d < bd) { bd = d; best = [di, dj] }
        }
      if ((best[0] || best[1]) && bd < 0.5 && d0 - bd > 0.4) f.shift = best
    }
    this.updateCentre(faces, B, cam, t, normalOf)
  }

  /** Cube centre (camera space) from every placed face, weighted by its cell count. */
  private updateCentre(faces: TrackedFace[], B: Mat3, cam: Camera, t: number, normalOf: (f: TrackedFace) => Vec3) {
    let w = 0
    const c = [0, 0, 0]
    for (const f of faces) {
      const { P } = gridPoint(f.lattice.H, B, f.bi!, f.bj!, cam)
      const n = normalOf(f)
      const ui = matVec(B, f.bi!), uj = matVec(B, f.bj!)
      const [di, dj] = f.shift ?? [0, 0]
      for (let k = 0; k < 3; k++) c[k]! += f.lattice.count * (P[k]! - 1.5 * n[k]! - di * ui[k]! - dj * uj[k]!)
      w += f.lattice.count
    }
    if (w) this.centre = { c: [c[0]! / w, c[1]! / w, c[2]! / w], t }
  }

  /** Region around the last known cube, or null for a full-frame scan. */
  private roiFor(img: RGBAImage, t: number): Rect | null {
    this.frameNo++
    if (!this.centre || !this.body || t - this.centre.t > 300 || this.frameNo % 20 === 0) return null
    const cam = { width: img.width, height: img.height, focal: this.focalFor(img) }
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity
    for (const sx of [-1, 1])
      for (const sy of [-1, 1])
        for (const sz of [-1, 1]) {
          const d = matVec(this.body, [1.5 * sx, 1.5 * sy, 1.5 * sz])
          const P: Vec3 = [this.centre.c[0] + d[0], this.centre.c[1] + d[1], this.centre.c[2] + d[2]]
          if (P[2] >= -0.5) return null
          const [x, y] = projectPoint(P, cam)
          x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y)
        }
    const mw = 0.45 * (x1 - x0), mh = 0.45 * (y1 - y0)
    const r = { x: Math.max(0, x0 - mw), y: Math.max(0, y0 - mh), width: 0, height: 0 }
    r.width = Math.min(img.width, x1 + mw) - r.x
    r.height = Math.min(img.height, y1 + mh) - r.y
    if (r.width <= 8 || r.height <= 8 || r.width * r.height > 0.5 * img.width * img.height) return null
    return r
  }

  focalFor(img: { width: number; height: number }): number {
    if (this.opts.focal) return this.opts.focal
    if (this.focals.length < 3) return Math.max(img.width, img.height) * 1.0
    const s = [...this.focals].sort((a, b) => a - b)
    return s[Math.floor(s.length / 2)]!
  }

  /**
   * `hint.box`: where a learned cube finder (finder.ts) sees the cube in this
   * frame. With no pose to follow, sticker search is limited to that box and
   * pose acquisition is seeded from it, instead of scanning the whole frame.
   */
  process(img: RGBAImage, t: number, hint: { box: Rect | null } = { box: null }): FrameAnalysis {
    const box = hint.box
    let roi = this.roiFor(img, t)
    if (!roi && box) {
      const m = 0.25 * Math.max(box.width, box.height)
      const x = Math.max(0, box.x - m), y = Math.max(0, box.y - m)
      roi = { x, y, width: Math.min(img.width, box.x + box.width + m) - x, height: Math.min(img.height, box.y + box.height + m) - y }
      if (roi.width <= 8 || roi.height <= 8) roi = null
    }
    let blobs = findBlobsIn(img, roi, this.opts.segment)
    let lattices = findLattices(blobs)
    if (roi && !lattices.length) {
      blobs = findBlobs(img, this.opts.segment)
      lattices = findLattices(blobs)
    }
    for (const l of lattices) {
      const f = focalFromHomography(l.H, img)
      if (f && l.count >= 7) {
        this.focals.push(f)
        if (this.focals.length > 300) this.focals.shift()
      }
    }
    const cam = { width: img.width, height: img.height, focal: this.focalFor(img) }
    const faces: TrackedFace[] = []
    for (const l of lattices) {
      const frame = decomposeFace(l.H, cam)
      if (frame) faces.push({ lattice: l, frame, consistent: false })
    }

    // body pose. Continuity first: faces whose grid directions agree, in the
    // image, with the previous pose's projected axes are stationary; a layer
    // that is turning shows its grid rotated and is left out. If nothing
    // agrees (fast whole-cube rotation, or re-acquisition), fall back to a
    // consensus among the faces' own 3D frames; a lone spinning face is held
    // (one face cannot tell a layer turn from a cube rotation).
    const limit = ((this.opts.consensusDeg ?? 12) * Math.PI) / 180
    const tiltLimit = ((this.opts.tiltDeg ?? 45) * Math.PI) / 180
    let body: Mat3 | null = null
    const ref = this.body
    const recent = !!ref && this.lastT !== null && t - this.lastT < 500
    let set: number[] = []
    if (faces.length && ref && recent) {
      faces.forEach((f, i) => {
        const assoc = associate(ref, f.frame)
        if (!assoc) return
        const a = faceAgreement(f.lattice.H, ref, cam, assoc)
        if (a.err < limit) { set.push(i); f.bi = a.bi; f.bj = a.bj }
      })
    }
    if (!set.length && faces.length) {
      const cands = faces.map((f) => (ref ? alignTo(ref, f.frame.R).R : f.frame.R))
      const agreesWith = (A: Mat3, C: Mat3, n: Vec3) => {
        const total = rotationAngle(A, C)
        const nb = [0, 1, 2].map((k) => Math.abs(dot(col(A, k), n)))
        const tilt = Math.acos(Math.min(1, Math.max(...nb)))
        const spin = Math.sqrt(Math.max(0, total * total - tilt * tilt))
        return spin < 1.5 * limit && tilt < tiltLimit
      }
      let bestScore = -1
      for (let a = 0; a < cands.length; a++) {
        const s2: number[] = []
        let score = 0
        for (let b = 0; b < cands.length; b++) {
          const cb = alignTo(cands[a]!, cands[b]!)
          if (agreesWith(cands[a]!, cb.R, faces[b]!.frame.n)) { s2.push(b); score += faces[b]!.lattice.count }
        }
        if (score > bestScore) { bestScore = score; set = s2 }
      }
      if (recent && set.length < 2) set = [] // lone face: ambiguous, hold
      if (set.length) {
        const anchor = cands[set[0]!]!
        const sum = new Array<number>(9).fill(0)
        for (const b of set) {
          const al = alignTo(anchor, cands[b]!).R
          for (let k = 0; k < 9; k++) sum[k]! += faces[b]!.lattice.count * al[k]!
        }
        const avg = orthonormalize(sum as unknown as Mat3)
        set = set.filter((b) => {
          const assoc = associate(avg, faces[b]!.frame)
          if (!assoc) return false
          faces[b]!.bi = assoc.bi
          faces[b]!.bj = assoc.bj
          return true
        })
        body = avg
      }
    } else if (set.length) {
      body = ref
    }
    if (body && set.length) {
      for (const b of set) faces[b]!.consistent = true
      const axes: FaceAxes[] = set.map((b) => ({ H: faces[b]!.lattice.H, bi: faces[b]!.bi!, bj: faces[b]!.bj!, weight: faces[b]!.lattice.count }))
      const refined = refineBody(body, axes, cam)
      if (refined.rms < 0.25 && rotationAngle(refined.B, body) < (35 * Math.PI) / 180) {
        // re-express the faces' axes if the refined pose is closer to another symmetry
        body = refined.B
      }
      if (ref) {
        const al = alignTo(ref, body)
        const S = matMul(transpose(body), al.R)
        for (const b of set) {
          faces[b]!.bi = snapAxis(matVec(transpose(S), faces[b]!.bi!))
          faces[b]!.bj = snapAxis(matVec(transpose(S), faces[b]!.bj!))
        }
        body = al.R
      }
    } else if (ref && recent) {
      body = null // hold: keep the previous pose, emit nothing for this frame
    }

    // partial lattices (missing a whole row or column) fit the 3x3 window two
    // ways; place them using the cube centre from complete faces (or recent frames)
    if (body) this.resolveShifts(faces.filter((f) => f.consistent && f.bi && f.bj), body, cam, t)

    // model-based tracking. Candidates: the last verified pose carried forward
    // (constant velocity, with a re-acquisition search) and the pose from this
    // frame's face grids. Each is fitted to the image edges and verified (edges
    // on edges, uniform facelets); the best verified one wins. Only verified
    // poses are remembered, so a bad grid pose is never carried forward.
    let modelScore: number | null = null
    let verified = false
    if (this.opts.modelTracking !== false) {
      const centreNow = this.centre && this.centre.t === t ? this.centre.c : null
      const last = this.poses.at(-1)
      let best: ReturnType<typeof trackModel> = null
      const dbg: { from: 'carry' | 'grid'; score: number | null; edge?: number; uniform?: number }[] = []
      const run = (start: CubePose, previous: CubePose | null, from: 'carry' | 'grid') => {
        const r = trackModel(img, cam, start, previous)
        if (this.opts.debug) {
          const q = r ?? trackModel(img, cam, start, previous, { accept: 0 })
          dbg.push({ from, score: r ? r.quality.score : null, edge: q?.quality.edge, uniform: q?.quality.uniform })
        }
        if (r && (!best || r.quality.score > best.quality.score)) best = r
      }
      if (last && t - last.t < 500) {
        const p2 = this.poses.at(-2)
        run(last.pose, last.frame === this.frameNo - 1 && p2 && p2.frame === last.frame - 1 ? p2.pose : null, 'carry')
      }
      if (body && centreNow) run({ B: body, c: centreNow }, null, 'grid')
      if (!best && (this.opts.acquire === true || (this.opts.acquire !== false && (!this.refView || box)))) {
        // lost (or never found): search for the cube without a face grid
        const isCubeRGB = (r: number, g: number, b: number) => this.colour.plausible(colourFeature(r, g, b))
        const cands = cubeCandidates(blobs, (b) => isCubeRGB(b.r, b.g, b.bl))
        if (box) {
          // the finder's box: a 3x3 seen at an angle spans roughly 3.3-4.8 cubies across
          const side = Math.min(box.width, box.height)
          for (const k of [3.3, 4, 4.8]) cands.unshift({ x: box.x + box.width / 2, y: box.y + box.height / 2, pitchPx: side / k })
        }
        if (cands.length) {
          ORIENTATION_SET ??= orientationSamples(CUBE_SYMMETRIES, 14)
          const r = acquirePose(img, cam, cands, ORIENTATION_SET, isCubeRGB)
          if (this.opts.debug) dbg.push({ from: 'grid', score: r ? r.quality.score : null })
          if (r) best = r
        }
      }
      this.opts.debug?.({ frame: this.frameNo, candidates: dbg, chosen: !!best })
      // (assigned inside run(); widen the narrowed type)
      let chosen = best as ReturnType<typeof trackModel>
      if (chosen) {
        // the grid repeats every cubie: check the one-cubie shifted poses too
        const isCube = (r: number, g: number, b: number) => this.colour.plausible(colourFeature(r, g, b))
        const rs = resolveShift(img, cam, chosen, isCube)
        if (rs.shifted) chosen = { ...chosen, B: rs.pose.B, c: rs.pose.c }
        const B = ref ? alignTo(ref, chosen.B).R : chosen.B
        // face grids that disagree with the chosen pose are not used for readings
        if (body && rotationAngle(B, body) > (8 * Math.PI) / 180) for (const f of faces) f.consistent = false
        if (!body) set = []
        body = B
        this.centre = { c: chosen.c, t }
        modelScore = chosen.quality.score
        verified = true
      } else if (body) {
        // a grid pose that fails verification is not trusted: emit nothing
        // (an unverified first pose would also fix a wrong labelling)
        body = null
        for (const f of faces) f.consistent = false
      }
    }
    if (body && verified && this.centre) {
      this.poses.push({ pose: { B: body, c: this.centre.c }, frame: this.frameNo, t })
      if (this.poses.length > 2) this.poses.shift()
    }

    let angularSpeed: number | null = null
    if (body && this.body && this.lastT !== null && t > this.lastT) {
      angularSpeed = ((rotationAngle(this.body, body) * 180) / Math.PI) / ((t - this.lastT) / 1000)
    }
    if (body) {
      this.body = body
      this.lastT = t
    }

    // view frame: a camera-space reference fixed at the first tracked frame
    // (U = body axis most up, F = most toward the camera). The labelling
    // (body axes -> view axes) only changes when the body has physically
    // turned closer to another of the 24 orientations by a clear margin, so
    // hand wobble never relabels and a real rotation always does.
    let view: FrameAnalysis['view'] = null
    if (body) {
      if (!this.refView || !this.label) {
        const L0 = initialLabel(body)
        this.label = L0
        this.refView = matMul(body, L0)
      } else {
        const D = matMul(transpose(body), this.refView)
        const cur = rotationAngle(D, this.label)
        let best = this.label, ba = cur
        for (const S of CUBE_SYMMETRIES) {
          const a = rotationAngle(D, S)
          if (a < ba) { ba = a; best = S }
        }
        const margin = ((this.opts.relabelMarginDeg ?? 30) * Math.PI) / 180
        if (best !== this.label && cur - ba > margin) this.label = best
      }
      const V = matMul(body, this.label)
      view = { R: col(V, 0), U: col(V, 1), F: col(V, 2) }
    }

    // cells -> facelets
    const facelets: number[] = []
    const samples: Feature[] = []
    const cells: FrameAnalysis['cells'] = []
    const modelRead: number[] = []
    let quality = 0
    let movingLayers = 0
    if (view) {
      const toView = (v: Vec3): Vec3 => [dot(v, view!.R), dot(v, view!.U), dot(v, view!.F)]
      const snap = (v: Vec3): Vec3 => {
        const a = [Math.abs(v[0]), Math.abs(v[1]), Math.abs(v[2])]
        const k = a[0]! >= a[1]! && a[0]! >= a[2]! ? 0 : a[1]! >= a[2]! ? 1 : 2
        const out: [number, number, number] = [0, 0, 0]
        out[k] = Math.sign(v[k]!)
        return out
      }
      const seen = new Set<number>()
      let consistentCells = 0
      const L = this.label!
      const bodyToView = (v: Vec3): Vec3 => matVec(transpose(L), v)
      // with a verified pose, every grid cell goes to the facelet the model
      // projects onto it (no reliance on the grid's own axes or row/column shift)
      const centreV = verified && this.centre && this.centre.t === t ? this.centre.c : null
      const projected: { facelet: number; x: number; y: number }[] = []
      let pitchPx = 0
      if (centreV) {
        const V = matMul(body!, L)
        pitchPx = cam.focal / Math.max(1, -centreV[2])
        for (const fl of FACELETS) {
          const p = [0, 1, 2].map((k) => fl.position[k]! + 0.5 * fl.normal[k]!) as unknown as Vec3
          const pc = matVec(V, p)
          const P: Vec3 = [centreV[0] + pc[0], centreV[1] + pc[1], centreV[2] + pc[2]]
          const nc = matVec(V, fl.normal as Vec3)
          if (P[2] >= -0.5 || dot(nc, P) / Math.hypot(...P) > -0.15) continue
          const [x, y] = projectPoint(P, cam)
          projected.push({ facelet: fl.index, x, y })
        }
      }
      // layers in motion: a turning layer's facelets lose edge support against
      // the rigid model; drop every reading from such layers this frame
      const movingFacelets = new Set<number>()
      if (centreV && projected.length >= 9) {
        const V = matMul(body!, L)
        const support = new Map<number, number>()
        for (const q of projected) {
          const fl = FACELETS[q.facelet]!
          const p = [0, 1, 2].map((k) => fl.position[k]! + 0.5 * fl.normal[k]!) as unknown as Vec3
          support.set(q.facelet, faceletSupport(img, cam, { B: V, c: centreV }, p, fl.normal as Vec3))
        }
        const layers: { k: number; s: number; mean: number; n: number }[] = []
        for (let k = 0; k < 3; k++)
          for (const sl of [-1, 0, 1]) {
            const vals = projected.filter((q) => FACELETS[q.facelet]!.position[k] === sl).map((q) => support.get(q.facelet)!)
            if (vals.length >= 3) layers.push({ k, s: sl, n: vals.length, mean: vals.reduce((a, b) => a + b, 0) / vals.length })
          }
        const means = layers.map((l) => l.mean).sort((a, b) => a - b)
        const median = means[Math.floor(means.length / 2)] ?? 0
        const low = layers.filter((l) => l.mean < 0.55 * median).sort((a, b) => a.mean - b.mean).slice(0, 2)
        for (const l of low)
          for (const q of projected) if (FACELETS[q.facelet]!.position[l.k] === l.s) movingFacelets.add(q.facelet)
        movingLayers = low.length
      }
      const nearestFacelet = (cx: number, cy: number) => {
        let idx = -1, bd = Infinity
        for (const q of projected) {
          const d = (q.x - cx) ** 2 + (q.y - cy) ** 2
          if (d < bd) { bd = d; idx = q.facelet }
        }
        return { idx, dist: Math.sqrt(bd) / Math.max(1, pitchPx) }
      }
      if (centreV)
        for (const f of faces) {
          // a grid on a turning layer is displaced or rotated against the rigid
          // model as a whole: skip the face unless its cells sit on the model
          const ds: number[] = []
          f.lattice.cells.forEach((b, k) => {
            if (!b) return
            const [cx, cy] = applyH(f.lattice.H, (k % 3) - 1, Math.floor(k / 3) - 1)
            ds.push(nearestFacelet(cx, cy).dist)
          })
          ds.sort((a, b) => a - b)
          if (!ds.length || ds[Math.floor(ds.length / 2)]! > 0.2) { f.consistent = false; continue }
          f.consistent = true
          for (let j = -1; j <= 1; j++)
            for (let i = -1; i <= 1; i++) {
              const blob = f.lattice.cells[(j + 1) * 3 + (i + 1)]
              if (!blob) continue
              const [cx, cy] = applyH(f.lattice.H, i, j)
              const near = nearestFacelet(cx, cy)
              if (near.dist > 0.25) continue
              const idx = near.idx
              if (idx < 0 || seen.has(idx) || movingFacelets.has(idx)) continue
              seen.add(idx)
              facelets.push(idx)
              samples.push(colourFeature(blob.r, blob.g, blob.bl))
              cells.push({ facelet: idx, x: cx, y: cy })
              modelRead.push(0)
              consistentCells++
            }
        }
      for (const f of faces) {
        if (centreV || !f.consistent) continue
        let n: Vec3, a1: Vec3, a2: Vec3
        if (f.bi && f.bj) {
          // exact: grid axes are body axes; the normal is the one facing the camera
          let nb = cross(f.bi, f.bj)
          if (dot(matVec(body!, nb), f.frame.t) > 0) nb = [-nb[0], -nb[1], -nb[2]]
          n = bodyToView(nb)
          a1 = bodyToView(f.bi)
          a2 = bodyToView(f.bj)
        } else {
          n = snap(toView(f.frame.n))
          a1 = snap(toView(f.frame.r1))
          a2 = snap(toView(f.frame.r2))
        }
        for (let j = -1; j <= 1; j++)
          for (let i = -1; i <= 1; i++) {
            const blob = f.lattice.cells[(j + 1) * 3 + (i + 1)]
            if (!blob) continue
            const si = i + (f.shift?.[0] ?? 0), sj = j + (f.shift?.[1] ?? 0)
            const pos = [0, 1, 2].map((c) => n[c]! + si * a1[c]! + sj * a2[c]!)
            const idx = FACELET_KEY.get([...pos, ...n].join(','))
            if (idx === undefined || seen.has(idx)) continue
            seen.add(idx)
            facelets.push(idx)
            samples.push(colourFeature(blob.r, blob.g, blob.bl))
            const [cx, cy] = applyH(f.lattice.H, i, j)
            cells.push({ facelet: idx, x: cx, y: cy })
            modelRead.push(0)
            consistentCells++
          }
      }
      // a layer in motion shows up as a lattice that disagrees with the body
      // and/or as stickers that were visible a moment ago and are not now
      const moving = faces.some((f) => !f.consistent)
      const expected = Math.max(12, ...this.recentCounts)
      quality = Math.min(1, consistentCells / 12) * Math.min(1, consistentCells / (0.9 * expected)) * (moving ? 0.4 : 1)
      // a pose carried by model tracking alone: confidence from its verification
      if (modelScore !== null && !consistentCells) quality = Math.min(1, Math.max(0, (modelScore - 0.45) / 0.2))
      this.recentCounts.push(consistentCells)
      if (this.recentCounts.length > 12) this.recentCounts.shift()

      // model-based reads for facelets no blob covered (merged same-colour
      // pieces on stickerless cubes, stickers seen at an angle); skipped while
      // a layer is visibly moving
      const centre = this.centre && this.centre.t === t ? this.centre.c : null
      if (centre && quality >= 0.6 && this.opts.modelSampling !== false) {
        const V = matMul(body!, this.label!)
        for (const sm of sampleFacelets(img, V, centre, cam)) {
          if (seen.has(sm.facelet) || movingFacelets.has(sm.facelet)) continue
          const x = colourFeature(sm.r, sm.g, sm.b)
          if (!this.colour.plausible(x)) continue
          seen.add(sm.facelet)
          facelets.push(sm.facelet)
          samples.push(x)
          cells.push({ facelet: sm.facelet, x: sm.x, y: sm.y })
          modelRead.push(1)
        }
      }
    }
    // a frame with a layer in motion is less certain overall
    if (movingLayers) quality *= 0.7
    if (quality >= 0.4) this.colour.update(samples.filter((_, k) => !modelRead[k]))
    const probs = new Float32Array(facelets.length * 6)
    samples.forEach((x, k) => {
      this.colour.probs(x, probs, k * 6)
      // model reads are less certain than verified sticker blobs
      if (modelRead[k]) for (let c = 0; c < 6; c++) probs[k * 6 + c] = 0.75 * probs[k * 6 + c]! + 0.25 / 6
    })

    const obs: FrameObservation = {
      t,
      facelets: Uint8Array.from(facelets),
      probs,
      quality,
      ...(angularSpeed !== null ? { rotationMotion: 1 / (1 + Math.exp(-(angularSpeed - 200) / 50)) } : {}),
    }
    const features = new Float32Array(samples.length * 3)
    samples.forEach((x, k) => features.set(x, k * 3))
    return { obs, faces, body, view, cells, features, modelRead: Uint8Array.from(modelRead), roi, focal: cam.focal, angularSpeed, centre: body && this.centre && this.centre.t === t ? this.centre.c : null }
  }
}
