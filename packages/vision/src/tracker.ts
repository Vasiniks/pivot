import { FACELETS, type Vec3 } from '@pivot/cube-engine'
import type { FrameObservation } from '@pivot/recognition'
import { ColourModel, colourFeature, type ColourModelOptions, type Feature } from './colour.ts'
import type { RGBAImage } from './image.ts'
import { findLattices, type Lattice } from './lattice.ts'
import { dot, matMul, rotationAngle, transpose, type Mat3 } from './math.ts'
import { CUBE_SYMMETRIES, alignTo, decomposeFace, focalFromHomography, orthonormalize, type FaceFrame } from './pose.ts'
import { findBlobs, type SegmentOptions } from './segment.ts'

/*
 * Per-frame cube tracking: sticker lattices anywhere in the frame -> face
 * frames -> a consensus body frame (faces that disagree, e.g. a layer that is
 * mid-turn, are left out) -> a view frame chosen with hysteresis (U = body
 * axis most up in the image, F = most toward the camera) -> observed facelets
 * with colour likelihoods. Whole-cube angular speed is reported as rotation
 * motion evidence for the decoder.
 */

export interface TrackerOptions {
  /** Fixed focal length in pixels; estimated from the lattices when omitted. */
  focal?: number
  segment?: SegmentOptions
  colour?: ColourModelOptions
  /** Faces further than this (degrees) from the consensus are treated as moving. */
  consensusDeg?: number
  /** Angle margin (degrees) by which another orientation must fit better before relabelling. */
  relabelMarginDeg?: number
}

export interface TrackedFace {
  lattice: Lattice
  frame: FaceFrame
  consistent: boolean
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
  focal: number
  angularSpeed: number | null
}

const FACELET_KEY = new Map<string, number>()
for (const f of FACELETS) FACELET_KEY.set([...f.position, ...f.normal].join(','), f.index)

function col(M: Mat3, k: number): Vec3 {
  return [M[k]!, M[3 + k]!, M[6 + k]!]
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

  focalFor(img: { width: number; height: number }): number {
    if (this.opts.focal) return this.opts.focal
    if (this.focals.length < 3) return Math.max(img.width, img.height) * 1.0
    const s = [...this.focals].sort((a, b) => a - b)
    return s[Math.floor(s.length / 2)]!
  }

  process(img: RGBAImage, t: number): FrameAnalysis {
    const blobs = findBlobs(img, this.opts.segment)
    const lattices = findLattices(blobs)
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

    // consensus body frame
    const limit = ((this.opts.consensusDeg ?? 14) * Math.PI) / 180
    let body: Mat3 | null = null
    if (faces.length) {
      const ref = this.body
      const cands = faces.map((f) => (ref ? alignTo(ref, f.frame.R).R : f.frame.R))
      let bestScore = -1, bestSet: number[] = []
      for (let a = 0; a < cands.length; a++) {
        const set: number[] = []
        let score = 0
        for (let b = 0; b < cands.length; b++) {
          const cb = alignTo(cands[a]!, cands[b]!)
          if (cb.angle < limit) { set.push(b); score += faces[b]!.lattice.count }
        }
        // prefer agreement with the previous frame when scores tie
        if (ref) score += 0.5 * Math.max(0, 1 - rotationAngle(ref, cands[a]!) / limit)
        if (score > bestScore) { bestScore = score; bestSet = set }
      }
      const anchor = cands[bestSet[0]!]!
      const sum = new Array<number>(9).fill(0)
      for (const b of bestSet) {
        faces[b]!.consistent = true
        const al = alignTo(anchor, cands[b]!).R
        const w = faces[b]!.lattice.count
        for (let k = 0; k < 9; k++) sum[k]! += w * al[k]!
      }
      body = orthonormalize(sum as unknown as Mat3)
      if (ref) body = alignTo(ref, body).R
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
    let quality = 0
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
      for (const f of faces) {
        if (!f.consistent) continue
        const n = snap(toView(f.frame.n))
        const a1 = snap(toView(f.frame.r1))
        const a2 = snap(toView(f.frame.r2))
        for (let j = -1; j <= 1; j++)
          for (let i = -1; i <= 1; i++) {
            const blob = f.lattice.cells[(j + 1) * 3 + (i + 1)]
            if (!blob) continue
            const pos = [0, 1, 2].map((c) => n[c]! + i * a1[c]! + j * a2[c]!)
            const idx = FACELET_KEY.get([...pos, ...n].join(','))
            if (idx === undefined || seen.has(idx)) continue
            seen.add(idx)
            facelets.push(idx)
            samples.push(colourFeature(blob.r, blob.g, blob.bl))
            cells.push({ facelet: idx, x: blob.cx, y: blob.cy })
            consistentCells++
          }
      }
      // a layer in motion shows up as a lattice that disagrees with the body
      // and/or as stickers that were visible a moment ago and are not now
      const moving = faces.some((f) => !f.consistent)
      const expected = Math.max(12, ...this.recentCounts)
      quality = Math.min(1, consistentCells / 12) * Math.min(1, consistentCells / (0.9 * expected)) * (moving ? 0.4 : 1)
      this.recentCounts.push(consistentCells)
      if (this.recentCounts.length > 12) this.recentCounts.shift()
    }
    if (quality >= 0.4) this.colour.update(samples)
    const probs = new Float32Array(facelets.length * 6)
    samples.forEach((x, k) => this.colour.probs(x, probs, k * 6))

    const obs: FrameObservation = {
      t,
      facelets: Uint8Array.from(facelets),
      probs,
      quality,
      ...(angularSpeed !== null ? { rotationMotion: 1 / (1 + Math.exp(-(angularSpeed - 200) / 50)) } : {}),
    }
    const features = new Float32Array(samples.length * 3)
    samples.forEach((x, k) => features.set(x, k * 3))
    return { obs, faces, body, view, cells, features, focal: cam.focal, angularSpeed }
  }
}
