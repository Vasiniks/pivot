import { FACELETS, type Vec3 } from '@pivot/cube-engine'
import type { RGBAImage } from './image.ts'
import { dot, matVec, type Mat3 } from './math.ts'
import { projectPoint, type Camera } from './pose.ts'

/*
 * Model-based facelet reading. With the cube's pose (rotation and centre) the
 * centre of every facelet facing the camera can be projected and its colour
 * read from a small patch, even when its sticker never formed a separable
 * blob (stickerless cubes: neighbouring same-coloured pieces merge; a solved
 * face is one region). Patches that are not uniform (seams, a layer
 * mid-turn, an edge of a hand) are rejected.
 */

export interface FaceletSample {
  /** facelet index in the view frame */
  facelet: number
  x: number
  y: number
  r: number
  g: number
  b: number
  /** per-channel standard deviation inside the patch (sRGB) */
  spread: number
}

export interface SampleOptions {
  /** patch half-size as a fraction of the sticker pitch */
  patch?: number
  /** minimum cosine between the facelet normal and the view direction */
  minFacing?: number
  /** maximum patch spread (sRGB std) to accept */
  maxSpread?: number
}

/**
 * @param view camera <- view-frame rotation (columns R, U, F)
 * @param centre cube centre in camera space (cubie units)
 */
export function sampleFacelets(img: RGBAImage, view: Mat3, centre: Vec3, cam: Camera, opts: SampleOptions = {}): FaceletSample[] {
  const half = opts.patch ?? 0.22
  const minFacing = opts.minFacing ?? 0.3
  const maxSpread = opts.maxSpread ?? 16
  const out: FaceletSample[] = []
  for (const f of FACELETS) {
    const n = matVec(view, f.normal)
    const local: Vec3 = [f.position[0] + 0.5 * f.normal[0], f.position[1] + 0.5 * f.normal[1], f.position[2] + 0.5 * f.normal[2]]
    const pv = matVec(view, local)
    const P: Vec3 = [centre[0] + pv[0], centre[1] + pv[1], centre[2] + pv[2]]
    const dist = Math.hypot(P[0], P[1], P[2])
    if (P[2] >= -0.5 || -dot(n, P) / dist < minFacing) continue
    // in-plane axes of the facelet
    const ax: Vec3 = f.normal[0] ? [0, 1, 0] : [1, 0, 0]
    const bx: Vec3 = f.normal[2] ? [0, 1, 0] : [0, 0, 1]
    const ua = matVec(view, ax), ub = matVec(view, bx)
    const [cx, cy] = projectPoint(P, cam)
    let sr = 0, sg = 0, sb = 0, qr = 0, qg = 0, qb = 0, cnt = 0
    const K = 4
    for (let a = -K; a <= K; a++)
      for (let b = -K; b <= K; b++) {
        const s = (half * a) / K, t = (half * b) / K
        const Q: Vec3 = [P[0] + s * ua[0] + t * ub[0], P[1] + s * ua[1] + t * ub[1], P[2] + s * ua[2] + t * ub[2]]
        const [x, y] = projectPoint(Q, cam)
        const xi = Math.round(x), yi = Math.round(y)
        if (xi < 0 || yi < 0 || xi >= img.width || yi >= img.height) continue
        const o = (yi * img.width + xi) * 4
        const r = img.data[o]!, g = img.data[o + 1]!, bl = img.data[o + 2]!
        sr += r; sg += g; sb += bl
        qr += r * r; qg += g * g; qb += bl * bl
        cnt++
      }
    if (cnt < 20) continue
    const mr = sr / cnt, mg = sg / cnt, mb = sb / cnt
    const spread = Math.sqrt(Math.max(0, qr / cnt - mr * mr, qg / cnt - mg * mg, qb / cnt - mb * mb))
    if (spread > maxSpread) continue
    out.push({ facelet: f.index, x: cx, y: cy, r: mr, g: mg, b: mb, spread })
  }
  return out
}
