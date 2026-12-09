import { NUM_COLORS } from '@pivot/recognition'
import { STANDARD_COLORS } from './render.ts'

/*
 * Sticker colour model in log-chromaticity space:
 *   x = [ln(R/G), ln(B/G), k·ln(mean)]   (linear RGB)
 * Shading multiplies R, G and B alike, so the first two coordinates do not
 * change across a face in shadow; an illuminant tint adds the same offset to
 * every colour (von Kries), which we estimate per frame from all stickers
 * jointly. Brightness keeps a small weight (white vs. grey/yellow).
 */

export type Feature = readonly [number, number, number]

const LIN = new Float32Array(256).map((_, c) => {
  const v = c / 255
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
})
const lin = (v: number) => {
  const i = Math.max(0, Math.min(255, v))
  const lo = Math.floor(i)
  const hi = Math.min(255, lo + 1)
  return LIN[lo]! + (LIN[hi]! - LIN[lo]!) * (i - lo)
}

export const BRIGHTNESS_WEIGHT = 0.25

export function colourFeature(r: number, g: number, b: number): Feature {
  const eps = 0.004
  const R = lin(r) + eps, G = lin(g) + eps, B = lin(b) + eps
  return [Math.log(R / G), Math.log(B / G), BRIGHTNESS_WEIGHT * Math.log((R + G + B) / 3)]
}

export interface ColourModelOptions {
  /** Reference colours (sRGB) by colour id 0..5. */
  reference?: readonly (readonly [number, number, number])[]
  /** Cluster spread (feature units) for likelihoods. */
  sigma?: number
  /** Smoothing of the illuminant offset across frames (0..1, per frame). */
  offsetRate?: number
}

export class ColourModel {
  readonly reference: Feature[]
  /** current illuminant offset (added to reference chroma) */
  offset: [number, number] = [0, 0]
  private sigma: number
  private rate: number
  private frames = 0
  constructor(opts: ColourModelOptions = {}) {
    this.reference = (opts.reference ?? STANDARD_COLORS).map((c) => colourFeature(c[0], c[1], c[2]))
    this.sigma = opts.sigma ?? 0.35
    this.rate = opts.offsetRate ?? 0.15
  }

  mean(k: number): Feature {
    const r = this.reference[k]!
    return [r[0] + this.offset[0], r[1] + this.offset[1], r[2]]
  }

  dist2(x: Feature, k: number): number {
    const m = this.mean(k)
    // brightness only matters relative to the frame, so it is compared loosely
    return (x[0] - m[0]) ** 2 + (x[1] - m[1]) ** 2 + 0.25 * (x[2] - m[2]) ** 2
  }

  probs(x: Feature, out: Float32Array, offset: number) {
    const d = new Array<number>(NUM_COLORS)
    let min = Infinity
    for (let k = 0; k < NUM_COLORS; k++) {
      d[k] = this.dist2(x, k)
      min = Math.min(min, d[k]!)
    }
    let sum = 0
    for (let k = 0; k < NUM_COLORS; k++) {
      const v = Math.exp(-(d[k]! - min) / (2 * this.sigma * this.sigma))
      out[offset + k] = v
      sum += v
    }
    for (let k = 0; k < NUM_COLORS; k++) out[offset + k] = out[offset + k]! / sum
  }

  /** Whether a sample is near any sticker colour (rejects skin, glare, background). */
  plausible(x: Feature, maxSigmas = 2.5): boolean {
    let min = Infinity
    for (let k = 0; k < NUM_COLORS; k++) min = Math.min(min, this.dist2(x, k))
    return Math.sqrt(min) < maxSigmas * this.sigma
  }

  /** Estimate the illuminant offset from a frame's samples (trimmed, iterative). */
  update(samples: readonly Feature[]) {
    if (samples.length < 6) return
    let o: [number, number] = [...this.offset]
    for (let it = 0; it < 4; it++) {
      const res: [number, number][] = []
      for (const x of samples) {
        let bk = 0, bd = Infinity
        for (let k = 0; k < NUM_COLORS; k++) {
          const r = this.reference[k]!
          const d = (x[0] - r[0] - o[0]) ** 2 + (x[1] - r[1] - o[1]) ** 2
          if (d < bd) { bd = d; bk = k }
        }
        const r = this.reference[bk]!
        res.push([x[0] - r[0], x[1] - r[1]])
      }
      const med = (k: 0 | 1) => [...res.map((v) => v[k])].sort((a, b) => a - b)[res.length >> 1]!
      o = [med(0), med(1)]
    }
    const a = this.frames < 5 ? 0.5 : this.rate
    this.offset = [this.offset[0] + a * (o[0] - this.offset[0]), this.offset[1] + a * (o[1] - this.offset[1])]
    this.frames++
  }
}
