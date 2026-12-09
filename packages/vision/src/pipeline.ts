import { SOLVED, applyMove, type CubeState } from '@pivot/cube-engine'
import {
  NUM_COLORS,
  decode,
  decodeBackward,
  inferGrip,
  type DecodeOptions,
  type DecodeResult,
  type FrameObservation,
} from '@pivot/recognition'
import type { FrameAnalysis } from './tracker.ts'

/*
 * Whole-video decoding with colour self-calibration (EM, in colour-feature space):
 *   decode -> label every confidently-seen sticker with the decoded state ->
 *   fit a Gaussian per colour to this video's lighting -> recompute
 *   likelihoods -> decode again.
 * Then re-express the result in the most plausible grip.
 */

export interface VideoDecodeOptions {
  /** Known start state (scramble applied to solved); otherwise decode backward from solved. */
  initial?: CubeState
  /** End constraint for forward decoding (default: solved). */
  final?: CubeState | 'solved' | null
  iterations?: number
  decode?: Partial<DecodeOptions>
}

export interface ColourGaussian {
  mean: [number, number, number]
  /** inverse covariance (row-major 3x3) */
  icov: number[]
  logNorm: number
  samples: number
}

export interface VideoDecodeResult extends DecodeResult {
  obs: FrameObservation[]
  colours: (ColourGaussian | null)[]
  /** iterations actually run (each = one decode) */
  passes: number
}

function inv3(m: number[]): { inv: number[]; det: number } | null {
  const [a, b, c, d, e, f, g, h, i] = m as [number, number, number, number, number, number, number, number, number]
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
  if (!(det > 1e-9)) return null
  const inv = [e * i - f * h, -(b * i - c * h), b * f - c * e, -(d * i - f * g), a * i - c * g, -(a * f - c * d), d * h - e * g, -(a * h - b * g), a * e - b * d].map(
    (v) => v / det,
  )
  return { inv, det }
}

/** State per frame from a decode result (switches at each event's frame). */
export function statesPerFrame(r: DecodeResult, frames: number): CubeState[] {
  const out: CubeState[] = []
  let s = r.initialState
  let k = 0
  for (let f = 0; f < frames; f++) {
    while (k < r.events.length && r.events[k]!.frame <= f) s = applyMove(s, r.events[k++]!.move)
    out.push(s)
  }
  return out
}

export function fitColours(analyses: readonly FrameAnalysis[], r: DecodeResult, guardMs = 60): (ColourGaussian | null)[] {
  const states = statesPerFrame(r, analyses.length)
  const busy = (t: number) => r.events.some((e) => t >= e.t - guardMs && t <= e.t + e.duration + guardMs)
  const acc = Array.from({ length: NUM_COLORS }, () => [] as [number, number, number][])
  analyses.forEach((a, f) => {
    if (a.obs.quality < 0.9 || busy(a.obs.t)) return
    const s = states[f]!
    for (let k = 0; k < a.obs.facelets.length; k++) {
      acc[s[a.obs.facelets[k]!]!]!.push([a.features[k * 3]!, a.features[k * 3 + 1]!, a.features[k * 3 + 2]!])
    }
  })
  return acc.map((xs) => {
    if (xs.length < 20) return null
    // robust centre: coordinate-wise median, then drop the farthest 15%
    const med = [0, 1, 2].map((c) => xs.map((x) => x[c]!).sort((p, q) => p - q)[xs.length >> 1]!)
    const d = xs.map((x) => (x[0] - med[0]!) ** 2 + (x[1] - med[1]!) ** 2 + (x[2] - med[2]!) ** 2)
    const cut = [...d].sort((p, q) => p - q)[Math.floor(d.length * 0.85)]!
    const keep = xs.filter((_, i) => d[i]! <= cut)
    const mean = [0, 1, 2].map((c) => keep.reduce((sum, x) => sum + x[c]!, 0) / keep.length) as [number, number, number]
    const cov = new Array<number>(9).fill(0)
    for (const x of keep)
      for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) cov[p * 3 + q]! += ((x[p]! - mean[p]!) * (x[q]! - mean[q]!)) / keep.length
    for (let p = 0; p < 3; p++) cov[p * 4]! += 0.01 // regularise (feature units²)
    const iv = inv3(cov)
    if (!iv) return null
    return { mean, icov: iv.inv, logNorm: -0.5 * Math.log(iv.det), samples: keep.length }
  })
}

/** Recompute observation likelihoods from fitted colours (falls back to the tracker's for unfitted colours). */
export function reweight(analyses: readonly FrameAnalysis[], colours: readonly (ColourGaussian | null)[]): FrameObservation[] {
  return analyses.map((a) => {
    const n = a.obs.facelets.length
    const probs = new Float32Array(n * NUM_COLORS)
    for (let k = 0; k < n; k++) {
      const x = [a.features[k * 3]!, a.features[k * 3 + 1]!, a.features[k * 3 + 2]!]
      const ll = new Array<number>(NUM_COLORS)
      let max = -Infinity
      for (let c = 0; c < NUM_COLORS; c++) {
        const g = colours[c]
        if (!g) { ll[c] = Math.log(Math.max(1e-6, a.obs.probs[k * NUM_COLORS + c]!)) - 3; continue }
        const d = [x[0]! - g.mean[0], x[1]! - g.mean[1], x[2]! - g.mean[2]]
        let m = 0
        for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) m += d[p]! * g.icov[p * 3 + q]! * d[q]!
        ll[c] = g.logNorm - 0.5 * m
        max = Math.max(max, ll[c]!)
      }
      let sum = 0
      for (let c = 0; c < NUM_COLORS; c++) { const v = Math.exp(ll[c]! - max); probs[k * NUM_COLORS + c] = v; sum += v }
      for (let c = 0; c < NUM_COLORS; c++) probs[k * NUM_COLORS + c] = probs[k * NUM_COLORS + c]! / sum
    }
    return { ...a.obs, probs }
  })
}

export function decodeVideo(analyses: readonly FrameAnalysis[], opts: VideoDecodeOptions = {}): VideoDecodeResult {
  const run = (obs: FrameObservation[]) =>
    opts.initial
      ? decode(obs, { ...opts.decode, initial: opts.initial, final: opts.final === undefined ? 'solved' : opts.final })
      : decodeBackward(obs, { ...opts.decode, final: SOLVED })
  let obs = analyses.map((a) => a.obs)
  let r = run(obs)
  let colours: (ColourGaussian | null)[] = []
  const iters = opts.iterations ?? 2
  let passes = 1
  for (let it = 0; it < iters; it++) {
    colours = fitColours(analyses, r)
    if (colours.every((c) => !c)) break
    obs = reweight(analyses, colours)
    const next = run(obs)
    passes++
    const same = next.events.length === r.events.length && next.events.every((e, i) => e.move.family === r.events[i]!.move.family && e.move.amount === r.events[i]!.move.amount)
    r = next
    if (same) break
  }
  const g = inferGrip(r.events, r.initialState, r.finalState)
  return { ...r, events: g.events, initialState: g.initialState, finalState: g.finalState, obs, colours, passes }
}
