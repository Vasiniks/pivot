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
 * Whole-video decoding:
 *   calibrate colours for this video (unsupervised clustering of every
 *   confidently seen sticker, matched to the reference palette up to an
 *   illuminant offset) -> decode -> optional decoder-labelled EM ->
 *   re-express the result in the most plausible grip.
 */

export interface VideoDecodeOptions {
  /** Known start state (scramble applied to solved); otherwise decode backward from solved. */
  initial?: CubeState
  /** End constraint for forward decoding (default: solved). */
  final?: CubeState | 'solved' | null
  /** decoder-labelled colour EM passes after the first decode (default 0) */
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

function minMaha(x: readonly number[], colours: readonly (ColourGaussian | null)[]): number {
  let min = Infinity
  for (const g of colours) {
    if (!g) continue
    const d = [x[0]! - g.mean[0], x[1]! - g.mean[1], x[2]! - g.mean[2]]
    let m = 0
    for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) m += d[p]! * g.icov[p * 3 + q]! * d[q]!
    min = Math.min(min, m)
  }
  return min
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
      // a model read that fits no colour well (hand, glare) carries no information
      const outlier = a.modelRead[k] && minMaha(x, colours) > 16
      const mix = outlier ? 0 : a.modelRead[k] ? 0.75 : 1
      for (let c = 0; c < NUM_COLORS; c++) probs[k * NUM_COLORS + c] = (mix * probs[k * NUM_COLORS + c]!) / sum + (1 - mix) / NUM_COLORS
    }
    return { ...a.obs, probs }
  })
}

function gaussianFrom(xs: readonly (readonly number[])[]): ColourGaussian | null {
  if (xs.length < 12) return null
  const mean = [0, 1, 2].map((c) => xs.reduce((sum, x) => sum + x[c]!, 0) / xs.length) as [number, number, number]
  const cov = new Array<number>(9).fill(0)
  for (const x of xs) for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) cov[p * 3 + q]! += ((x[p]! - mean[p]!) * (x[q]! - mean[q]!)) / xs.length
  for (let p = 0; p < 3; p++) cov[p * 4]! += 0.01
  const iv = inv3(cov)
  return iv ? { mean, icov: iv.inv, logNorm: -0.5 * Math.log(iv.det), samples: xs.length } : null
}

function permutations(n: number): number[][] {
  if (n === 1) return [[0]]
  const out: number[][] = []
  for (const p of permutations(n - 1)) for (let i = 0; i <= p.length; i++) out.push([...p.slice(0, i), n - 1, ...p.slice(i)])
  return out
}
const PERMS6 = permutations(NUM_COLORS)

/**
 * Unsupervised colour calibration for one video: k-means (k = 6) over every
 * confidently seen sticker, then the cluster -> colour assignment that best
 * matches the reference palette up to a global illuminant offset. Uses only
 * the fact that a cube has six well-separated sticker colours, not the
 * decoder's output, so a consistent misread cannot confirm itself.
 */
export function clusterColours(analyses: readonly FrameAnalysis[], reference: readonly (readonly number[])[], offset: readonly number[]): (ColourGaussian | null)[] {
  const xs: number[][] = []
  for (const a of analyses) {
    if (a.obs.quality < 0.9) continue
    for (let k = 0; k < a.obs.facelets.length; k++) if (!a.modelRead[k]) xs.push([a.features[k * 3]!, a.features[k * 3 + 1]!, a.features[k * 3 + 2]!])
  }
  if (xs.length < 60) return []
  // brightness varies with shading; cluster on chroma, with brightness lightly weighted
  const w = [1, 1, 0.5]
  const d2 = (x: readonly number[], c: readonly number[]) => w.reduce((s, wk, k) => s + wk * (x[k]! - c[k]!) ** 2, 0)
  let cent = reference.map((r) => [r[0]! + offset[0]!, r[1]! + offset[1]!, r[2]!])
  let assign = new Int32Array(xs.length)
  for (let it = 0; it < 20; it++) {
    let changed = 0
    xs.forEach((x, i) => {
      let b = 0, bd = Infinity
      cent.forEach((c, k) => { const d = d2(x, c); if (d < bd) { bd = d; b = k } })
      if (assign[i] !== b) changed++
      assign[i] = b
    })
    cent = cent.map((c, k) => {
      const mem = xs.filter((_, i) => assign[i] === k)
      return mem.length ? [0, 1, 2].map((q) => mem.reduce((s, x) => s + x[q]!, 0) / mem.length) : c
    })
    if (!changed) break
  }
  // cluster -> colour id: best permutation with a fitted chroma offset
  let best = PERMS6[0]!, bestCost = Infinity
  for (const p of PERMS6) {
    const o = [0, 1].map((q) => cent.reduce((s, c, k) => s + c[q]! - reference[p[k]!]![q]!, 0) / NUM_COLORS)
    const cost = cent.reduce((s, c, k) => {
      const r = reference[p[k]!]!
      return s + (c[0]! - r[0]! - o[0]!) ** 2 + (c[1]! - r[1]! - o[1]!) ** 2
    }, 0)
    if (cost < bestCost) { bestCost = cost; best = p }
  }
  const out: (ColourGaussian | null)[] = new Array(NUM_COLORS).fill(null)
  for (let k = 0; k < NUM_COLORS; k++) out[best[k]!] = gaussianFrom(xs.filter((_, i) => assign[i] === k))
  return out
}

export interface DecodeVideoColourOptions {
  /**
   * The tracker's colour model (reference palette + illuminant offset). When
   * given, colours are calibrated for this video by clustering before decoding.
   */
  colourModel?: { reference: readonly (readonly number[])[]; offset: readonly number[] }
}

export function decodeVideo(analyses: readonly FrameAnalysis[], opts: VideoDecodeOptions & DecodeVideoColourOptions = {}): VideoDecodeResult {
  const run = (obs: FrameObservation[]) =>
    opts.initial
      ? decode(obs, { ...opts.decode, initial: opts.initial, final: opts.final === undefined ? 'solved' : opts.final })
      : decodeBackward(obs, { ...opts.decode, final: SOLVED })
  let obs = analyses.map((a) => a.obs)
  let colours: (ColourGaussian | null)[] = []
  if (opts.colourModel) {
    const c0 = clusterColours(analyses, opts.colourModel.reference, opts.colourModel.offset)
    if (c0.length && c0.every(Boolean)) {
      colours = c0
      obs = reweight(analyses, colours)
    }
  }
  let r = run(obs)
  // decoder-labelled EM refinement is off by default: measured to hurt, as a
  // consistent misread can confirm itself through the decoded states
  const iters = opts.iterations ?? 0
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
