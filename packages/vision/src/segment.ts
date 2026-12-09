import { crop, downscale, rgbToLab, type RGBAImage, type Rect } from './image.ts'

/*
 * Sticker candidates: connected regions of near-uniform colour whose shape is
 * a (projected) square. Pixels are joined when neighbouring Lab colours are
 * close; the dark plastic between stickers (or the groove on stickerless
 * cubes) separates them. Shape test: for any affine image of a filled square,
 * area / sqrt(det(covariance)) = 12, independent of size and viewing angle.
 */

export interface Blob {
  /** full-resolution image coordinates */
  cx: number
  cy: number
  /** covariance of pixel positions (full-resolution px²) */
  sxx: number
  sxy: number
  syy: number
  /** pixel area (full resolution) */
  area: number
  /** mean colour (Lab) */
  L: number
  a: number
  b: number
  /** mean colour (sRGB 0..255) */
  r: number
  g: number
  bl: number
}

export interface SegmentOptions {
  /** Working width; frames are box-downscaled by an integer factor to at most this (default 480). */
  maxWidth?: number
  /** Max Lab distance between neighbouring pixels in the same region. */
  joinDeltaE?: number
  /** Colour gradient (Lab, over 2 px) above which a pixel counts as edge. */
  edgeDeltaE?: number
  /** Area bounds as fractions of the frame area. */
  minAreaFrac?: number
  maxAreaFrac?: number
}

class UnionFind {
  p: Int32Array
  constructor(n: number) {
    this.p = new Int32Array(n).map((_, i) => i)
  }
  find(x: number): number {
    const p = this.p
    while (p[x] !== x) {
      p[x] = p[p[x]!]!
      x = p[x]!
    }
    return x
  }
  union(a: number, b: number) {
    const ra = this.find(a)
    const rb = this.find(b)
    if (ra !== rb) this.p[ra] = rb
  }
}

/** Blobs inside a region of interest, in full-image coordinates. */
export function findBlobsIn(img: RGBAImage, roi: Rect | null, opts: SegmentOptions = {}): Blob[] {
  if (!roi) return findBlobs(img, opts)
  const x0 = Math.max(0, Math.floor(roi.x)), y0 = Math.max(0, Math.floor(roi.y))
  const sub = crop(img, roi)
  // area bounds are relative to the processed region
  return findBlobs(sub, { ...opts, maxAreaFrac: opts.maxAreaFrac ?? 0.08 }).map((b) => ({ ...b, cx: b.cx + x0, cy: b.cy + y0 }))
}

export function findBlobs(img: RGBAImage, opts: SegmentOptions = {}): Blob[] {
  const factor = Math.max(1, Math.ceil(img.width / (opts.maxWidth ?? 480)))
  const small = downscale(img, factor)
  const { width: w, height: h } = small
  const n = w * h
  // 3x3 box blur then Lab
  const L = new Float32Array(n)
  const A = new Float32Array(n)
  const B = new Float32Array(n)
  const RGB = new Float32Array(n * 3)
  const d = small.data
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let r = 0, g = 0, bl = 0, c = 0
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx, yy = y + dy
          if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue
          const o = (yy * w + xx) * 4
          r += d[o]!; g += d[o + 1]!; bl += d[o + 2]!; c++
        }
      const [l, a, b] = rgbToLab(Math.round(r / c), Math.round(g / c), Math.round(bl / c))
      const i = y * w + x
      L[i] = l; A[i] = a; B[i] = b
      RGB[i * 3] = r / c; RGB[i * 3 + 1] = g / c; RGB[i * 3 + 2] = bl / c
    }

  const tau = opts.joinDeltaE ?? 7
  const tau2 = tau * tau
  const de2 = (i: number, j: number) => {
    const dl = L[i]! - L[j]!, da = A[i]! - A[j]!, db = B[i]! - B[j]!
    return dl * dl + da * da + db * db
  }
  // edge pixels (central-difference colour gradient) never join a region, so
  // blurred borders cannot chain a sticker into the dark body
  const edge = new Uint8Array(n)
  const g2 = (opts.edgeDeltaE ?? 2.2 * tau) ** 2
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x
      if (de2(i - 1, i + 1) > g2 || de2(i - w, i + w) > g2) edge[i] = 1
    }
  const uf = new UnionFind(n)
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x
      if (edge[i]) continue
      if (x + 1 < w && !edge[i + 1] && de2(i, i + 1) < tau2) uf.union(i, i + 1)
      if (y + 1 < h && !edge[i + w] && de2(i, i + w) < tau2) uf.union(i, i + w)
    }
  // re-attach each edge pixel to the single closest-coloured neighbouring
  // region (never bridging two regions), restoring sticker extent
  const lim = (2 * tau) ** 2
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x
      if (!edge[i]) continue
      let best = -1, bd = lim
      for (const j of [i - 1, i + 1, i - w, i + w]) {
        if (edge[j]) continue
        const d2 = de2(i, j)
        if (d2 < bd) { bd = d2; best = j }
      }
      if (best >= 0) uf.p[i] = uf.find(best)
    }

  // accumulate moments per root
  const idx = new Int32Array(n).fill(-1)
  const acc: number[][] = [] // [count, sx, sy, sxx, sxy, syy, sL, sa, sb, sr, sg, sb]
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x
      const r = uf.find(i)
      let k = idx[r]!
      if (k < 0) {
        k = acc.length
        idx[r] = k
        acc.push([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
      }
      const s = acc[k]!
      s[0]!++
      s[1]! += x; s[2]! += y
      s[3]! += x * x; s[4]! += x * y; s[5]! += y * y
      s[6]! += L[i]!; s[7]! += A[i]!; s[8]! += B[i]!
      s[9]! += RGB[i * 3]!; s[10]! += RGB[i * 3 + 1]!; s[11]! += RGB[i * 3 + 2]!
    }

  const minA = Math.max(8, (opts.minAreaFrac ?? 0.00015) * n)
  const maxA = (opts.maxAreaFrac ?? 0.04) * n
  const out: Blob[] = []
  for (const s of acc) {
    const c = s[0]!
    if (c < minA || c > maxA) continue
    const mx = s[1]! / c, my = s[2]! / c
    // +1/12: pixel extent (each pixel is a unit square)
    const sxx = s[3]! / c - mx * mx + 1 / 12
    const sxy = s[4]! / c - mx * my
    const syy = s[5]! / c - my * my + 1 / 12
    const det = sxx * syy - sxy * sxy
    if (det <= 0) continue
    const ratio = c / Math.sqrt(det)
    if (ratio < 10.3 || ratio > 13.2) continue
    // elongation (foreshortening) limit: eigenvalue ratio
    const tr = sxx + syy
    const disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det))
    const l1 = tr / 2 + disc, l2 = tr / 2 - disc
    if (l2 <= 0 || l1 / l2 > 30) continue
    const f2 = factor * factor
    out.push({
      cx: (mx + 0.5) * factor,
      cy: (my + 0.5) * factor,
      sxx: sxx * f2,
      sxy: sxy * f2,
      syy: syy * f2,
      area: c * f2,
      L: s[6]! / c,
      a: s[7]! / c,
      b: s[8]! / c,
      r: s[9]! / c,
      g: s[10]! / c,
      bl: s[11]! / c,
    })
  }
  return out
}
