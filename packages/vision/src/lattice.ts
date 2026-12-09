import type { Blob } from './segment.ts'

/*
 * Face lattices: 3x3 grids of sticker blobs. A sticker's covariance gives the
 * local affine frame of its face: in the sticker's own (square) frame the
 * neighbouring sticker centres sit at a fixed Mahalanobis distance
 * sqrt(12)/fill (fill = sticker size / sticker pitch), along orthogonal
 * directions. That lets us propose grid axes from any sticker and two
 * neighbours, count supporting stickers, then fit a homography
 * (grid -> image) to the supporters and re-match under perspective.
 */

/** Homography as row-major 3x3, mapping grid (i, j, 1) to image (x, y, w). */
export type Homography = readonly number[]

export interface Lattice {
  /** blob per cell, index (j + 1) * 3 + (i + 1), or null when not seen */
  cells: (Blob | null)[]
  H: Homography
  count: number
  /** RMS reprojection error of matched cells, in units of the sticker pitch */
  residual: number
}

export function applyH(H: Homography, i: number, j: number): [number, number] {
  const w = H[6]! * i + H[7]! * j + H[8]!
  return [(H[0]! * i + H[1]! * j + H[2]!) / w, (H[3]! * i + H[4]! * j + H[5]!) / w]
}

/** Solve a small dense linear system (Gaussian elimination, partial pivoting). */
export function solve(M: number[][], v: number[]): number[] | null {
  const n = v.length
  const a = M.map((r, i) => [...r, v[i]!])
  for (let c = 0; c < n; c++) {
    let p = c
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r]![c]!) > Math.abs(a[p]![c]!)) p = r
    if (Math.abs(a[p]![c]!) < 1e-12) return null
    ;[a[c], a[p]] = [a[p]!, a[c]!]
    for (let r = 0; r < n; r++) {
      if (r === c) continue
      const k = a[r]![c]! / a[c]![c]!
      for (let k2 = c; k2 <= n; k2++) a[r]![k2]! -= k * a[c]![k2]!
    }
  }
  return a.map((r, i) => r[n]! / r[i]!)
}

/** Least-squares homography (h33 = 1) from >= 4 grid->image correspondences. */
export function fitHomography(pts: { i: number; j: number; x: number; y: number }[]): Homography | null {
  if (pts.length < 4) return null
  // normalise image coordinates for conditioning
  let mx = 0, my = 0
  for (const p of pts) { mx += p.x; my += p.y }
  mx /= pts.length; my /= pts.length
  let sd = 0
  for (const p of pts) sd += Math.hypot(p.x - mx, p.y - my)
  const s = sd / pts.length || 1
  const N = Array.from({ length: 8 }, () => new Array<number>(8).fill(0))
  const r = new Array<number>(8).fill(0)
  const addRow = (row: number[], val: number) => {
    for (let a = 0; a < 8; a++) {
      r[a]! += row[a]! * val
      for (let b = 0; b < 8; b++) N[a]![b]! += row[a]! * row[b]!
    }
  }
  for (const p of pts) {
    const x = (p.x - mx) / s, y = (p.y - my) / s
    addRow([p.i, p.j, 1, 0, 0, 0, -p.i * x, -p.j * x], x)
    addRow([0, 0, 0, p.i, p.j, 1, -p.i * y, -p.j * y], y)
  }
  const h = solve(N, r)
  if (!h) return null
  // denormalise: x = s * xn + mx
  const Hn = [...h, 1]
  return [
    s * Hn[0]! + mx * Hn[6]!, s * Hn[1]! + mx * Hn[7]!, s * Hn[2]! + mx * Hn[8]!,
    s * Hn[3]! + my * Hn[6]!, s * Hn[4]! + my * Hn[7]!, s * Hn[5]! + my * Hn[8]!,
    Hn[6]!, Hn[7]!, Hn[8]!,
  ]
}

function invCov(b: Blob): [number, number, number] {
  const det = b.sxx * b.syy - b.sxy * b.sxy
  return [b.syy / det, -b.sxy / det, b.sxx / det]
}

function maha2(ic: [number, number, number], dx: number, dy: number) {
  return ic[0] * dx * dx + 2 * ic[1] * dx * dy + ic[2] * dy * dy
}

export interface LatticeOptions {
  /** accepted range of neighbour Mahalanobis distance (covers sticker fill ~0.7..0.98) */
  neighbourRange?: [number, number]
  minCells?: number
}

export function findLattices(blobs: readonly Blob[], opts: LatticeOptions = {}): Lattice[] {
  const [lo, hi] = opts.neighbourRange ?? [2.6, 6.6]
  const minCells = opts.minCells ?? 5
  const ics = blobs.map(invCov)
  // neighbour lists (mutual, similar size)
  const nbrs: number[][] = blobs.map(() => [])
  for (let p = 0; p < blobs.length; p++)
    for (let q = p + 1; q < blobs.length; q++) {
      const A = blobs[p]!, B = blobs[q]!
      const ar = A.area / B.area
      if (ar > 3 || ar < 1 / 3) continue
      const dx = B.cx - A.cx, dy = B.cy - A.cy
      // geometric mean of both stickers' metrics (perspective changes shape across a face)
      const m = Math.sqrt(Math.sqrt(maha2(ics[p]!, dx, dy) * maha2(ics[q]!, dx, dy)))
      if (m >= lo && m <= hi) {
        nbrs[p]!.push(q)
        nbrs[q]!.push(p)
      }
    }

  const nearest = (x: number, y: number, tol: number, refArea: number) => {
    let best = -1, bd = tol * tol
    for (let k = 0; k < blobs.length; k++) {
      const b = blobs[k]!
      const ar = b.area / refArea
      if (ar > 3 || ar < 1 / 3) continue
      const d = (b.cx - x) ** 2 + (b.cy - y) ** 2
      if (d < bd) { bd = d; best = k }
    }
    return best
  }

  interface Cand { cells: number[]; H: Homography; count: number; residual: number }
  const cands: Cand[] = []
  const seen = new Set<string>()
  for (let a = 0; a < blobs.length; a++) {
    const A = blobs[a]!
    const ic = ics[a]!
    const ns = nbrs[a]!
    for (let x = 0; x < ns.length; x++)
      for (let y = x + 1; y < ns.length; y++) {
        const B = blobs[ns[x]!]!, C = blobs[ns[y]!]!
        const u = [B.cx - A.cx, B.cy - A.cy] as const
        const v = [C.cx - A.cx, C.cy - A.cy] as const
        const uu = maha2(ic, u[0], u[1]), vv = maha2(ic, v[0], v[1])
        const uv = ic[0] * u[0] * v[0] + ic[1] * (u[0] * v[1] + u[1] * v[0]) + ic[2] * u[1] * v[1]
        if (Math.abs(uv) / Math.sqrt(uu * vv) > 0.3) continue
        if (uu / vv > 1.8 || vv / uu > 1.8) continue
        // affine prediction over a 5x5 neighbourhood, choose the best 3x3 window
        const tol = 0.3 * Math.min(Math.hypot(...u), Math.hypot(...v))
        const hit: number[][] = []
        for (let j = -2; j <= 2; j++) {
          const row: number[] = []
          for (let i = -2; i <= 2; i++)
            row.push(i === 0 && j === 0 ? a : nearest(A.cx + i * u[0] + j * v[0], A.cy + i * u[1] + j * v[1], tol, A.area))
          hit.push(row)
        }
        let bestW: [number, number] = [0, 0], bestC = -1
        for (let j0 = -2; j0 <= 0; j0++)
          for (let i0 = -2; i0 <= 0; i0++) {
            let c = 0
            for (let j = j0; j < j0 + 3; j++) for (let i = i0; i < i0 + 3; i++) if (hit[j + 2]![i + 2]! >= 0) c++
            if (c > bestC) { bestC = c; bestW = [i0, j0] }
          }
        if (bestC < Math.max(4, minCells - 1)) continue
        let pts: { i: number; j: number; k: number }[] = []
        for (let j = 0; j < 3; j++)
          for (let i = 0; i < 3; i++) {
            const k = hit[bestW[1] + j + 2]![bestW[0] + i + 2]!
            if (k >= 0) pts.push({ i: i - 1, j: j - 1, k })
          }
        const key = pts.map((p) => p.k).sort((p, q) => p - q).join(',')
        if (seen.has(key)) continue
        seen.add(key)
        // perspective refinement: fit, re-match, refit
        let H: Homography | null = null
        for (let it = 0; it < 2; it++) {
          H = fitHomography(pts.map((p) => ({ i: p.i, j: p.j, x: blobs[p.k]!.cx, y: blobs[p.k]!.cy })))
          if (!H) break
          const next: typeof pts = []
          for (let j = -1; j <= 1; j++)
            for (let i = -1; i <= 1; i++) {
              const [px, py] = applyH(H, i, j)
              const [qx, qy] = applyH(H, i + 1, j)
              const [rx, ry] = applyH(H, i, j + 1)
              const pitch = Math.min(Math.hypot(qx - px, qy - py), Math.hypot(rx - px, ry - py))
              const k = nearest(px, py, 0.3 * pitch, A.area)
              if (k >= 0) next.push({ i, j, k })
            }
          if (next.length < 4) { H = null; break }
          pts = next
        }
        if (!H || pts.length < minCells) continue
        // per-cell error in pitch units; drop the worst cell while it is an
        // outlier (e.g. a sticker on a layer that is mid-turn), then refit
        const errs = (Hm: Homography) =>
          pts.map((p) => {
            const [px, py] = applyH(Hm, p.i, p.j)
            const [qx, qy] = applyH(Hm, p.i + 0.5, p.j + 0.5)
            const [rx, ry] = applyH(Hm, p.i - 0.5, p.j - 0.5)
            const pitch = Math.hypot(qx - rx, qy - ry) / Math.SQRT2
            return ((blobs[p.k]!.cx - px) ** 2 + (blobs[p.k]!.cy - py) ** 2) / (pitch * pitch)
          })
        let e2 = errs(H)
        while (pts.length > minCells) {
          let worst = 0
          for (let q = 1; q < e2.length; q++) if (e2[q]! > e2[worst]!) worst = q
          if (e2[worst]! < 0.08 * 0.08) break
          pts.splice(worst, 1)
          const H2 = fitHomography(pts.map((p) => ({ i: p.i, j: p.j, x: blobs[p.k]!.cx, y: blobs[p.k]!.cy })))
          if (!H2) break
          H = H2
          e2 = errs(H)
        }
        const se = e2.reduce((x, y) => x + y, 0)
        const cells = new Array<number>(9).fill(-1)
        for (const p of pts) cells[(p.j + 1) * 3 + (p.i + 1)] = p.k
        // no blob may fill two cells
        if (new Set(pts.map((p) => p.k)).size !== pts.length) continue
        cands.push({ cells, H, count: pts.length, residual: Math.sqrt(se / pts.length) })
      }
  }

  // greedy selection: most cells, then lowest residual; blobs used once
  cands.sort((p, q) => q.count - p.count || p.residual - q.residual)
  const used = new Set<number>()
  const out: Lattice[] = []
  for (const c of cands) {
    if (c.residual > 0.08) continue
    if (c.cells.some((k) => k >= 0 && used.has(k))) continue
    for (const k of c.cells) if (k >= 0) used.add(k)
    out.push({ cells: c.cells.map((k) => (k >= 0 ? blobs[k]! : null)), H: c.H, count: c.count, residual: c.residual })
  }
  return out
}
