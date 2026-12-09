/*
 * Sticker colour sampling and classification.
 * Colours are compared in CIE Lab (ΔE76), against references captured from
 * the user's own cube under their own lighting (centre calibration). This is
 * the approach with the best published results for varying lighting; see
 * docs/research/vision.md.
 */

export type RGB = readonly [number, number, number]
export type Lab = readonly [number, number, number]

const srgbToLinear = (c: number) => {
  const v = c / 255
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
}

export function rgbToLab([r, g, b]: RGB): Lab {
  const R = srgbToLinear(r)
  const G = srgbToLinear(g)
  const B = srgbToLinear(b)
  // D65
  const X = (0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047
  const Y = 0.2126 * R + 0.7152 * G + 0.0722 * B
  const Z = (0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.08883
  const f = (t: number) => (t > 216 / 24389 ? Math.cbrt(t) : (841 / 108) * t + 4 / 29)
  const fx = f(X)
  const fy = f(Y)
  const fz = f(Z)
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)]
}

export const deltaE = (a: Lab, b: Lab) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])

/** Nominal references used only before calibration. */
export const NOMINAL_RGB: Record<number, RGB> = {
  0: [235, 235, 230], // white
  1: [200, 30, 40], // red
  2: [20, 160, 80], // green
  3: [240, 200, 30], // yellow
  4: [240, 120, 20], // orange
  5: [30, 90, 200], // blue
}

export type References = Record<number, Lab>

export const nominalReferences = (): References =>
  Object.fromEntries(Object.entries(NOMINAL_RGB).map(([k, v]) => [k, rgbToLab(v)])) as References

export interface Classification {
  color: number
  /** 0..1: how clearly the nearest reference beats the runner-up. */
  confidence: number
  distance: number
}

export function classify(rgb: RGB, refs: References): Classification {
  const lab = rgbToLab(rgb)
  const ds = Object.entries(refs)
    .map(([k, ref]) => ({ color: Number(k), d: deltaE(lab, ref) }))
    .sort((a, b) => a.d - b.d)
  const [best, second] = ds
  if (!best) throw new Error('No colour references')
  const confidence = second ? Math.max(0, Math.min(1, (second.d - best.d) / (second.d + 1e-6))) : 1
  return { color: best.color, confidence, distance: best.d }
}

/**
 * Median colour of the central part of each cell of a 3x3 grid inside
 * `rect` of an RGBA image. Median resists specular glare and sticker edges.
 */
export function sampleGrid(
  img: { data: Uint8ClampedArray; width: number; height: number },
  rect: { x: number; y: number; size: number },
  inner = 0.45,
): RGB[] {
  const out: RGB[] = []
  const cell = rect.size / 3
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const cx = rect.x + (c + 0.5) * cell
      const cy = rect.y + (r + 0.5) * cell
      const half = (cell * inner) / 2
      const rs: number[] = []
      const gs: number[] = []
      const bs: number[] = []
      for (let y = Math.floor(cy - half); y < cy + half; y += 2) {
        for (let x = Math.floor(cx - half); x < cx + half; x += 2) {
          if (x < 0 || y < 0 || x >= img.width || y >= img.height) continue
          const i = (y * img.width + x) * 4
          rs.push(img.data[i]!)
          gs.push(img.data[i + 1]!)
          bs.push(img.data[i + 2]!)
        }
      }
      const med = (a: number[]) => (a.sort((p, q) => p - q), a[Math.floor(a.length / 2)] ?? 0)
      out.push([med(rs), med(gs), med(bs)])
    }
  }
  return out
}

/** Mean luma (0..255) of an RGBA image, for the lighting check. */
export function meanLuma(img: { data: Uint8ClampedArray }): number {
  let s = 0
  let n = 0
  for (let i = 0; i < img.data.length; i += 16) {
    s += 0.2126 * img.data[i]! + 0.7152 * img.data[i + 1]! + 0.0722 * img.data[i + 2]!
    n++
  }
  return n ? s / n : 0
}
