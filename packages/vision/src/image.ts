/** Minimal RGBA image, compatible with ImageData. */
export interface RGBAImage {
  width: number
  height: number
  data: Uint8ClampedArray
}

export function createImage(width: number, height: number): RGBAImage {
  return { width, height, data: new Uint8ClampedArray(width * height * 4) }
}

/** sRGB (0..255) -> CIE Lab (D65), via a 256-entry linearisation table. */
const LIN = new Float32Array(256).map((_, c) => {
  const v = c / 255
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
})
const f = (t: number) => (t > 216 / 24389 ? Math.cbrt(t) : (841 / 108) * t + 4 / 29)

export function rgbToLab(r: number, g: number, b: number): [number, number, number] {
  const R = LIN[r]!
  const G = LIN[g]!
  const B = LIN[b]!
  const X = (0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047
  const Y = 0.2126 * R + 0.7152 * G + 0.0722 * B
  const Z = (0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.08883
  const fx = f(X)
  const fy = f(Y)
  const fz = f(Z)
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)]
}

/** Per-pixel Lab planes. */
export function toLab(img: RGBAImage): { L: Float32Array; A: Float32Array; B: Float32Array } {
  const n = img.width * img.height
  const L = new Float32Array(n)
  const A = new Float32Array(n)
  const B = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const [l, a, b] = rgbToLab(img.data[i * 4]!, img.data[i * 4 + 1]!, img.data[i * 4 + 2]!)
    L[i] = l
    A[i] = a
    B[i] = b
  }
  return { L, A, B }
}

/** Nearest-neighbour-free box downscale by an integer factor. */
export function downscale(img: RGBAImage, factor: number): RGBAImage {
  if (factor <= 1) return img
  const w = Math.floor(img.width / factor)
  const h = Math.floor(img.height / factor)
  const out = createImage(w, h)
  const n = factor * factor
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let r = 0, g = 0, b = 0
      for (let dy = 0; dy < factor; dy++)
        for (let dx = 0; dx < factor; dx++) {
          const i = ((y * factor + dy) * img.width + x * factor + dx) * 4
          r += img.data[i]!
          g += img.data[i + 1]!
          b += img.data[i + 2]!
        }
      const o = (y * w + x) * 4
      out.data[o] = r / n
      out.data[o + 1] = g / n
      out.data[o + 2] = b / n
      out.data[o + 3] = 255
    }
  return out
}

export interface Rect {
  x: number
  y: number
  width: number
  height: number
}

/** Copy a rectangular region (clamped to the image). */
export function crop(img: RGBAImage, r: Rect): RGBAImage {
  const x0 = Math.max(0, Math.floor(r.x)), y0 = Math.max(0, Math.floor(r.y))
  const x1 = Math.min(img.width, Math.ceil(r.x + r.width)), y1 = Math.min(img.height, Math.ceil(r.y + r.height))
  const w = Math.max(1, x1 - x0), h = Math.max(1, y1 - y0)
  const out = createImage(w, h)
  for (let y = 0; y < h; y++) out.data.set(img.data.subarray(((y0 + y) * img.width + x0) * 4, ((y0 + y) * img.width + x0 + w) * 4), y * w * 4)
  return out
}
