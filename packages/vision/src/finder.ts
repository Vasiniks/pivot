import type { RGBAImage, Rect } from './image.ts'

/*
 * Learned cube finder (D-FINE nano, trained in training/train_dfine.py and
 * exported by training/export_onnx.py). This module only prepares the input
 * and reads the output; running the network is injected, so the same code
 * serves onnxruntime-web in the browser and onnxruntime-node in tests.
 *
 * Input: the frame letterboxed onto a 640x640 square of grey 114, RGB in [0,1],
 * planar (1,3,640,640). Output: per query a cube probability and a box
 * (cx, cy, w, h in [0,1] of the square).
 */

export const FINDER_SIZE = 640
const GREY = 114 / 255

export interface FinderBox extends Rect {
  score: number
}

export type FinderRun = (input: Float32Array) => Promise<{ scores: Float32Array; boxes: Float32Array }>

export interface Letterbox {
  input: Float32Array
  x0: number
  y0: number
  scale: number
}

/** Letterbox an RGBA frame into the finder's planar float input (nearest-neighbour; the frame is usually larger). */
export function letterbox(img: RGBAImage, size = FINDER_SIZE): Letterbox {
  const side = Math.max(img.width, img.height)
  const x0 = (img.width - side) / 2, y0 = (img.height - side) / 2
  const scale = size / side
  const n = size * size
  const input = new Float32Array(3 * n).fill(GREY)
  const d = img.data
  for (let y = 0; y < size; y++) {
    const sy = Math.floor(y / scale + y0)
    if (sy < 0 || sy >= img.height) continue
    const row = sy * img.width
    for (let x = 0; x < size; x++) {
      const sx = Math.floor(x / scale + x0)
      if (sx < 0 || sx >= img.width) continue
      const o = (row + sx) * 4, p = y * size + x
      input[p] = d[o]! / 255
      input[n + p] = d[o + 1]! / 255
      input[2 * n + p] = d[o + 2]! / 255
    }
  }
  return { input, x0, y0, scale }
}

/** Cube boxes in frame pixels, best first, with overlapping duplicates removed. */
export function readBoxes(scores: Float32Array, boxes: Float32Array, lb: Letterbox, threshold = 0.3, size = FINDER_SIZE): FinderBox[] {
  const out: FinderBox[] = []
  for (let q = 0; q < scores.length; q++) {
    const s = scores[q]!
    if (s < threshold) continue
    const cx = boxes[q * 4]! * size, cy = boxes[q * 4 + 1]! * size, w = boxes[q * 4 + 2]! * size, h = boxes[q * 4 + 3]! * size
    out.push({ score: s, x: (cx - w / 2) / lb.scale + lb.x0, y: (cy - h / 2) / lb.scale + lb.y0, width: w / lb.scale, height: h / lb.scale })
  }
  out.sort((a, b) => b.score - a.score)
  const kept: FinderBox[] = []
  for (const b of out) if (kept.every((k) => iou(k, b) < 0.5)) kept.push(b)
  return kept
}

export function iou(a: Rect, b: Rect): number {
  const ix = Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x))
  const iy = Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y))
  const i = ix * iy
  const u = a.width * a.height + b.width * b.height - i
  return u > 0 ? i / u : 0
}

/**
 * Runs the finder at most every `intervalMs` and keeps following one cube:
 * among the boxes it prefers the one overlapping the cube it followed before
 * (or the tracker's own estimate), so a second solver or a spare cube does not
 * steal the box once a cube is being followed.
 */
export class CubeFinderRunner {
  private last: { box: FinderBox; t: number } | null = null
  private lastRun = -Infinity
  private readonly run: FinderRun
  private readonly opts: { intervalMs?: number; holdMs?: number; threshold?: number }
  constructor(run: FinderRun, opts: { intervalMs?: number; holdMs?: number; threshold?: number } = {}) {
    this.run = run
    this.opts = opts
  }

  /** The cube box for this frame: fresh if due (or if `lost`), else the last one while recent. */
  async box(img: RGBAImage, t: number, lost: boolean, near: Rect | null = null): Promise<FinderBox | null> {
    const due = t - this.lastRun >= (this.opts.intervalMs ?? 200) || (lost && t - this.lastRun >= 66)
    if (due) {
      this.lastRun = t
      const lb = letterbox(img)
      const { scores, boxes } = await this.run(lb.input)
      const found = readBoxes(scores, boxes, lb, this.opts.threshold ?? 0.3)
      const ref = near ?? this.last?.box ?? null
      const pick = ref
        ? found.map((b) => ({ b, s: b.score + 1.5 * iou(b, ref) })).sort((p, q) => q.s - p.s)[0]?.b
        : found[0]
      if (pick) this.last = { box: pick, t }
    }
    if (this.last && t - this.last.t <= (this.opts.holdMs ?? 600)) return this.last.box
    return null
  }

  reset() {
    this.last = null
    this.lastRun = -Infinity
  }
}
