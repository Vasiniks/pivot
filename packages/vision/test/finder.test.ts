import { describe, expect, it } from 'vitest'
import { FINDER_SIZE, iou, letterbox, readBoxes } from '../src/finder.ts'

describe('cube finder input/output mapping', () => {
  // a 400x200 frame: letterboxed to a 400x400 square, 100 px of grey above and below
  const img = { width: 400, height: 200, data: new Uint8ClampedArray(400 * 200 * 4).fill(255) }
  const lb = letterbox(img)

  it('letterboxes onto grey, keeping the frame centred', () => {
    const n = FINDER_SIZE * FINDER_SIZE
    expect(lb.input.length).toBe(3 * n)
    expect(lb.input[0]).toBeCloseTo(114 / 255) // top-left corner: padding
    expect(lb.input[(FINDER_SIZE / 2) * FINDER_SIZE + FINDER_SIZE / 2]).toBe(1) // centre: the white frame
    expect(lb.y0).toBe(-100)
    expect(lb.x0).toBe(0)
  })

  it('maps boxes back to frame pixels and drops duplicates', () => {
    // a box centred in the square covering the middle quarter of the frame's width
    const scores = Float32Array.from([0.9, 0.8, 0.1])
    const boxes = Float32Array.from([0.5, 0.5, 0.25, 0.25, 0.51, 0.5, 0.25, 0.25, 0.1, 0.1, 0.1, 0.1])
    const out = readBoxes(scores, boxes, lb)
    expect(out).toHaveLength(1)
    expect(out[0]!.x).toBeCloseTo(150)
    expect(out[0]!.y).toBeCloseTo(50)
    expect(out[0]!.width).toBeCloseTo(100)
    expect(iou(out[0]!, { x: 150, y: 50, width: 100, height: 100 })).toBeCloseTo(1)
  })
})
