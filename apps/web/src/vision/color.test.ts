import { describe, expect, it } from 'vitest'
import { classify, deltaE, nominalReferences, rgbToLab, sampleGrid, type RGB } from './color.ts'

describe('colour classification', () => {
  it('Lab of white and black', () => {
    expect(rgbToLab([255, 255, 255])[0]).toBeCloseTo(100, 0)
    expect(rgbToLab([0, 0, 0])[0]).toBeCloseTo(0, 5)
  })
  it('classifies nominal colours to themselves with high confidence', () => {
    const refs = nominalReferences()
    const samples: RGB[] = [[230, 232, 228], [190, 35, 45], [25, 150, 75], [235, 205, 40], [235, 125, 30], [35, 85, 190]]
    samples.forEach((s, i) => {
      const c = classify(s, refs)
      expect(c.color).toBe(i)
      expect(c.confidence).toBeGreaterThan(0.2)
    })
  })
  it('calibrated references absorb a lighting cast', () => {
    // warm light: everything shifted toward orange
    const cast = (c: RGB): RGB => [Math.min(255, c[0] + 30), c[1], Math.max(0, c[2] - 40)]
    const refs = Object.fromEntries(
      ([[235, 235, 230], [200, 30, 40], [20, 160, 80], [240, 200, 30], [240, 120, 20], [30, 90, 200]] as RGB[]).map((c, i) => [i, rgbToLab(cast(c))]),
    )
    expect(classify(cast([200, 30, 40]), refs).color).toBe(1)
    expect(classify(cast([240, 120, 20]), refs).color).toBe(4)
  })
  it('red and orange are close but distinguishable', () => {
    expect(deltaE(rgbToLab([200, 30, 40]), rgbToLab([240, 120, 20]))).toBeGreaterThan(15)
  })
  it('sampleGrid returns the median of each cell', () => {
    const w = 30
    const data = new Uint8ClampedArray(w * w * 4)
    for (let y = 0; y < w; y++)
      for (let x = 0; x < w; x++) {
        const cell = Math.floor(y / 10) * 3 + Math.floor(x / 10)
        data.set([cell * 20, 0, 0, 255], (y * w + x) * 4)
      }
    const s = sampleGrid({ data, width: w, height: w }, { x: 0, y: 0, size: 30 })
    expect(s.map((c) => c[0])).toEqual([0, 20, 40, 60, 80, 100, 120, 140, 160])
  })
})
