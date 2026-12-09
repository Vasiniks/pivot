import { FACE_FAMILIES, familyAxis, type Amount, type FaceFamily, type Move } from './notation.ts'

/** Deterministic PRNG (mulberry32) so scrambles can be shared by seed. */
export function seededRandom(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/**
 * Random-move scramble (face turns only). No two consecutive moves on the
 * same face, and no three on the same axis (e.g. R L R).
 *
 * NOTE: this is not a WCA random-state scramble. Random-state scrambling
 * needs a two-phase solver and is tracked separately.
 */
export function randomMoveScramble(length = 20, random: () => number = Math.random): Move[] {
  const amounts: Amount[] = [1, -1, 2]
  const out: Move[] = []
  while (out.length < length) {
    const fam = FACE_FAMILIES[Math.floor(random() * 6)] as FaceFamily
    const prev = out[out.length - 1]
    const prev2 = out[out.length - 2]
    if (prev && prev.family === fam) continue
    if (
      prev &&
      prev2 &&
      familyAxis(prev.family).axis === familyAxis(fam).axis &&
      familyAxis(prev2.family).axis === familyAxis(fam).axis
    )
      continue
    out.push({ family: fam, amount: amounts[Math.floor(random() * 3)]! })
  }
  return out
}
