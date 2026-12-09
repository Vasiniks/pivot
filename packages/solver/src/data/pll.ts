/**
 * PLL (permutation of the last layer) cases, one standard algorithm per
 * case. Algorithms are the widely taught community-standard sequences
 * (segmented into inverse/mirror pairs where the standard pair shares a
 * shape), selected here and verified against the cube engine: the inverse
 * of each algorithm produces a state whose first two layers are solved,
 * whose last layer is fully oriented, and whose last-layer permutation is
 * the case; the 21 permutations are pairwise distinct up to U turns
 * (AUF). See test/data.test.ts.
 */
export interface PllCase {
  /** Canonical case letter(s): Aa, Ab, E, F, Ga-Gd, H, Ja, Jb, Na, Nb,
   * Ra, Rb, T, Ua, Ub, V, Y, Z. */
  readonly id: string
  /** Algorithm that permutes the last layer into place (U on top). */
  readonly alg: string
}

export const PLL_CASES: readonly PllCase[] = [
  { id: 'Aa', alg: "x R2 D2 R U R' D2 R U' R x'" },
  { id: 'Ab', alg: "x R' U R' D2 R U' R' D2 R2 x'" },
  { id: 'E', alg: "x' R U' R' D R U R' D' R U R' D R U' R' D' x" },
  { id: 'F', alg: "x R2 D2 R U R' D2 R U' R x' U' M2 U M2 U M' U2 M2 U2 M'" },
  { id: 'Ga', alg: "L2 U L' U L' U' L U' L2 U' D L' U L D'" },
  { id: 'Gb', alg: "D L' U' L D' U L2 U L' U L U' L U' L2" },
  { id: 'Gc', alg: "R2 U' R U' R U R' U R2 U D' R U' R' D" },
  { id: 'Gd', alg: "D' R U R' D U' R2 U' R U' R' U R' U R2" },
  { id: 'H', alg: "M2 U M2 U2 M2 U M2" },
  { id: 'Ja', alg: "R' U L' U2 R U' R' U2 R L" },
  { id: 'Jb', alg: "R L U2 L' U' L U2 R' U L'" },
  { id: 'Na', alg: "R' U L' U2 R U' R' U2 R L U R' U L' U2 R U' R' U2 R L" },
  { id: 'Nb', alg: "L U' R U2 L' U L U2 L' R' U' L U' R U2 L' U L U2 L' R'" },
  { id: 'Ra', alg: "L2 F' L' U' L' U L F L' U2 L U2 L'" },
  { id: 'Rb', alg: "R' U2 R U2 R' F R U R' U' R' F' R2" },
  { id: 'T', alg: "R U R' U' R' F R2 U' R' U' R U R' F'" },
  { id: 'Ua', alg: "R U' R U R U R U' R' U' R2" },
  { id: 'Ub', alg: "R2 U R U R' U' R' U' R' U R'" },
  { id: 'V', alg: "R' U R' d' R' F' R2 U' R' U R' F R F y'" },
  { id: 'Y', alg: "F R U' R' U' R U R' F' R U R' U' R' F R F'" },
  { id: 'Z', alg: "M2 U M2 U M' U2 M2 U2 M' U2" },
]
