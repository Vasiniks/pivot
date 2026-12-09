/**
 * OLL (orientation of the last layer) cases 1-57, with one standard
 * algorithm per case. Audiences of these sequences: algorithms are the
 * widely taught community-standard sequences (Sune, Anti-Sune, Pi, the
 * F-trigger family, wide-move triggers, trigger compositions and their
 * mirrors/inverses), selected and arranged here and verified against the
 * cube engine: the inverse of each algorithm produces a state whose first
 * two layers are solved and whose last-layer orientation pattern is the
 * case, and all 57 patterns are distinct up to U rotation. See
 * test/data.test.ts. Case numbers follow the common Badmephisto/SpeedCubeDB
 * numbering for the well-known anchors (Sune 27, Anti-Sune 26, Pi 44,
 * H 21); a few numbers within shape groups are best-effort.
 */
export interface OllCase {
  /** Canonical case number, 1-57. */
  readonly id: number
  /** Common nickname, when there is an established one. */
  readonly name?: string
  /** Shape family used for grouping in trainers. */
  readonly group: string
  /** Algorithm that orients the last layer (U on top in engine colours). */
  readonly alg: string
}

export const OLL_CASES: readonly OllCase[] = [
  { id: 1, group: 'Dot', alg: "R U2 R2 F R F' U2 R' F R F'" },
  { id: 2, group: 'Dot', alg: "F' L F L' U2 F' L F L2 U2 L" },
  { id: 3, group: 'Dot', alg: "f R U R' U' f' U F R U R' U' F'" },
  { id: 4, group: 'Dot', alg: "f R U R' U' f' U' F R U R' U' F'" },
  { id: 5, group: 'Dot', alg: "l U L' U L U2 l' R U2 R' U2 R' F R F'" },
  { id: 6, group: 'Dot', alg: "L' U2 L U2 L F' L' F r' U' R U' R' U2 r" },
  { id: 7, group: 'Dot', alg: "R U R' U R' F R F' U2 R' F R F'" },
  { id: 8, group: 'Dot', alg: "L' U2 L2 F' L' F U2 L F' L' F R U2 R2 U' R2 U' R2 U2 R" },
  { id: 9, group: 'Mixed', alg: "F' L' U' L U F2 U R U' R' F'" },
  { id: 10, group: 'Mixed', alg: "R U2 R' U' R U R' U2 M' U R U' r'" },
  { id: 11, group: 'Mixed', alg: "F' L' U' L U L' U' L U F" },
  { id: 12, group: 'Mixed', alg: "F U F' R U2 R' U2 R' F R2 U R' F'" },
  { id: 13, group: 'Mixed', alg: "r' U' R U' R' U R U' R' U2 r" },
  { id: 14, group: 'Mixed', alg: "F R U R' U' R U R' U' F'" },
  { id: 15, group: 'Mixed', alg: "f R U R' U' R U R' U' f'" },
  { id: 16, group: 'Mixed', alg: "R U2 R2 U' R U' R' U2 F R F'" },
  { id: 17, group: 'Mixed', alg: "F' L' U' L U F R U R' U R U2 R'" },
  { id: 18, group: 'Mixed', alg: "F R U R' U' F' r U R' U' r' F R F'" },
  { id: 19, group: 'Mixed', alg: "l U2 L' U' L U' l'" },
  { id: 20, group: 'Mixed', alg: "F R U R' U' F'" },
  { id: 21, name: 'H', group: 'H-shape', alg: "R U R' U' M' U R U' r'" },
  { id: 22, group: 'Mixed', alg: "r' U' R U' R' U2 r" },
  { id: 23, group: 'Mixed', alg: "F R U R' U' F' U F R U R' U' F'" },
  { id: 24, group: 'Mixed', alg: "l U L' U L U2 l'" },
  { id: 25, group: 'Mixed', alg: "r U R' U' r' F R2 U R' U' F'" },
  { id: 26, name: 'Anti-Sune', group: 'OCLL', alg: "R U2 R' U' R U' R'" },
  { id: 27, name: 'Sune', group: 'OCLL', alg: "R U R' U R U2 R'" },
  { id: 28, group: 'Mixed', alg: "F R U R' U' F' R U2 R' U' R U' R'" },
  { id: 29, group: 'Mixed', alg: "R U R' U R' F R F' R U2 R'" },
  { id: 30, group: 'Mixed', alg: "R U R' U' R' F R2 U R' U' F'" },
  { id: 31, group: 'Mixed', alg: "F' U' L' U L F" },
  { id: 32, group: 'Mixed', alg: "L' U2 L U L' U L R U R' U' R' F R F'" },
  { id: 33, group: 'Mixed', alg: "F U R U' R' F'" },
  { id: 34, group: 'Mixed', alg: "R U' R U R U R U' R' U' R' U R' U' R' F R F'" },
  { id: 35, group: 'Mixed', alg: "F' L' U' L U F R U2 R' U' R U' R'" },
  { id: 36, group: 'Mixed', alg: "R U R' U' R' F R F' R' U' R U' R' U2 R" },
  { id: 37, group: 'Mixed', alg: "R U R' U R U' R' U' R' F R F'" },
  { id: 38, group: 'Mixed', alg: "L' U' L U L F' L' F2 R U R' U' F'" },
  { id: 39, group: 'Mixed', alg: "R U R' U R U2 R' F R U R' U' F'" },
  { id: 40, group: 'Mixed', alg: "F' L' U' L U F R U R' U' R' F R F'" },
  { id: 41, group: 'Mixed', alg: "R U2 R2 F R F' R U2 R'" },
  { id: 42, group: 'Mixed', alg: "F R' F' R U R U' R'" },
  { id: 43, group: 'Mixed', alg: "r' U2 R U R' U r" },
  { id: 44, name: 'Pi', group: 'Pi-shape', alg: "R U2 R2 U' R2 U' R2 U2 R" },
  { id: 45, group: 'Mixed', alg: "F R U R' U' F' R' U' R U' R' U2 R" },
  { id: 46, group: 'Mixed', alg: "R' U' R U' R' U2 R F R U R' U' F'" },
  { id: 47, group: 'Mixed', alg: "l U L' U L U2 l' R' U' R U' R' U2 R" },
  { id: 48, group: 'Mixed', alg: "F R U R' U' F' R U R' U R U2 R'" },
  { id: 49, group: 'Line', alg: "r U R' U' M U R U' R'" },
  { id: 50, group: 'Mixed', alg: "F' L' U' L U F U' F' L' U' L U F" },
  { id: 51, group: 'Mixed', alg: "R U R' U' R' F R F'" },
  { id: 52, group: 'OCLL', alg: "R U R' U R U' R' U R U2 R'" },
  { id: 53, group: 'Mixed', alg: "l U L' U L U2 l' F R U R' U' F'" },
  { id: 54, group: 'Mixed', alg: "R U R' U' R' F R F' R U R' U R U2 R'" },
  { id: 55, group: 'OCLL', alg: "R U R' U R U2 R2 U' R U' R' U2 R" },
  { id: 56, group: 'OCLL', alg: "r U R' U' r' F R F'" },
  { id: 57, group: 'OCLL', alg: "F R' F' r U R U' r'" },
]
