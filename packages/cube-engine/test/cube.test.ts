import { describe, expect, it } from 'vitest'
import {
  ORIENTATIONS,
  SOLVED,
  applyAlg,
  applyMove,
  countMoves,
  formatAlg,
  fromFaceletString,
  invertAlg,
  isSolved,
  orientationOf,
  parseAlg,
  randomMoveScramble,
  reorient,
  seededRandom,
  simplify,
  statesEqual,
  toCubies,
  toFaceletString,
  validate,
  FACE_FAMILIES,
  WIDE_FAMILIES,
  SLICE_FAMILIES,
  ROTATION_FAMILIES,
  COLOR,
  NotationError,
  type MoveFamily,
} from '../src/index.ts'

const facelets = (alg: string) => toFaceletString(applyAlg(SOLVED, alg))
const ALL_FAMILIES: MoveFamily[] = [...FACE_FAMILIES, ...WIDE_FAMILIES, ...SLICE_FAMILIES, ...ROTATION_FAMILIES]

describe('face turns produce the standard facelet results', () => {
  it('R', () => {
    expect(facelets('R')).toBe('UUFUUFUUFRRRRRRRRRFFDFFDFFDDDBDDBDDBLLLLLLLLLUBBUBBUBB')
  })
  it('U', () => {
    expect(facelets('U')).toBe('UUUUUUUUUBBBRRRRRRRRRFFFFFFDDDDDDDDDFFFLLLLLLLLLBBBBBB')
  })
  it('F', () => {
    expect(facelets('F')).toBe('UUUUUULLLURRURRURRFFFFFFFFFRRRDDDDDDLLDLLDLLDBBBBBBBBB')
  })
  it('D, L, B are the mirror-images of U, R, F', () => {
    expect(facelets('D')).toBe('UUUUUUUUURRRRRRFFFFFFFFFLLLDDDDDDDDDLLLLLLBBBBBBBBBRRR')
    expect(facelets('L')).toBe('BUUBUUBUURRRRRRRRRUFFUFFUFFFDDFDDFDDLLLLLLLLLBBDBBDBBD')
    expect(facelets('B')).toBe('RRRUUUUUURRDRRDRRDFFFFFFFFFDDDDDDLLLULLULLULLBBBBBBBBB')
  })
})

describe('group identities', () => {
  it.each(ALL_FAMILIES)('%s four times is the identity', (fam: MoveFamily) => {
    expect(statesEqual(applyAlg(SOLVED, `${fam} ${fam} ${fam} ${fam}`), SOLVED)).toBe(true)
  })
  it.each(ALL_FAMILIES)("%s then %s' is the identity", (fam: MoveFamily) => {
    expect(statesEqual(applyAlg(SOLVED, `${fam} ${fam}'`), SOLVED)).toBe(true)
  })
  it('sexy move has order 6', () => {
    const sexy = "R U R' U'"
    let s = SOLVED
    for (let i = 0; i < 5; i++) {
      s = applyAlg(s, sexy)
      expect(isSolved(s)).toBe(false)
    }
    expect(statesEqual(applyAlg(s, sexy), SOLVED)).toBe(true)
  })
  it('T-perm has order 2', () => {
    const t = "R U R' U' R' F R2 U' R' U' R U R' F'"
    expect(isSolved(applyAlg(SOLVED, t))).toBe(false)
    expect(statesEqual(applyAlg(SOLVED, `${t} ${t}`), SOLVED)).toBe(true)
  })
  it('a scramble followed by its inverse is solved', () => {
    const scr = randomMoveScramble(25, seededRandom(42))
    expect(statesEqual(applyAlg(applyAlg(SOLVED, scr), invertAlg(scr)), SOLVED)).toBe(true)
  })
})

describe('wide, slice and rotation relationships', () => {
  const same = (a: string, b: string) => statesEqual(applyAlg(SOLVED, a), applyAlg(SOLVED, b))
  it('M = R L\' x\'', () => expect(same('M', "R L' x'")).toBe(true))
  it('E = U D\' y\'', () => expect(same('E', "U D' y'")).toBe(true))
  it('S = F\' B z', () => expect(same('S', "F' B z")).toBe(true))
  it('r = R M\'', () => expect(same('r', "R M'")).toBe(true))
  it('Rw = r', () => expect(same('Rw', 'r')).toBe(true))
  it('u = U E\'', () => expect(same('u', "U E'")).toBe(true))
  it('f = F S', () => expect(same('f', 'F S')).toBe(true))
  it('x = r L\'', () => expect(same('x', "r L'")).toBe(true))
  it('R2 and R2\' give the same state', () => expect(same('R2', "R2'")).toBe(true))
})

describe('rotations change orientation but are still "solved"', () => {
  it('y brings the red centre to the front', () => {
    const s = applyAlg(SOLVED, 'y')
    expect(orientationOf(s)).toEqual({ top: COLOR.U, front: COLOR.R })
    expect(isSolved(s)).toBe(true)
  })
  it('x brings the green centre to the top', () => {
    expect(orientationOf(applyAlg(SOLVED, 'x'))).toEqual({ top: COLOR.F, front: COLOR.D })
  })
  it('there are exactly 24 distinct orientations', () => {
    expect(new Set(ORIENTATIONS.map((o) => `${o.orientation.top}${o.orientation.front}`)).size).toBe(24)
  })
  it('facelet string is relative to centres', () => {
    expect(toFaceletString(applyAlg(SOLVED, 'x y'))).toBe(toFaceletString(SOLVED))
  })
  it('reorient undoes trailing rotations without changing pieces', () => {
    const s = applyAlg(SOLVED, "R U F x y' z2")
    const back = reorient(s, { top: COLOR.U, front: COLOR.F })
    expect(orientationOf(back)).toEqual({ top: COLOR.U, front: COLOR.F })
    expect(statesEqual(back, applyAlg(SOLVED, 'R U F'))).toBe(true)
  })
  it('a move after a rotation equals the re-labelled move without it', () => {
    // after y, the R face is the old B face
    expect(statesEqual(reorient(applyAlg(SOLVED, 'y R'), { top: COLOR.U, front: COLOR.F }), applyAlg(SOLVED, 'B'))).toBe(true)
  })
})

describe('notation', () => {
  it('parses suffixes, wide, slices, rotations, groups and comments', () => {
    expect(formatAlg(parseAlg("(R U R' U') r2 Uw' M2' x y2 // comment\nR3"))).toBe(
      "R U R' U' Rw2 Uw' M2' x y2 R'",
    )
  })
  it('rejects garbage with a position', () => {
    expect(() => parseAlg('R Q')).toThrow(NotationError)
    expect(() => parseAlg('rw')).toThrow(NotationError)
  })
  it('simplify merges and cancels same-family neighbours', () => {
    expect(formatAlg(simplify(parseAlg("R R U U' R2 R2 F"))).trim()).toBe('R2 F')
  })
  it('counts moves in each metric', () => {
    const alg = parseAlg("R U2 M x R'")
    expect(countMoves(alg, 'HTM')).toBe(5)
    expect(countMoves(alg, 'QTM')).toBe(6)
    expect(countMoves(alg, 'STM')).toBe(4)
    expect(countMoves(alg, 'ETM')).toBe(5)
  })
  it('applyMove matches applyAlg', () => {
    expect(statesEqual(applyMove(SOLVED, { family: 'R', amount: 1 }), applyAlg(SOLVED, 'R'))).toBe(true)
  })
})

describe('validation', () => {
  it('accepts solved and scrambled states', () => {
    expect(validate(SOLVED).valid).toBe(true)
    for (let seed = 1; seed < 30; seed++) {
      const s = applyAlg(SOLVED, randomMoveScramble(30, seededRandom(seed)))
      expect(validate(s)).toEqual({ valid: true, errors: [] })
      expect(validate(applyAlg(s, 'x M y2 E S z')).valid).toBe(true)
    }
  })
  it('detects a twisted corner', () => {
    const s = Uint8Array.from(SOLVED)
    // URF corner facelets: U8, R0, F2 -> rotate colours
    ;[s[8], s[9], s[20]] = [s[9]!, s[20]!, s[8]!]
    const r = validate(s)
    expect(r.valid).toBe(false)
    expect(r.errors.join()).toMatch(/Twisted corner/)
  })
  it('detects a flipped edge', () => {
    const s = Uint8Array.from(SOLVED)
    // UR edge: U5, R1
    ;[s[5], s[10]] = [s[10]!, s[5]!]
    expect(validate(s).errors.join()).toMatch(/Flipped edge/)
  })
  it('detects a parity error (two edges swapped)', () => {
    const s = Uint8Array.from(fromFaceletString(toFaceletString(SOLVED)))
    // swap UR (U5,R1) and UF (U7,F1)
    ;[s[5], s[7]] = [s[7]!, s[5]!]
    ;[s[10], s[19]] = [s[19]!, s[10]!]
    expect(validate(s).errors.join()).toMatch(/parity/)
  })
  it('detects wrong sticker counts', () => {
    const s = Uint8Array.from(SOLVED)
    s[0] = COLOR.R
    expect(validate(s).valid).toBe(false)
  })
  it('detects a mirrored colour scheme', () => {
    const s = Uint8Array.from(SOLVED)
    // swap all R and L stickers: a mirror image cube
    for (let i = 0; i < 54; i++) if (s[i] === COLOR.R) s[i] = COLOR.L
      else if (s[i] === COLOR.L) s[i] = COLOR.R
    expect(validate(s).errors.join()).toMatch(/mirrored/)
  })
  it('toCubies of solved is identity', () => {
    expect(toCubies(SOLVED)).toEqual({
      cp: [0, 1, 2, 3, 4, 5, 6, 7],
      co: [0, 0, 0, 0, 0, 0, 0, 0],
      ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
      eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    })
  })
})
