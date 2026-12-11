import { describe, expect, it } from 'vitest'
import { SOLVED, applyAlg, applyMove, formatMove, parseAlg, type CubeState, type Move } from '../src/index.ts'
import { guideComplete, startGuide, stepGuide, type ScrambleGuide } from '../src/scrambleGuide.ts'

const SCR = "R2 U F' L2 D"
function run(turns: string) {
  const moves = parseAlg(SCR)
  let g: ScrambleGuide = startGuide(moves, applyAlg(SOLVED, moves))
  let s: CubeState = SOLVED
  for (const m of parseAlg(turns)) {
    s = applyMove(s, m)
    g = stepGuide(g, m, s)
  }
  return { g, s, plan: g.plan.map((p) => formatMove(p.move) + (p.fix ? '!' : '') + (p.partial ? '~' : '')).join(' ') }
}

describe('scramble guide', () => {
  it('ticks off correct turns and completes', () => {
    const { g, s } = run(SCR)
    expect(guideComplete(g, s)).toBe(true)
    expect(g.mistakes).toBe(0)
    expect(g.done).toBe(5)
  })

  it('accepts a double turn as two quarter turns, either way', () => {
    expect(run('R').plan).toBe("R~ U F' L2 D")
    expect(run("R'").plan).toBe("R'~ U F' L2 D")
    expect(run("R' R'").g.mistakes).toBe(0)
    expect(run("R' R'").plan).toBe("U F' L2 D")
  })

  it('turns the wrong way: the rest of that face is fixed', () => {
    const r = run("R2 U'")
    expect(r.plan).toBe("U2! F' L2 D")
    expect(r.g.mistakes).toBe(1)
  })

  it('wrong face: undo first, and the undo merges with further turns of that face', () => {
    expect(run('R2 F').plan).toBe("F'! U F' L2 D")
    expect(run('R2 F F').plan).toBe("F2! U F' L2 D")
    const back = run("R2 F F'")
    expect(back.plan).toBe("U F' L2 D")
  })

  it('always leads to the scramble state after random mistakes', () => {
    const faces = ['U', 'D', 'R', 'L', 'F', 'B']
    let seed = 7
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647)
    for (let trial = 0; trial < 200; trial++) {
      const moves = parseAlg(SCR)
      const target = applyAlg(SOLVED, moves)
      let g = startGuide(moves, target), s: CubeState = SOLVED
      for (let k = 0; k < 40 && !guideComplete(g, s) && !g.lost; k++) {
        // follow the guide, with a 20% chance of a random wrong turn
        const m: Move = rnd() < 0.2 ? parseAlg(faces[Math.floor(rnd() * 6)]! + (rnd() < 0.5 ? "'" : ''))[0]! : g.plan[0]!.move
        s = applyMove(s, m)
        g = stepGuide(g, m, s)
      }
      if (!g.lost) expect(guideComplete(g, s)).toBe(true)
    }
  })

  it('a cube that does not match the plan is reported lost', () => {
    const moves = parseAlg(SCR)
    const g = startGuide(moves, applyAlg(SOLVED, moves))
    // the cube was not solved to begin with
    const s = applyAlg(SOLVED, 'B R2')
    expect(stepGuide(g, parseAlg('R2')[0]!, s).lost).toBe(true)
  })
})
