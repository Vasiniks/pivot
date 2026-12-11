/*
 * Smart-cube recordings -> training labels.
 *
 * Moves each "Download for training" pair (pivot-*.json + its video) from
 * ~/Downloads (or the folders given) into assets/footage/smartcube/ and writes
 * <name>.labels.json beside it:
 *   start      facelet string the solve started from, and where it came from:
 *              the cube's report, or the scramble shown (a cube scrambled while
 *              off still believes it is solved), whichever ends solved
 *   moves      every turn with its time on the video's clock (ms): the cube's
 *              own clock fitted to the browser clock (removes Bluetooth jitter)
 *   fit        clock fit quality
 *
 * Run: node scripts/ingest-smartcube.ts [folder ...]
 */
import { existsSync, mkdirSync, readFileSync, readdirSync, renameSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'
import { SOLVED, applyAlg, fromFaceletString, invertAlg, isSolved, parseAlg, statesEqual, toFaceletString } from '@pivot/cube-engine'

interface Raw { move: string; hostT: number | null; cubeT: number | null }
interface Export {
  format: string
  video: string
  session: { id: string; initialState: string; scramble: { alg: string }; timing: Record<string, number | null>; status: string; video: { mediaOffset: number } | null }
  sensor: { device: string; t0: number; moves: Raw[]; states: { hostT: number; facelets: string }[] } | null
}

const root = new URL('..', import.meta.url).pathname
const out = join(root, 'assets/footage/smartcube')
mkdirSync(out, { recursive: true })
const sources = process.argv.slice(2).length ? process.argv.slice(2) : [join(homedir(), 'Downloads')]

/** least-squares host = a + b * cube over moves with both clocks */
function fitClock(ms: Raw[]) {
  const p = ms.filter((m) => m.hostT != null && m.cubeT != null).map((m) => [m.cubeT!, m.hostT!] as const)
  if (p.length < 3) return null
  const mx = p.reduce((s, q) => s + q[0], 0) / p.length, my = p.reduce((s, q) => s + q[1], 0) / p.length
  const b = p.reduce((s, q) => s + (q[0] - mx) * (q[1] - my), 0) / p.reduce((s, q) => s + (q[0] - mx) ** 2, 0)
  const a = my - b * mx
  const res = p.map((q) => q[1] - (a + b * q[0]))
  return { a, b, sd: Math.sqrt(res.reduce((s, r) => s + r * r, 0) / res.length), max: Math.max(...res.map(Math.abs)) }
}

let n = 0
for (const dir of sources) {
  if (!existsSync(dir)) continue
  for (const f of readdirSync(dir)) {
    if (!/^pivot-.*\.json$/.test(f)) continue
    const d = JSON.parse(readFileSync(join(dir, f), 'utf8')) as Export
    if (d.format !== 'pivot-smartcube-1') continue
    const name = f.replace(/\.json$/, '')
    if (!d.sensor?.moves.length) { console.log(`${name}: no smart-cube moves, skipped`); continue }
    if (!existsSync(join(dir, d.video))) { console.log(`${name}: video ${d.video} not found next to it, skipped`); continue }

    const moves = parseAlg(d.sensor.moves.map((m) => m.move).join(' '))
    const reported = d.sensor.states[0]?.facelets ?? d.session.initialState
    const candidates = [
      { from: 'cube', state: fromFaceletString(reported) },
      { from: 'scramble', state: applyAlg(SOLVED, d.session.scramble.alg) },
    ]
    const ends = candidates.find((c) => isSolved(applyAlg(c.state, moves)))
    // DNF or an unfinished solve: the start is only known if the cube's report is trusted
    const start = ends ?? { from: 'cube (unverified: the moves do not end solved)', state: candidates[0]!.state }

    const fit = fitClock(d.sensor.moves)
    const offset = d.session.video?.mediaOffset ?? 0
    const labels = {
      source: f,
      video: d.video,
      device: d.sensor.device,
      scramble: d.session.scramble.alg,
      start: { facelets: toFaceletString(start.state), from: start.from },
      endsSolved: !!ends,
      // which start the app saved, for the record
      appStart: d.session.initialState,
      fit: fit && { rate: fit.b, residualSdMs: fit.sd, residualMaxMs: fit.max },
      moves: d.sensor.moves.map((m) => {
        const host = fit && m.cubeT != null ? fit.a + fit.b * m.cubeT : m.hostT
        return { move: m.move, t: host == null ? null : host - d.sensor!.t0 - offset, hostT: m.hostT == null ? null : m.hostT - d.sensor!.t0 - offset, cubeT: m.cubeT }
      }),
      timing: d.session.timing,
    }
    // sanity: undoing the moves from solved must give the start, when the solve ended solved
    if (ends && !statesEqual(start.state, applyAlg(SOLVED, invertAlg(moves)))) throw new Error(`${name}: inconsistent start`)
    renameSync(join(dir, d.video), join(out, d.video))
    renameSync(join(dir, f), join(out, f))
    writeFileSync(join(out, `${name}.labels.json`), JSON.stringify(labels, null, 1))
    n++
    console.log(`${name}: ${moves.length} moves, start from ${start.from}, ends solved ${!!ends}, clock fit sd ${fit ? fit.sd.toFixed(1) : '-'} ms`)
  }
}
console.log(`${n} recording(s) ingested into ${out}`)
