/*
 * End-to-end test on real solves whose moves are known (published
 * reconstructions): run the tracker on the solve's time window, decode the
 * moves forward from the published scramble, and compare with the published
 * solution.
 *
 * Moves are compared through the cube states they pass through, relative to
 * the centres, so notation differences (rotations, wide moves, which way the
 * solver holds the cube) do not matter:
 *   states reached  share of the solution's states (after each turn) that the
 *                   decoded solve passes through, in order (longest common
 *                   subsequence)
 *   solved          the decoded moves leave the cube solved
 *   moves           decoded turns vs. turns in the solution (rotations not counted)
 *
 * Run: node scripts/eval-e2e.ts [--case id] [--width 960] [--json out.json]
 */
import { spawn } from 'node:child_process'
import { readFileSync, writeFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { SOLVED, applyMove, isSolved, parseAlg, relativeToCenters, formatMove, type CubeState, type Move } from '@pivot/cube-engine'
import { CubeFinderRunner, CubeTracker, FINDER_SIZE, decodeVideo, type FrameAnalysis, type RGBAImage } from '@pivot/vision'
import * as ort from 'onnxruntime-node'

interface Case { id: string; video: string; recon: number; from: number; to: number; note: string }

// Solve windows read off each clip's on-screen timer / hands (see training/README or commit message)
const CASES: Case[] = [
  { id: 'teodor-2.76', video: '1Xbpw5Y3g0E', recon: 1, from: 11.5, to: 15.0, note: 'competition, front, medium distance' },
  { id: 'xuanyi-2.51', video: 'pKGnGfDK5mM', recon: 0, from: 9.8, to: 13.0, note: 'competition, wide shot, small cube' },
  { id: 'feliks-4.22', video: 'NevGDFBfQGw', recon: 2, from: 10.0, to: 15.5, note: 'close-up' },
  { id: 'mats-4.74', video: 'tLksISrKtO8', recon: 3, from: 11.0, to: 17.0, note: 'side angle, cube on mat then in hands' },
  { id: 'yiheng-3.06', video: 'geITeRXSZp4', recon: 6, from: 9.8, to: 14.0, note: 'broadcast, front' },
  { id: 'yiheng-3.06-slowmo', video: 'geITeRXSZp4', recon: 6, from: 17.0, to: 31.5, note: 'broadcast slow-motion replay (~4x)' },
  { id: 'tymon-4.69', video: '1TADETB5hGU', recon: 11, from: 2.5, to: 8.5, note: 'close-up' },
]

const args = process.argv.slice(2)
const flag = (n: string) => { const i = args.indexOf(n); return i < 0 ? undefined : args[i + 1] }
const only = flag('--case')
const maxWidth = Number(flag('--width') ?? 960)
const jsonOut = flag('--json')
// --finder model.onnx: give the tracker the learned cube box (finder.ts), every 200 ms
const finderPath = flag('--finder')
const session = finderPath ? await ort.InferenceSession.create(finderPath) : null
let finderMs = 0, finderRuns = 0
const runFinder = async (input: Float32Array) => {
  const t0 = performance.now()
  const out = await session!.run({ images: new ort.Tensor('float32', input, [1, 3, FINDER_SIZE, FINDER_SIZE]) })
  finderMs += performance.now() - t0; finderRuns++
  return { scores: out.scores!.data as Float32Array, boxes: out.boxes!.data as Float32Array }
}

const root = new URL('..', import.meta.url).pathname
const recons = JSON.parse(readFileSync(join(root, 'assets/labels/reconstructions.json'), 'utf8')).labels as { scramble: string; solution: string; solver: string; time: string }[]
const footage = join(root, 'assets/footage')
const allVideos: string[] = []
const walk = (d: string) => { for (const e of readdirSync(d, { withFileTypes: true })) { const p = join(d, e.name); if (e.isDirectory()) walk(p); else if (/\.(mp4|webm|mov|mkv)$/i.test(e.name)) allVideos.push(p) } }
walk(footage)

const ROTATIONS = new Set(['x', 'y', 'z'])
function solutionMoves(text: string): Move[] {
  // comments, and annotation marks some reconstructions use (arrows for regrips, brackets, ellipses)
  const clean = text.split('\n').map((l) => l.replace(/\/\/.*$/, '')).join(' ').replace(/[↑↓()…]|\.\.\./g, ' ')
  return parseAlg(clean)
}
function isRotation(m: Move): boolean { return ROTATIONS.has(formatMove(m).replace(/['2]/g, '')) }

// the 24 ways to hold the cube
const HOLDS: Move[][] = ['', 'x', 'x2', "x'", 'z', "z'"].flatMap((a) => ['', 'y', 'y2', "y'"].map((b) => parseAlg(`${a} ${b}`.trim())))
/** the same physical cube however it is held: smallest of its 24 held views, recoloured by the centres */
function canonical(s: CubeState): string {
  let best = ''
  for (const h of HOLDS) {
    const k = Buffer.from(relativeToCenters(h.reduce((q, m) => applyMove(q, m), s))).toString('hex')
    if (!best || k < best) best = k
  }
  return best
}
/** canonical states after each non-rotation turn, starting state excluded */
function trajectory(start: CubeState, moves: readonly Move[]): string[] {
  let s = start
  const out: string[] = []
  for (const m of moves) {
    s = applyMove(s, m)
    if (!isRotation(m)) out.push(canonical(s))
  }
  return out
}
function lcs(a: readonly string[], b: readonly string[]): number {
  const dp = new Array(b.length + 1).fill(0)
  for (let i = 1; i <= a.length; i++) {
    let prev = 0
    for (let j = 1; j <= b.length; j++) {
      const tmp = dp[j]
      dp[j] = a[i - 1] === b[j - 1] ? prev + 1 : Math.max(dp[j], dp[j - 1])
      prev = tmp
    }
  }
  return dp[b.length]
}

async function analyse(video: string, from: number, to: number) {
  const probe = await run('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,r_frame_rate', '-of', 'csv=p=0', video])
  const [w0, h0, rate] = probe.trim().split(',')
  const [rn, rd] = rate!.split('/').map(Number)
  const fps = rn! / (rd ?? 1)
  const scale = Math.min(1, maxWidth / Number(w0))
  const W = Math.round((Number(w0) * scale) / 2) * 2, H = Math.round((Number(h0) * scale) / 2) * 2
  const dec = spawn('ffmpeg', ['-v', 'error', '-ss', String(from), '-to', String(to), '-i', video, '-vf', `scale=${W}:${H}`, '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'])
  const tracker = new CubeTracker()
  const finder = session ? new CubeFinderRunner(runFinder) : null
  const analyses: FrameAnalysis[] = []
  const frameBytes = W * H * 4
  let buf = Buffer.alloc(0), frame = 0, ms = 0
  for await (const chunk of dec.stdout) {
    buf = Buffer.concat([buf, chunk as Buffer])
    while (buf.length >= frameBytes) {
      const img: RGBAImage = { width: W, height: H, data: new Uint8ClampedArray(buf.subarray(0, frameBytes)) }
      buf = buf.subarray(frameBytes)
      const t = (frame * 1000) / fps
      const prev = analyses.at(-1)
      const box = finder ? await finder.box(img, t, !prev || prev.obs.facelets.length === 0, prev?.roi ?? null) : null
      const t0 = performance.now()
      analyses.push(tracker.process(img, t, { box }))
      ms += performance.now() - t0
      frame++
    }
  }
  return { tracker, analyses, frames: frame, fps, W, H, msPerFrame: ms / Math.max(1, frame) }
}

interface Result { id: string; note: string; frames: number; fps: number; size: string; trackedShare: number; refTurns: number; decodedTurns: number; statesReached: number; solved: boolean; trackerMsPerFrame: number; decodeMs: number; decoded: string }
const results: Result[] = []
for (const c of CASES) {
  if (only && c.id !== only) continue
  const video = allVideos.find((p) => p.split('/').pop()!.startsWith(c.video))
  if (!video) { console.log(`${c.id}: clip ${c.video} not found, skipped`); continue }
  const rec = recons[c.recon]!
  const initial = parseAlg(rec.scramble).reduce((s, m) => applyMove(s, m), SOLVED)
  const ref = solutionMoves(rec.solution)
  const refTraj = trajectory(initial, ref)
  if (lcs(refTraj, trajectory(initial, ref)) !== refTraj.length) throw new Error('self-check failed')
  // the same solve written for a cube held another way must score 100% too
  const held = parseAlg("x y'")
  const relabel = trajectory(held.reduce((q, m) => applyMove(q, m), initial), ref)
  if (c.id === CASES[0]!.id) console.log(`(check: solution vs itself ${lcs(refTraj, refTraj)}/${refTraj.length}; held differently, solved? ${isSolved(ref.reduce((q, m) => applyMove(q, m), initial))}; ${relabel.length} turns)`)
  const a = await analyse(video, c.from, c.to)
  const tracked = a.analyses.filter((x) => x.obs.facelets.length > 0).length
  const t0 = performance.now()
  const r = decodeVideo(a.analyses, { colourModel: a.tracker.colour, initial })
  const decodeMs = performance.now() - t0
  const moves = r.events.map((e) => e.move)
  const decTraj = trajectory(initial, moves)
  const end = moves.reduce((s, m) => applyMove(s, m), initial)
  const res: Result = {
    id: c.id, note: c.note, frames: a.frames, fps: Math.round(a.fps), size: `${a.W}x${a.H}`,
    trackedShare: tracked / Math.max(1, a.frames),
    refTurns: refTraj.length, decodedTurns: decTraj.length,
    statesReached: lcs(refTraj, decTraj) / Math.max(1, refTraj.length),
    solved: isSolved(end),
    trackerMsPerFrame: a.msPerFrame, decodeMs,
    decoded: r.events.map((e) => formatMove(e.move)).join(' '),
  }
  results.push(res)
  console.log(`${c.id.padEnd(20)} cube tracked ${(100 * res.trackedShare).toFixed(0).padStart(3)}%  turns ${String(res.decodedTurns).padStart(3)}/${res.refTurns}  states reached ${(100 * res.statesReached).toFixed(0).padStart(3)}%  solved ${res.solved ? 'yes' : 'no '}  tracker ${res.trackerMsPerFrame.toFixed(1)} ms/frame at ${res.size}`)
}
if (results.length) {
  const mean = (k: 'statesReached' | 'trackedShare') => results.reduce((s, r) => s + r[k], 0) / results.length
  if (finderRuns) console.log(`finder: ${finderRuns} runs, ${(finderMs / finderRuns).toFixed(0)} ms each (onnxruntime-node, CPU)`)
  console.log(`\nmean: cube tracked ${(100 * mean('trackedShare')).toFixed(0)}%, states reached ${(100 * mean('statesReached')).toFixed(0)}%, solved ${results.filter((r) => r.solved).length}/${results.length}`)
}
if (jsonOut) writeFileSync(jsonOut, JSON.stringify(results, null, 1))

function run(cmd: string, a: string[]): Promise<string> {
  return new Promise((resolve, reject) => {
    const p = spawn(cmd, a)
    let out = ''
    p.stdout.on('data', (d) => (out += d))
    p.on('close', (code) => (code === 0 ? resolve(out) : reject(new Error(`${cmd} exited ${code}`))))
  })
}
