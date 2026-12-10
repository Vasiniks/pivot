/*
 * Run the tracker on a real video file (any format ffmpeg reads) and write an
 * overlay video showing what was detected, plus tracking statistics. If the
 * clip ends with the cube solved, also decodes the moves backward from there.
 * There is no ground truth for these clips: the overlay is for inspection.
 *
 * Run: node scripts/run-real.ts clip.webm [out.mp4] [--width 960] [--from s] [--to s] [--scramble "..."]
 */
import { spawn } from 'node:child_process'
import { SOLVED, applyAlg, formatMove, parseAlg } from '@pivot/cube-engine'
import { CubeTracker, applyH, decodeVideo, type FrameAnalysis, type RGBAImage } from '@pivot/vision'

const args = process.argv.slice(2)
const flag = (n: string) => {
  const i = args.indexOf(n)
  if (i < 0) return undefined
  const v = args[i + 1]
  args.splice(i, 2)
  return v
}
const maxWidth = Number(flag('--width') ?? 960)
const from = flag('--from')
const to = flag('--to')
const scramble = flag('--scramble')
const [input, output] = args
if (!input) throw new Error('usage: node scripts/run-real.ts clip [out.mp4]')

// probe size and frame rate
const probe = await run('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,r_frame_rate', '-of', 'csv=p=0', input])
const [w0, h0, rate] = probe.trim().split(',')
const [rn, rd] = rate!.split('/').map(Number)
const fps = rn! / (rd ?? 1)
const scale = Math.min(1, maxWidth / Number(w0))
const W = Math.round((Number(w0) * scale) / 2) * 2
const H = Math.round((Number(h0) * scale) / 2) * 2

const dec = spawn('ffmpeg', [
  '-v', 'error', ...(from ? ['-ss', from] : []), ...(to ? ['-to', to] : []), '-i', input,
  '-vf', `scale=${W}:${H}`, '-f', 'rawvideo', '-pix_fmt', 'rgba', '-',
])
const enc = output
  ? spawn('ffmpeg', ['-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${W}x${H}`, '-r', String(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', output], { stdio: ['pipe', 'inherit', 'inherit'] })
  : null

const dbgLines: string[] = []
const tracker = new CubeTracker(process.env.DBG ? { debug: (d) => { if (d.candidates.length) dbgLines.push(`${d.frame} ${d.chosen ? 'OK ' : 'no '} ` + d.candidates.map((c) => `${c.from}:${c.score?.toFixed(2) ?? 'fail'}(e${c.edge?.toFixed(2)} u${c.uniform?.toFixed(2)})`).join(' ')) } } : {})
const analyses: FrameAnalysis[] = []
const frameBytes = W * H * 4
let buf = Buffer.alloc(0)
let frame = 0
let ms = 0
const faceHist = [0, 0, 0, 0]
const PALETTE = [[240, 240, 240], [220, 30, 30], [20, 180, 70], [250, 220, 0], [255, 130, 0], [30, 90, 230]]

for await (const chunk of dec.stdout) {
  buf = Buffer.concat([buf, chunk as Buffer])
  while (buf.length >= frameBytes) {
    const data = new Uint8ClampedArray(buf.subarray(0, frameBytes))
    buf = buf.subarray(frameBytes)
    const img: RGBAImage = { width: W, height: H, data }
    const t = (frame * 1000) / fps
    const t0 = performance.now()
    const a = tracker.process(img, t)
    ms += performance.now() - t0
    analyses.push(a)
    faceHist[Math.min(3, a.faces.length)]!++
    if (enc) {
      drawOverlay(img, a)
      if (!enc.stdin!.write(Buffer.from(img.data.buffer))) await new Promise((r) => enc.stdin!.once('drain', r))
    }
    frame++
  }
}
enc?.stdin!.end()
if (enc) await new Promise((r) => enc.on('close', r))

if (process.env.DBG) console.log(dbgLines.join('\n'))
const tracked = analyses.filter((a) => a.obs.facelets.length > 0).length
const posed = analyses.filter((a) => a.body).length
const stickers = analyses.reduce((s, a) => s + a.obs.facelets.length, 0)
console.log(`${input}: ${frame} frames at ${W}x${H}, ${fps.toFixed(2)} fps`)
console.log(`cube found in ${((100 * tracked) / frame).toFixed(1)}% of frames; faces per frame 0/1/2/3: ${faceHist.join('/')}; mean stickers per tracked frame ${(stickers / Math.max(1, tracked)).toFixed(1)}`)
console.log(`pose available in ${((100 * posed) / frame).toFixed(1)}% of frames; tracker ${(ms / frame).toFixed(1)} ms/frame; focal ${analyses.at(-1)?.focal.toFixed(0)}`)

const initial = scramble ? applyAlg(SOLVED, parseAlg(scramble)) : undefined
const r = decodeVideo(analyses, { colourModel: tracker.colour, ...(initial ? { initial } : {}) })
console.log(`decoded ${r.events.length} moves (${initial ? 'forward from scramble' : 'backward from solved end'}), end constraint met: ${r.finalConstraintMet}`)
console.log(r.events.map((e) => `${formatMove(e.move)}@${(e.t / 1000).toFixed(2)}${e.confidence < 0.6 ? '?' : ''}`).join(' '))

function drawOverlay(img: RGBAImage, a: FrameAnalysis) {
  if (a.roi) rect(img, a.roi.x, a.roi.y, a.roi.width, a.roi.height, [120, 120, 120])
  if (a.body && a.centre) {
    // fitted cube: its 12 edges
    const B = a.body, c = a.centre
    const P = (x: number, y: number, z: number) => {
      const p = [c[0] + 1.5 * (B[0] * x + B[1] * y + B[2] * z), c[1] + 1.5 * (B[3] * x + B[4] * y + B[5] * z), c[2] + 1.5 * (B[6] * x + B[7] * y + B[8] * z)]
      return [img.width / 2 - (a.focal * p[0]!) / p[2]!, img.height / 2 + (a.focal * p[1]!) / p[2]!]
    }
    for (const [u, v] of [[0, 1], [1, 2], [0, 2]] as const)
      for (const s1 of [-1, 1]) for (const s2 of [-1, 1]) {
        const p = [0, 0, 0], q = [0, 0, 0]
        const w = 3 - u - v
        p[u] = s1; p[v] = s2; p[w] = -1; q[u] = s1; q[v] = s2; q[w] = 1
        line(img, P(p[0]!, p[1]!, p[2]!), P(q[0]!, q[1]!, q[2]!), [255, 0, 255])
      }
  }
  for (const f of a.faces) {
    const sh = f.shift ?? [0, 0]
    const pts = ([[-1.5, -1.5], [1.5, -1.5], [1.5, 1.5], [-1.5, 1.5]] as const).map(([i, j]) => applyH(f.lattice.H, i - sh[0], j - sh[1]))
    const c = f.consistent ? [60, 90, 255] : [255, 170, 0]
    for (let k = 0; k < 4; k++) line(img, pts[k]!, pts[(k + 1) % 4]!, c)
  }
  a.cells.forEach((c, k) => {
    let best = 0
    for (let q = 1; q < 6; q++) if (a.obs.probs[k * 6 + q]! > a.obs.probs[k * 6 + best]!) best = q
    dot(img, c.x, c.y, a.modelRead[k] ? 2 : 3, PALETTE[best]!, a.modelRead[k] === 1)
  })
}

function put(img: RGBAImage, x: number, y: number, c: readonly number[]) {
  x = Math.round(x); y = Math.round(y)
  if (x < 0 || y < 0 || x >= img.width || y >= img.height) return
  const o = (y * img.width + x) * 4
  img.data[o] = c[0]!; img.data[o + 1] = c[1]!; img.data[o + 2] = c[2]!
}
function line(img: RGBAImage, p: readonly number[], q: readonly number[], c: readonly number[]) {
  const n = Math.ceil(Math.hypot(q[0]! - p[0]!, q[1]! - p[1]!))
  for (let i = 0; i <= n; i++) {
    const x = p[0]! + ((q[0]! - p[0]!) * i) / Math.max(1, n), y = p[1]! + ((q[1]! - p[1]!) * i) / Math.max(1, n)
    put(img, x, y, c); put(img, x + 1, y, c); put(img, x, y + 1, c)
  }
}
function rect(img: RGBAImage, x: number, y: number, w: number, h: number, c: readonly number[]) {
  line(img, [x, y], [x + w, y], c); line(img, [x + w, y], [x + w, y + h], c)
  line(img, [x + w, y + h], [x, y + h], c); line(img, [x, y + h], [x, y], c)
}
function dot(img: RGBAImage, x: number, y: number, r: number, c: readonly number[], ring: boolean) {
  for (let dy = -r - 1; dy <= r + 1; dy++)
    for (let dx = -r - 1; dx <= r + 1; dx++) {
      const d = Math.hypot(dx, dy)
      if (d <= r) { if (!ring || d > r - 1.2) put(img, x + dx, y + dy, c) }
      else if (d <= r + 1 && !ring) put(img, x + dx, y + dy, [0, 0, 0])
    }
}

function run(cmd: string, a: string[]): Promise<string> {
  return new Promise((resolve, reject) => {
    const p = spawn(cmd, a)
    let out = ''
    p.stdout.on('data', (d) => (out += d))
    p.on('close', (code) => (code === 0 ? resolve(out) : reject(new Error(`${cmd} exited ${code}`))))
  })
}
