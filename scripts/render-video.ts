/*
 * Render a synthetic solve to an MP4 (needs ffmpeg) with a ground-truth JSON
 * next to it, for testing the in-browser video analysis end to end.
 * Run: node scripts/render-video.ts out.mp4 [seed] [stickerless]
 */
import { spawn } from 'node:child_process'
import { writeFileSync } from 'node:fs'
import { formatAlg, formatMove } from '@pivot/cube-engine'
import { syntheticVideo } from '@pivot/vision'
import { solveCase } from './lib-cases.ts'

const out = process.argv[2] ?? 'synthetic.mp4'
const seed = Number(process.argv[3] ?? 1)
const stickerless = process.argv[4] === 'stickerless'
const { scramble, solution, held } = solveCase(seed)
const v = syntheticVideo(held, solution, { seed, width: 640, height: 480, ...(stickerless ? { render: { stickerScale: 0.95, bodyColor: [40, 40, 44] } } : {}) })
const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${v.config.width}x${v.config.height}`, '-r', String(v.config.fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', out], { stdio: ['pipe', 'inherit', 'inherit'] })
for (let f = 0; f < v.frameCount; f++) {
  const img = v.render(f)
  if (!ff.stdin.write(Buffer.from(img.data.buffer))) await new Promise((r) => ff.stdin.once('drain', r))
}
ff.stdin.end()
await new Promise((r) => ff.on('close', r))
writeFileSync(out.replace(/\.mp4$/, '.truth.json'), JSON.stringify({ scramble: formatAlg(scramble), solution: v.truth.map((e) => ({ move: formatMove(e.move), t: Math.round(e.t), duration: Math.round(e.duration) })) }, null, 1))
console.log(out, v.frameCount, 'frames; scramble', formatAlg(scramble))
console.log('truth', v.truth.map((e) => formatMove(e.move)).join(' '))
