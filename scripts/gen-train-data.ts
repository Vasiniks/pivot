/**
 * Rendered training data for the cube detector (training/).
 *
 *   node scripts/gen-train-data.ts <outDir> <firstShard> <shardCount> [size=256] [perShard=500]
 *
 * Each shard is `shard_NNNN.u8` (perShard × size × size × 3 RGB bytes) plus
 * `shard_NNNN.json` with, per image: the 8 cube corners projected to pixels
 * (with whether a face next to the corner points at the camera), the centre of
 * every camera-facing tile, and the scene parameters. A shard is written to a
 * temporary name and renamed when complete, so a reader never sees a partial one.
 */
import { mkdirSync, renameSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { SOLVED, applyAlg, randomMoveScramble, seededRandom, type Move, type Vec3 } from '@pivot/cube-engine'
import { STANDARD_COLORS, matVec, renderCube, type Mat3, type MoveAnimation } from '@pivot/vision'

const [outDir, first = '0', count = '1', sizeArg = '256', perArg = '500'] = process.argv.slice(2)
if (!outDir) {
  console.error('usage: gen-train-data.ts <outDir> <firstShard> <shardCount> [size] [perShard]')
  process.exit(1)
}
const SIZE = Number(sizeArg), PER = Number(perArg)
mkdirSync(outDir, { recursive: true })

/** Uniformly random rotation (from a random unit quaternion). */
function randomRotation(rand: () => number): Mat3 {
  const u1 = rand(), u2 = rand() * 2 * Math.PI, u3 = rand() * 2 * Math.PI
  const a = Math.sqrt(1 - u1), b = Math.sqrt(u1)
  const [w, x, y, z] = [a * Math.sin(u2), a * Math.cos(u2), b * Math.sin(u3), b * Math.cos(u3)]
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ]
}

const jitter = (c: readonly number[], rand: () => number, k: number) =>
  c.map((v) => Math.max(0, Math.min(255, v + (rand() - 0.5) * 2 * k))) as unknown as [number, number, number]

for (let s = Number(first); s < Number(first) + Number(count); s++) {
  const rand = seededRandom(1000 + s * 7919)
  const pixels = new Uint8Array(PER * SIZE * SIZE * 3)
  const labels: unknown[] = []
  for (let i = 0; i < PER; i++) {
    const focal = SIZE * (0.8 + rand() * 0.9)
    // cube edge length on screen: 30% tiny (5-15%, like wide competition shots), else 12-45%
    const frac = rand() < 0.3 ? 0.05 + rand() * 0.1 : 0.12 + rand() * 0.33
    const dist = (focal * 3.2) / (frac * SIZE)
    // centre anywhere, sometimes partly out of frame
    const spread = rand() < 0.85 ? 0.6 : 1.1
    const sx = (rand() - 0.5) * spread, sy = (rand() - 0.5) * spread
    const T: Vec3 = [(sx * SIZE * dist) / focal, (sy * SIZE * dist) / focal, -dist]
    const R = randomRotation(rand)
    const state = applyAlg(SOLVED, randomMoveScramble(25, rand))
    const stickerless = rand() < 0.7
    const colours = STANDARD_COLORS.map((c) => jitter(c, rand, 22))
    const bodyColor = stickerless
      ? rand() < 0.75 ? jitter([34, 34, 38], rand, 20) : jitter([220, 220, 215], rand, 20)
      : jitter([22, 22, 24], rand, 12)
    let anim: MoveAnimation | undefined
    if (rand() < 0.35) {
      const move = randomMoveScramble(1, rand)[0] as Move
      anim = { move, progress: rand() }
    }
    const warm = rand() < 0.3
    const r = renderCube(state, { R, T }, {
      width: SIZE,
      height: SIZE,
      focal,
      style: stickerless ? 'stickerless' : 'stickered',
      stickerColors: colours,
      bodyColor,
      gloss: rand() * 0.6,
      lightDir: [rand() * 1.2 - 0.6, 0.4 + rand(), 0.3 + rand()],
      tint: warm ? [1, 0.85 + rand() * 0.1, 0.65 + rand() * 0.15] : [0.92 + rand() * 0.16, 0.92 + rand() * 0.16, 0.92 + rand() * 0.16],
      noise: 2 + rand() * 10,
      blur: rand() < 0.5 ? 0 : 1 + Math.floor(rand() * 2),
      clutter: Math.floor(rand() * 12),
      hands: Math.floor(rand() * 3),
      seed: Math.floor(rand() * 1e9),
    }, anim)
    const img = r.image
    const base = i * SIZE * SIZE * 3
    for (let p = 0; p < SIZE * SIZE; p++) {
      pixels[base + p * 3] = img.data[p * 4]!
      pixels[base + p * 3 + 1] = img.data[p * 4 + 1]!
      pixels[base + p * 3 + 2] = img.data[p * 4 + 2]!
    }
    // corners of the rigid body (a turning layer moves some of them slightly)
    const corners: [number, number, number][] = []
    for (const cx of [-1, 1]) for (const cy of [-1, 1]) for (const cz of [-1, 1]) {
      const pc = matVec(R, [1.5 * cx, 1.5 * cy, 1.5 * cz])
      const P: Vec3 = [pc[0] + T[0], pc[1] + T[1], pc[2] + T[2]]
      let facing = false
      for (const [k, sgn] of [[0, cx], [1, cy], [2, cz]] as const) {
        const n = matVec(R, [k === 0 ? sgn : 0, k === 1 ? sgn : 0, k === 2 ? sgn : 0])
        const fc = matVec(R, [k === 0 ? 1.5 * sgn : 0, k === 1 ? 1.5 * sgn : 0, k === 2 ? 1.5 * sgn : 0])
        const toCam: Vec3 = [-(fc[0] + T[0]), -(fc[1] + T[1]), -(fc[2] + T[2])]
        if (n[0] * toCam[0] + n[1] * toCam[1] + n[2] * toCam[2] > 0) facing = true
      }
      corners.push([SIZE / 2 + (focal * P[0]) / -P[2], SIZE / 2 - (focal * P[1]) / -P[2], facing ? 1 : 0])
    }
    labels.push({
      corners,
      tiles: r.visible.map((v) => [v.x, v.y, v.facelet]),
      R, T, focal, stickerless, turning: anim ? 1 : 0,
    })
  }
  const name = `shard_${String(s).padStart(4, '0')}`
  writeFileSync(join(outDir, `${name}.json.tmp`), JSON.stringify({ size: SIZE, count: PER, labels }))
  writeFileSync(join(outDir, `${name}.u8.tmp`), pixels)
  renameSync(join(outDir, `${name}.json.tmp`), join(outDir, `${name}.json`))
  renameSync(join(outDir, `${name}.u8.tmp`), join(outDir, `${name}.u8`))
  console.log(`${name}: ${PER} images`)
}
