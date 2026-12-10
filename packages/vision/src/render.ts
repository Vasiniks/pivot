import { faceletAt, moveGeometry, seededRandom, type CubeState, type Move, type Vec3 } from '@pivot/cube-engine'
import { createImage, type RGBAImage } from './image.ts'
import { matMul, matVec, normalize, rotX, rotY, rotZ, type Mat3 } from './math.ts'

/*
 * Software renderer for ground-truth test frames (no GPU/DOM needed).
 * Camera coordinates: x right, y up, z toward the viewer; the camera looks
 * down -z. The cube's body frame is the CubeState frame (cubie coords in
 * {-1,0,1}, cube spans ±1.5).
 */

export interface RenderPose {
  /** body -> camera rotation */
  R: Mat3
  /** cube centre in camera coordinates (z negative) */
  T: Vec3
}

export interface RenderOptions {
  width: number
  height: number
  /** focal length in pixels */
  focal?: number
  stickerColors?: readonly (readonly [number, number, number])[]
  /**
   * 'stickerless' (default): coloured tiles covering the whole cubie face with
   * rounded corners and only a hairline seam, so same-coloured neighbours
   * merge into one region, as on modern speedcubes. 'stickered': stickers
   * inset on a dark body.
   */
  style?: 'stickerless' | 'stickered'
  /** body plastic colour (the seams on stickerless cubes, the border on stickered ones) */
  bodyColor?: readonly [number, number, number]
  /** tile/sticker size as a fraction of the cubie face (default 0.975 stickerless, 0.86 stickered) */
  stickerScale?: number
  /** specular highlight strength (0..1, default 0.35 stickerless, 0.15 stickered) */
  gloss?: number
  lightDir?: Vec3
  tint?: readonly [number, number, number]
  noise?: number
  blur?: number
  clutter?: number
  hands?: number
  /** scene randomness (background, hands) */
  seed?: number
  /** per-frame sensor noise randomness */
  noiseSeed?: number
}

export const STANDARD_COLORS: readonly (readonly [number, number, number])[] = [
  [238, 238, 232], // white  (U)
  [196, 28, 38], // red    (R)
  [16, 150, 72], // green  (F)
  [244, 204, 28], // yellow (D)
  [246, 120, 18], // orange (L)
  [24, 84, 196], // blue   (B)
]

export interface RenderedSticker {
  facelet: number
  /** image-space centroid */
  x: number
  y: number
}

export interface RenderResult {
  image: RGBAImage
  visible: RenderedSticker[]
}

function project(p: Vec3, f: number, w: number, h: number): [number, number] {
  return [w / 2 + (f * p[0]) / -p[2], h / 2 - (f * p[1]) / -p[2]]
}

function fillPolygon(img: RGBAImage, pts: [number, number][], rgb: readonly [number, number, number]) {
  let minY = Infinity, maxY = -Infinity
  for (const [, y] of pts) { minY = Math.min(minY, y); maxY = Math.max(maxY, y) }
  for (let y = Math.max(0, Math.ceil(minY)); y <= Math.min(img.height - 1, Math.floor(maxY)); y++) {
    const xs: number[] = []
    for (let i = 0; i < pts.length; i++) {
      const [x1, y1] = pts[i]!
      const [x2, y2] = pts[(i + 1) % pts.length]!
      if ((y1 <= y && y2 > y) || (y2 <= y && y1 > y)) xs.push(x1 + ((y - y1) / (y2 - y1)) * (x2 - x1))
    }
    xs.sort((a, b) => a - b)
    for (let k = 0; k + 1 < xs.length; k += 2) {
      for (let x = Math.max(0, Math.ceil(xs[k]!)); x <= Math.min(img.width - 1, Math.floor(xs[k + 1]!)); x++) {
        const o = (y * img.width + x) * 4
        img.data[o] = rgb[0]
        img.data[o + 1] = rgb[1]
        img.data[o + 2] = rgb[2]
        img.data[o + 3] = 255
      }
    }
  }
}

function fillEllipse(img: RGBAImage, cx: number, cy: number, rx: number, ry: number, rot: number, rgb: readonly [number, number, number]) {
  const c = Math.cos(rot), s = Math.sin(rot)
  const r = Math.max(rx, ry)
  for (let y = Math.max(0, Math.floor(cy - r)); y <= Math.min(img.height - 1, Math.ceil(cy + r)); y++)
    for (let x = Math.max(0, Math.floor(cx - r)); x <= Math.min(img.width - 1, Math.ceil(cx + r)); x++) {
      const dx = x - cx, dy = y - cy
      const u = (dx * c + dy * s) / rx, v = (-dx * s + dy * c) / ry
      if (u * u + v * v <= 1) {
        const o = (y * img.width + x) * 4
        img.data[o] = rgb[0]; img.data[o + 1] = rgb[1]; img.data[o + 2] = rgb[2]; img.data[o + 3] = 255
      }
    }
}

const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
const scale = (a: Vec3, k: number): Vec3 => [a[0] * k, a[1] * k, a[2] * k]
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

/** In-plane unit axes for a face with the given outward normal. */
function faceAxes(n: Vec3): [Vec3, Vec3] {
  if (n[0] !== 0) return [[0, 1, 0], [0, 0, 1]]
  if (n[1] !== 0) return [[1, 0, 0], [0, 0, 1]]
  return [[1, 0, 0], [0, 1, 0]]
}

/** Right-handed rotation by `angle` radians about a body axis. */
function axisRotation(axis: 'x' | 'y' | 'z', angle: number): Mat3 {
  return axis === 'x' ? rotX(angle) : axis === 'y' ? rotY(angle) : rotZ(angle)
}

export interface MoveAnimation {
  move: Move
  /** 0 = not started, 1 = complete */
  progress: number
}

/** Tile outline in face coordinates: a square of half-size r with corners rounded by rc. */
function tileOutline(r: number, rc: number): [number, number][] {
  if (rc <= 0) return [[-r, -r], [r, -r], [r, r], [-r, r]]
  const pts: [number, number][] = []
  const corners: [number, number, number][] = [[r - rc, r - rc, 0], [-(r - rc), r - rc, 0.5], [-(r - rc), -(r - rc), 1], [r - rc, -(r - rc), 1.5]]
  for (const [cx, cy, a0] of corners)
    for (let k = 0; k <= 3; k++) {
      const a = (a0 + k / 6) * Math.PI
      pts.push([cx + rc * Math.cos(a), cy + rc * Math.sin(a)])
    }
  return pts
}

interface Quad {
  pts: Vec3[] // camera space
  rgb: readonly [number, number, number]
}

/** z-buffered convex quad fill; depth = distance along the view ray. */
function fillQuadZ(img: RGBAImage, zbuf: Float32Array, q: Quad, f: number) {
  const { width: w, height: h } = img
  const proj = q.pts.map((p) => project(p, f, w, h))
  // plane through the (planar, convex) polygon: n . X = d; Newell's normal
  let nx = 0, ny = 0, nz = 0
  for (let i = 0; i < q.pts.length; i++) {
    const a = q.pts[i]!, b = q.pts[(i + 1) % q.pts.length]!
    nx += (a[1] - b[1]) * (a[2] + b[2])
    ny += (a[2] - b[2]) * (a[0] + b[0])
    nz += (a[0] - b[0]) * (a[1] + b[1])
  }
  const n: Vec3 = [nx, ny, nz]
  const d = dot(n, q.pts[0]!)
  let minY = Infinity, maxY = -Infinity
  for (const [, y] of proj) { minY = Math.min(minY, y); maxY = Math.max(maxY, y) }
  for (let y = Math.max(0, Math.ceil(minY)); y <= Math.min(h - 1, Math.floor(maxY)); y++) {
    const xs: number[] = []
    for (let i = 0; i < proj.length; i++) {
      const [x1, y1] = proj[i]!
      const [x2, y2] = proj[(i + 1) % proj.length]!
      if ((y1 <= y && y2 > y) || (y2 <= y && y1 > y)) xs.push(x1 + ((y - y1) / (y2 - y1)) * (x2 - x1))
    }
    xs.sort((a, b) => a - b)
    for (let k = 0; k + 1 < xs.length; k += 2) {
      for (let x = Math.max(0, Math.ceil(xs[k]!)); x <= Math.min(w - 1, Math.floor(xs[k + 1]!)); x++) {
        const ray: Vec3 = [(x - w / 2) / f, -(y - h / 2) / f, -1]
        const den = dot(n, ray)
        if (den === 0) continue
        const t = d / den // point = t * ray, depth = t
        const pi = y * w + x
        if (t <= 0 || t >= zbuf[pi]!) continue
        zbuf[pi] = t
        const o = pi * 4
        img.data[o] = q.rgb[0]
        img.data[o + 1] = q.rgb[1]
        img.data[o + 2] = q.rgb[2]
        img.data[o + 3] = 255
      }
    }
  }
}

export function renderCube(state: CubeState, pose: RenderPose, opts: RenderOptions, anim?: MoveAnimation | readonly MoveAnimation[]): RenderResult {
  const { width: w, height: h } = opts
  const f = opts.focal ?? w * 1.1
  const rand = seededRandom(opts.seed ?? 1)
  const colors = opts.stickerColors ?? STANDARD_COLORS
  const stickerless = (opts.style ?? 'stickerless') === 'stickerless'
  const body = opts.bodyColor ?? (stickerless ? [34, 34, 38] : [22, 22, 24])
  const gloss = opts.gloss ?? (stickerless ? 0.35 : 0.15)
  const tint = opts.tint ?? [1, 1, 1]
  const L = opts.lightDir ?? [0.3, 0.8, 0.5]
  const ln = Math.hypot(...L)
  const light: Vec3 = [L[0] / ln, L[1] / ln, L[2] / ln]
  const img = createImage(w, h)
  const zbuf = new Float32Array(w * h).fill(Infinity)

  // background: vertical gradient + clutter rectangles (including cube-like colours)
  const bg0 = [60 + rand() * 150, 60 + rand() * 150, 60 + rand() * 150]
  const bg1 = [60 + rand() * 150, 60 + rand() * 150, 60 + rand() * 150]
  for (let y = 0; y < h; y++) {
    const k = y / h
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4
      img.data[o] = bg0[0]! * (1 - k) + bg1[0]! * k
      img.data[o + 1] = bg0[1]! * (1 - k) + bg1[1]! * k
      img.data[o + 2] = bg0[2]! * (1 - k) + bg1[2]! * k
      img.data[o + 3] = 255
    }
  }
  const clutter = opts.clutter ?? 6
  for (let i = 0; i < clutter; i++) {
    const cx = rand() * w, cy = rand() * h, rw = (0.03 + rand() * 0.15) * w, rh = (0.03 + rand() * 0.15) * h
    const col = rand() < 0.4 ? colors[Math.floor(rand() * 6)]! : ([rand() * 255, rand() * 255, rand() * 255] as const)
    fillPolygon(img, [[cx, cy], [cx + rw, cy], [cx + rw, cy + rh], [cx, cy + rh]], col)
  }

  // per-cubie geometry. Active turns are applied in order; a cubie belongs to
  // a later turn's layer by where the earlier turns put it (overlapping turns,
  // i.e. corner cutting, rotate the next layer before the last one settles).
  const anims = anim ? (Array.isArray(anim) ? anim : [anim as MoveAnimation]) : []
  const geos = anims.map((a) => ({ geo: moveGeometry(a.move), progress: a.progress }))
  const cubieRotation = (p: Vec3): Mat3 | null => {
    let M: Mat3 | null = null
    let at: Vec3 = p
    for (const { geo, progress } of geos) {
      if (!geo.inLayer(at)) continue
      const part = axisRotation(geo.axis, (geo.quarterTurns * Math.PI * progress) / 2)
      M = M ? matMul(part, M) : part
      const full = axisRotation(geo.axis, (geo.quarterTurns * Math.PI) / 2)
      at = matVec(full, at).map((v) => Math.round(v)) as unknown as Vec3
    }
    return M
  }
  const quads: Quad[] = []
  const visible: RenderedSticker[] = []
  const ss = (opts.stickerScale ?? (stickerless ? 0.975 : 0.86)) / 2
  const outline = tileOutline(ss, stickerless ? 0.09 : 0.04)
  const half = 0.495
  for (let x = -1; x <= 1; x++)
    for (let y = -1; y <= 1; y++)
      for (let z = -1; z <= 1; z++) {
        if (!x && !y && !z) continue
        const pos: Vec3 = [x, y, z]
        const M = cubieRotation(pos)
        const toCam = (p: Vec3) => add(matVec(pose.R, M ? matVec(M, p) : p), pose.T)
        const camDir = (v: Vec3) => matVec(pose.R, M ? matVec(M, v) : v)
        for (const n of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] as Vec3[]) {
          const nc = camDir(n)
          const centre = add(pos, scale(n, half))
          const cc = toCam(centre)
          // back-face cull
          if (dot(nc, cc) >= 0) continue
          const shade = 0.45 + 0.55 * Math.max(0, dot(nc, light))
          // specular (Blinn): half vector between light and view direction
          const vlen = Math.hypot(...cc)
          const hv = normalize([light[0] - cc[0] / vlen, light[1] - cc[1] / vlen, light[2] - cc[2] / vlen])
          const spec = gloss * 255 * Math.pow(Math.max(0, dot(nc, hv)), 24)
          const [ax, bx] = faceAxes(n)
          const poly = (pts: readonly (readonly [number, number])[], off: number) =>
            pts.map(([i, j]) => toCam(add(add(pos, scale(n, off)), add(scale(ax, i), scale(bx, j)))))
          quads.push({ pts: poly([[-half, -half], [half, -half], [half, half], [-half, half]], half), rgb: body.map((c) => c * shade) as unknown as [number, number, number] })
          const outer = (n[0] && n[0] === x) || (n[1] && n[1] === y) || (n[2] && n[2] === z)
          if (!outer) continue
          const fl = faceletAt(pos, n)
          const base = colors[state[fl]!]!
          const rgb = [0, 1, 2].map((k) => Math.min(255, (base[k]! * shade + spec) * tint[k]!)) as [number, number, number]
          quads.push({ pts: poly(outline, half + 0.004), rgb })
          const [px, py] = project(cc, f, w, h)
          visible.push({ facelet: fl, x: px, y: py })
        }
      }
  for (const q of quads) fillQuadZ(img, zbuf, q, f)

  // hands: skin-tone ellipses overlapping the cube's sides
  const hands = opts.hands ?? 2
  const [cx, cy] = project(pose.T, f, w, h)
  const unit = f / -pose.T[2]
  for (let i = 0; i < hands; i++) {
    const side = i % 2 ? 1 : -1
    const skin: [number, number, number] = [200 + rand() * 40, 140 + rand() * 40, 110 + rand() * 30]
    fillEllipse(img, cx + side * unit * (1.9 + rand() * 0.5), cy + unit * (0.6 + rand() * 1.0), unit * (0.6 + rand() * 0.3), unit * (1.1 + rand() * 0.4), rand() * Math.PI, skin)
  }

  // blur and sensor noise
  const blur = opts.blur ?? 0
  if (blur > 0) boxBlur(img, blur)
  addNoise(img, opts.noise ?? 6, opts.noiseSeed ?? (opts.seed ?? 1) + 7)
  return { image: img, visible }
}

/** Sensor noise: roughly Gaussian per channel. */
export function addNoise(img: RGBAImage, amount: number, seed: number) {
  if (amount <= 0) return
  const nr = seededRandom(seed)
  for (let i = 0; i < img.data.length; i += 4)
    for (let k = 0; k < 3; k++) img.data[i + k] = img.data[i + k]! + (nr() + nr() + nr() - 1.5) * amount
}

function boxBlur(img: RGBAImage, r: number) {
  const { width: w, height: h } = img
  const src = new Uint8ClampedArray(img.data)
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let sr = 0, sg = 0, sb = 0, n = 0
      for (let dy = -r; dy <= r; dy++)
        for (let dx = -r; dx <= r; dx++) {
          const xx = x + dx, yy = y + dy
          if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue
          const o = (yy * w + xx) * 4
          sr += src[o]!; sg += src[o + 1]!; sb += src[o + 2]!; n++
        }
      const o = (y * w + x) * 4
      img.data[o] = sr / n; img.data[o + 1] = sg / n; img.data[o + 2] = sb / n
    }
}
