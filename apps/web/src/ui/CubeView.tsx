import { useEffect, useMemo, useRef } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import { FACELETS, moveGeometry, type CubeState, type Move, type Vec3 } from '@pivot/cube-engine'

/*
 * Real-time 3D cube. Renders an exact CubeState. When `animate` names the move
 * that produced `state`, the turning layer is drawn rotated back by the move's
 * angle and eased to rest, so the animation always ends on the true state.
 */

const STICKER_HEX = ['--st-white', '--st-red', '--st-green', '--st-yellow', '--st-orange', '--st-blue']

function cssColor(name: string, fallback: string) {
  if (typeof window === 'undefined') return fallback
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback
}

const CUBIE_POSITIONS: Vec3[] = []
for (let x = -1; x <= 1; x++)
  for (let y = -1; y <= 1; y++)
    for (let z = -1; z <= 1; z++) if (x || y || z) CUBIE_POSITIONS.push([x, y, z])

const SPACING = 1.0
const CUBIE = 0.97
const STICKER = 0.84

function roundedSquare(size: number, r: number) {
  const s = size / 2
  const shape = new THREE.Shape()
  shape.moveTo(-s + r, -s)
  shape.lineTo(s - r, -s)
  shape.quadraticCurveTo(s, -s, s, -s + r)
  shape.lineTo(s, s - r)
  shape.quadraticCurveTo(s, s, s - r, s)
  shape.lineTo(-s + r, s)
  shape.quadraticCurveTo(-s, s, -s, s - r)
  shape.lineTo(-s, -s + r)
  shape.quadraticCurveTo(-s, -s, -s + r, -s)
  return new THREE.ShapeGeometry(shape, 4)
}

const AXIS_VEC = { x: new THREE.Vector3(1, 0, 0), y: new THREE.Vector3(0, 1, 0), z: new THREE.Vector3(0, 0, 1) }

interface CubeMeshProps {
  state: CubeState
  animate: Move | null
  animMs: number
  highlightFacelets?: ReadonlySet<number>
}

function CubeMesh({ state, animate, animMs, highlightFacelets }: CubeMeshProps) {
  const invalidate = useThree((s) => s.invalidate)
  const stickerGeo = useMemo(() => roundedSquare(STICKER, 0.1), [])
  const bodyGeo = useMemo(() => new THREE.BoxGeometry(CUBIE, CUBIE, CUBIE), [])
  const colors = useMemo(
    () => STICKER_HEX.map((v, i) => new THREE.Color(cssColor(v, ['#eee', '#c22', '#191', '#ec2', '#e71', '#25c'][i]!))),
    [],
  )
  const bodyMat = useMemo(
    () => new THREE.MeshStandardMaterial({ color: cssColor('--graphite-3', '#1e2125'), roughness: 0.55, metalness: 0.05 }),
    [],
  )
  const stickerMats = useMemo(
    () => colors.map((c) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.35, metalness: 0 })),
    [colors],
  )
  const highlightMat = useMemo(
    () => new THREE.MeshBasicMaterial({ color: cssColor('--ink', '#2f3bd1'), transparent: true, opacity: 0.35 }),
    [],
  )

  // Layer pivot for the turn animation.
  const pivot = useRef<THREE.Group>(null)
  const anim = useRef<{ start: number; from: number; axis: THREE.Vector3 } | null>(null)
  const geom = animate ? moveGeometry(animate) : null
  const inLayer = (p: Vec3) => (geom ? geom.inLayer(p) : false)

  useEffect(() => {
    if (!geom || !pivot.current) return
    const from = (-geom.quarterTurns * Math.PI) / 2
    anim.current = { start: performance.now(), from, axis: AXIS_VEC[geom.axis] }
    pivot.current.setRotationFromAxisAngle(AXIS_VEC[geom.axis], from)
    invalidate()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state, animate])

  useFrame(() => {
    const a = anim.current
    if (!a || !pivot.current) return
    const k = animMs <= 0 ? 1 : Math.min(1, (performance.now() - a.start) / animMs)
    const eased = 1 - (1 - k) ** 3
    pivot.current.setRotationFromAxisAngle(a.axis, a.from * (1 - eased))
    if (k >= 1) anim.current = null
    invalidate()
  })

  const cubies = (moving: boolean) =>
    CUBIE_POSITIONS.filter((p) => inLayer(p) === moving).map((p) => (
      <mesh key={p.join()} geometry={bodyGeo} material={bodyMat} position={[p[0] * SPACING, p[1] * SPACING, p[2] * SPACING]} />
    ))

  const stickers = (moving: boolean) =>
    FACELETS.filter((f) => inLayer(f.position) === moving).map((f) => {
      const n = f.normal
      const pos: [number, number, number] = [
        f.position[0] * SPACING + n[0] * (CUBIE / 2 + 0.002),
        f.position[1] * SPACING + n[1] * (CUBIE / 2 + 0.002),
        f.position[2] * SPACING + n[2] * (CUBIE / 2 + 0.002),
      ]
      const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(...n))
      return (
        <group key={f.index} position={pos} quaternion={q}>
          <mesh geometry={stickerGeo} material={stickerMats[state[f.index]!]} />
          {highlightFacelets?.has(f.index) && (
            <mesh geometry={stickerGeo} material={highlightMat} position={[0, 0, 0.003]} scale={1.08} />
          )}
        </group>
      )
    })

  return (
    <group>
      {cubies(false)}
      {stickers(false)}
      <group ref={pivot}>
        {cubies(true)}
        {stickers(true)}
      </group>
    </group>
  )
}

export interface CubeViewProps {
  state: CubeState
  /** The move that produced `state`, to animate; null for an instant update (e.g. scrubbing). */
  animate?: Move | null
  animMs?: number
  highlightFacelets?: ReadonlySet<number>
  label?: string
  className?: string
}

export function CubeView({ state, animate = null, animMs = 140, highlightFacelets, label, className }: CubeViewProps) {
  return (
    <div className={className} role="img" aria-label={label ?? 'Reconstructed cube'} style={{ width: '100%', height: '100%' }}>
      <Canvas
        frameloop="demand"
        camera={{ position: [7.4, 6.0, 9.3], fov: 28 }}
        dpr={[1, 2]}
        gl={{ antialias: true }}
      >
        <ambientLight intensity={1.6} />
        <directionalLight position={[5, 8, 6]} intensity={1.4} />
        <directionalLight position={[-6, -3, -4]} intensity={0.5} />
        <CubeMesh state={state} animate={animate} animMs={animMs} highlightFacelets={highlightFacelets} />
        <OrbitControls enablePan={false} minDistance={5} maxDistance={14} />
      </Canvas>
    </div>
  )
}
