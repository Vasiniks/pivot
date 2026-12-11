import { connectGanCube, type GanCubeCommand, type GanCubeConnection, type GanCubeEvent } from 'gan-web-bluetooth'
import { Subject } from 'rxjs'
import { SOLVED, applyMove, formatMove, moveKind, toFaceletString } from '@pivot/cube-engine'
import { KEYMAP, isTypingTarget } from '../lib/keymap.ts'

/*
 * Bluetooth smart cube (GAN Gen2/3/4 protocols via gan-web-bluetooth: GAN356 i
 * Carry, i Carry S, i3, 12 ui, Mini ui, MoYu AI 2023, ...).
 *
 * GAN cubes encrypt their messages with a key derived from the cube's MAC
 * address, which browsers do not reveal. The library reads it from the cube's
 * advertisement when Chrome allows that (chrome://flags, "Experimental Web
 * Platform features"); otherwise the address has to be typed once. Addresses
 * are remembered per device name.
 *
 * Every message keeps both clocks: the host's performance.now() at arrival
 * (the same clock the recorder's t0 uses) and the cube's own timestamp, which
 * is more precise but drifts; fitting one to the other is left to analysis.
 */

export interface CubeMoveSample {
  move: string
  /** performance.now() when the message arrived; null for moves the cube re-sent after a missed message */
  hostT: number | null
  /** cube's internal clock (ms), if the model reports it */
  cubeT: number | null
}

export interface CubeStateSample {
  hostT: number
  /** Kociemba facelet string, URFDLB, same layout as @pivot/cube-engine */
  facelets: string
}

export type SmartCubeListener = {
  move?: (m: CubeMoveSample) => void
  state?: (s: CubeStateSample) => void
  battery?: (percent: number) => void
  disconnect?: () => void
  /** any message at all (a wrong address yields none that decode) */
  message?: (type: string) => void
}

const MAC_KEY = 'pivot.smartcube.mac'
const MAC_RE = /^([0-9A-F]{2}:){5}[0-9A-F]{2}$/

function storedMacs(): Record<string, string> {
  try {
    return JSON.parse(localStorage.getItem(MAC_KEY) ?? '{}') as Record<string, string>
  } catch {
    return {}
  }
}

export function normaliseMac(text: string): string | null {
  const hex = text.toUpperCase().replace(/[^0-9A-F]/g, '')
  if (hex.length !== 12) return null
  const mac = hex.match(/../g)!.join(':')
  return MAC_RE.test(mac) ? mac : null
}

export function forgetMac(deviceName: string) {
  const all = storedMacs()
  delete all[deviceName]
  localStorage.setItem(MAC_KEY, JSON.stringify(all))
}

export class SmartCube {
  readonly name: string
  readonly mac: string
  private conn: GanCubeConnection
  private listeners = new Set<SmartCubeListener>()
  // replies can arrive before a screen starts listening: keep the latest for late listeners
  private lastState: CubeStateSample | null = null
  private lastBattery: number | null = null
  received = 0

  private constructor(conn: GanCubeConnection) {
    this.conn = conn
    this.name = conn.deviceName
    this.mac = conn.deviceMAC
    conn.events$.subscribe((e: GanCubeEvent) => this.dispatch(e))
  }

  /**
   * Opens Chrome's device chooser (must be called from a click). `askMac` is
   * called when the address cannot be read from the cube; return null to give up.
   */
  static async connect(askMac: (deviceName: string) => Promise<string | null>): Promise<SmartCube> {
    if (!('bluetooth' in navigator)) throw new Error('This browser has no Web Bluetooth. Use Chrome or Edge on desktop or Android.')
    const conn = await connectGanCube(async (device, isFallbackCall) => {
      const name = device.name ?? 'cube'
      const known = storedMacs()[name]
      // first call: a remembered address, or null to let the library read the advertisement
      if (!isFallbackCall) return known ?? null
      const typed = await askMac(name)
      const mac = typed ? normaliseMac(typed) : null
      if (mac) localStorage.setItem(MAC_KEY, JSON.stringify({ ...storedMacs(), [name]: mac }))
      return mac
    })
    const cube = new SmartCube(conn)
    // remember an address the library found by itself, too
    if (conn.deviceMAC) localStorage.setItem(MAC_KEY, JSON.stringify({ ...storedMacs(), [cube.name]: conn.deviceMAC }))
    await conn.sendCubeCommand({ type: 'REQUEST_HARDWARE' }).catch(() => {})
    await conn.sendCubeCommand({ type: 'REQUEST_FACELETS' })
    await conn.sendCubeCommand({ type: 'REQUEST_BATTERY' }).catch(() => {})
    return cube
  }

  /**
   * Development aid (open the app with ?simcube): a cube turned with the
   * keyboard-solving keys, reporting moves, states and resets the way a GAN
   * cube does. Face turns only, as a real smart cube reports. Named "Simulated
   * cube" everywhere so it is never mistaken for a real one.
   */
  static simulated(): SmartCube {
    const events$ = new Subject<GanCubeEvent>()
    let state = SOLVED
    let serial = 0
    const report = () => events$.next({ timestamp: Math.floor(performance.now()), type: 'FACELETS', serial, facelets: toFaceletString(state), state: { CP: [], CO: [], EP: [], EO: [] } })
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || e.repeat || isTypingTarget(e.target, 'input, textarea, select')) return
      const m = KEYMAP[e.key.toLowerCase()]
      if (!m || moveKind(m.family) !== 'face') return
      state = applyMove(state, m)
      serial = (serial + 1) & 0xff
      const now = Math.floor(performance.now())
      const name = formatMove(m)
      events$.next({ timestamp: now, type: 'MOVE', serial, face: 'URFDLB'.indexOf(name[0]!), direction: m.amount > 0 ? 0 : 1, move: name, localTimestamp: now, cubeTimestamp: now })
    }
    window.addEventListener('keydown', onKey)
    const conn: GanCubeConnection = {
      deviceName: 'Simulated cube',
      deviceMAC: '',
      events$,
      async sendCubeCommand(c: GanCubeCommand) {
        if (c.type === 'REQUEST_FACELETS') setTimeout(report, 20)
        else if (c.type === 'REQUEST_RESET') state = SOLVED
        else if (c.type === 'REQUEST_BATTERY') setTimeout(() => events$.next({ timestamp: Math.floor(performance.now()), type: 'BATTERY', batteryLevel: 100 }), 20)
      },
      async disconnect() {
        window.removeEventListener('keydown', onKey)
        events$.next({ timestamp: Math.floor(performance.now()), type: 'DISCONNECT' })
      },
    }
    const cube = new SmartCube(conn)
    void conn.sendCubeCommand({ type: 'REQUEST_FACELETS' })
    void conn.sendCubeCommand({ type: 'REQUEST_BATTERY' })
    return cube
  }

  listen(l: SmartCubeListener): () => void {
    this.listeners.add(l)
    if (this.lastState) l.state?.(this.lastState)
    if (this.lastBattery != null) l.battery?.(this.lastBattery)
    return () => this.listeners.delete(l)
  }

  requestState() {
    return this.conn.sendCubeCommand({ type: 'REQUEST_FACELETS' })
  }

  /** Tell the cube it is solved now (when its internal state has drifted from the real cube). */
  markSolved() {
    return this.conn.sendCubeCommand({ type: 'REQUEST_RESET' })
  }

  disconnect() {
    return this.conn.disconnect()
  }

  private dispatch(e: GanCubeEvent) {
    this.received++
    if (e.type === 'FACELETS') this.lastState = { hostT: e.timestamp, facelets: e.facelets }
    else if (e.type === 'BATTERY') this.lastBattery = e.batteryLevel
    for (const l of this.listeners) {
      l.message?.(e.type)
      if (e.type === 'MOVE') l.move?.({ move: e.move, hostT: e.localTimestamp, cubeT: e.cubeTimestamp })
      else if (e.type === 'FACELETS') l.state?.({ hostT: e.timestamp, facelets: e.facelets })
      else if (e.type === 'BATTERY') l.battery?.(e.batteryLevel)
      else if (e.type === 'DISCONNECT') l.disconnect?.()
    }
  }
}
