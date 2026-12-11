import { useCallback, useEffect, useRef, useState } from 'react'
import { applyMove, fromFaceletString, parseAlg, statesEqual, type CubeState, type Move } from '@pivot/cube-engine'
import { SmartCube, forgetMac, normaliseMac } from './smartCube.ts'

export type CubeLink =
  | { status: 'off' }
  | { status: 'connecting' }
  /** the cube's address could not be read; waiting for the user to type it */
  | { status: 'needs-address'; deviceName: string }
  | { status: 'connected'; cube: SmartCube }
  | { status: 'error'; message: string }

/** Connection state for one smart cube, with the latest reported facelets and battery. */
export function useSmartCube() {
  const [link, setLink] = useState<CubeLink>({ status: 'off' })
  const [facelets, setFacelets] = useState<string | null>(null)
  const [battery, setBattery] = useState<number | null>(null)
  /** messages received from the cube, of any kind */
  const [received, setReceived] = useState(0)
  /** the cube as it is now: its last reported state, with every move since applied */
  const [live, setLive] = useState<{ state: CubeState; move: Move | null } | null>(null)
  /** moves since connecting, the last reset, or clearMoves() */
  const [moves, setMoves] = useState<{ move: string; at: number }[]>([])
  const answer = useRef<((mac: string | null) => void) | null>(null)
  // the same live state, current at once for handlers that run before React re-renders
  const liveNow = useRef<CubeState | null>(null)

  const connect = useCallback(async () => {
    setLink({ status: 'connecting' })
    try {
      const cube = new URLSearchParams(location.search).has('simcube') ? SmartCube.simulated() : await SmartCube.connect(
        (deviceName) =>
          new Promise((resolve) => {
            answer.current = resolve
            setLink({ status: 'needs-address', deviceName })
          }),
      )
      setReceived(cube.received)
      cube.listen({
        state: (s) => {
          setFacelets(s.facelets)
          // the reported state wins; if it only confirms what the moves gave, keep the turn animation
          const reported = fromFaceletString(s.facelets)
          liveNow.current = reported
          setLive((cur) => (cur && statesEqual(cur.state, reported) ? cur : { state: reported, move: null }))
        },
        move: (m) => {
          const move = parseAlg(m.move)[0]
          if (!move) return
          if (liveNow.current) liveNow.current = applyMove(liveNow.current, move)
          setLive((cur) => (cur ? { state: applyMove(cur.state, move), move } : cur))
          setMoves((ms) => [...ms.slice(-299), { move: m.move, at: m.hostT ?? performance.now() }])
        },
        battery: setBattery,
        message: () => setReceived(cube.received),
        disconnect: () => {
          setLink({ status: 'off' })
          setFacelets(null)
          setLive(null)
          liveNow.current = null
        },
      })
      setLink({ status: 'connected', cube })
      await cube.requestState().catch(() => {})
    } catch (e) {
      const err = e as Error
      // closing Chrome's device chooser is not an error
      if (err.name === 'NotFoundError' && /cancel/i.test(err.message)) setLink({ status: 'off' })
      else setLink({ status: 'error', message: err.message || String(e) })
    }
  }, [])

  /** Reply to the address prompt; returns false if the text is not a MAC address. */
  const giveAddress = useCallback((text: string | null): boolean => {
    if (text !== null && !normaliseMac(text)) return false
    answer.current?.(text)
    answer.current = null
    if (text !== null) setLink({ status: 'connecting' })
    return true
  }, [])

  const clearMoves = useCallback(() => setMoves([]), [])
  /** The cube's state right now (its last report with every move since applied), or null before its first report. */
  const current = useCallback(() => liveNow.current, [])

  /** Tell the cube it is solved now (use when it is solved in your hands but reports otherwise). */
  const reset = useCallback(async () => {
    if (link.status !== 'connected') return
    await link.cube.markSolved()
    setMoves([])
    await link.cube.requestState()
  }, [link])

  const disconnect = useCallback(async () => {
    if (link.status === 'connected') await link.cube.disconnect()
    setLink({ status: 'off' })
    setFacelets(null)
    setLive(null)
    liveNow.current = null
  }, [link])

  /** Drop the remembered address (a wrong one makes the cube's messages unreadable). */
  const forget = useCallback(async () => {
    if (link.status === 'connected') {
      forgetMac(link.cube.name)
      await link.cube.disconnect()
    }
    setLink({ status: 'off' })
    setFacelets(null)
    setLive(null)
    liveNow.current = null
  }, [link])

  useEffect(() => () => {
    answer.current?.(null)
  }, [])

  return { link, facelets, battery, received, live, current, moves, clearMoves, reset, connect, giveAddress, disconnect, forget }
}
