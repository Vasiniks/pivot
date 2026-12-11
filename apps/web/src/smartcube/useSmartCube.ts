import { useCallback, useEffect, useRef, useState } from 'react'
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
  const answer = useRef<((mac: string | null) => void) | null>(null)

  const connect = useCallback(async () => {
    setLink({ status: 'connecting' })
    try {
      const cube = await SmartCube.connect(
        (deviceName) =>
          new Promise((resolve) => {
            answer.current = resolve
            setLink({ status: 'needs-address', deviceName })
          }),
      )
      setReceived(cube.received)
      cube.listen({
        state: (s) => setFacelets(s.facelets),
        battery: setBattery,
        message: () => setReceived(cube.received),
        disconnect: () => {
          setLink({ status: 'off' })
          setFacelets(null)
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

  const disconnect = useCallback(async () => {
    if (link.status === 'connected') await link.cube.disconnect()
    setLink({ status: 'off' })
    setFacelets(null)
  }, [link])

  /** Drop the remembered address (a wrong one makes the cube's messages unreadable). */
  const forget = useCallback(async () => {
    if (link.status === 'connected') {
      forgetMac(link.cube.name)
      await link.cube.disconnect()
    }
    setLink({ status: 'off' })
    setFacelets(null)
  }, [link])

  useEffect(() => () => {
    answer.current?.(null)
  }, [])

  return { link, facelets, battery, received, connect, giveAddress, disconnect, forget }
}
