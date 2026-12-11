import { useEffect, useState } from 'react'
import { SOLVED, applyAlg, fromFaceletString, isSolved, statesEqual } from '@pivot/cube-engine'
import type { SmartCubeHandle } from './cubeContext.ts'
import { CubeView } from '../ui/CubeView.tsx'

/** Connect, address prompt, live cube, recent moves and reset: shared by the header popover and the Camera screen. */
export function SmartCubePanel({ smart, recording = false, scramble = null, showCube = true }: { smart: SmartCubeHandle; recording?: boolean; scramble?: string | null; showCube?: boolean }) {
  const matches = (() => {
    if (!smart.facelets || !scramble) return null
    try {
      return statesEqual(fromFaceletString(smart.facelets), applyAlg(SOLVED, scramble))
    } catch {
      return null
    }
  })()
  const { link, facelets, battery, received, live, moves } = smart
  const [address, setAddress] = useState('')
  const [badAddress, setBadAddress] = useState(false)
  // a cube that connects but sends nothing readable is usually decrypting with a wrong address
  const [silentLink, setSilentLink] = useState<typeof link | null>(null)
  const silent = silentLink === link && received === 0
  useEffect(() => {
    if (link.status !== 'connected' || received > 0) return
    const id = window.setTimeout(() => setSilentLink(link), 5000)
    return () => window.clearTimeout(id)
  }, [link, received])

  return (
    <div className="camera-calib camera-cube">
      <p className="camera-label">Smart cube</p>
      {(link.status === 'off' || link.status === 'error') && (
        <>
          <p className="camera-note">Connect a GAN smart cube to record the exact moves alongside the video. Turn a face to wake the cube, then pick it in Chrome’s list.</p>
          {link.status === 'error' && <p className="camera-error">The cube did not connect: {link.message}</p>}
          <button className="btn" onClick={() => void smart.connect()}>Connect smart cube</button>
        </>
      )}
      {link.status === 'connecting' && <p className="camera-note">Connecting…</p>}
      {link.status === 'needs-address' && (
        <form
          className="camera-cube-address"
          onSubmit={(e) => {
            e.preventDefault()
            setBadAddress(!smart.giveAddress(address))
          }}
        >
          <p className="camera-note">
            Chrome did not reveal the address of {link.deviceName}, which GAN cubes need for their encrypted messages. Type it once and PIVOT remembers it.
            Or turn on <span className="t-condensed">chrome://flags/#enable-experimental-web-platform-features</span>, restart Chrome, and connect again; then the address is read automatically.
          </p>
          <label>
            <span className="t-dim">Cube address</span>
            <input value={address} onChange={(e) => setAddress(e.target.value)} placeholder="AB:12:CD:34:EF:56" spellCheck={false} autoComplete="off" />
          </label>
          {badAddress && <p className="camera-error">That is not an address. It has six pairs of letters A–F and digits.</p>}
          <button className="btn btn-primary" type="submit">Connect</button>{' '}
          <button className="btn btn-quiet" type="button" onClick={() => smart.giveAddress(null)}>Cancel</button>
        </form>
      )}
      {link.status === 'connected' && (
        <>
          <dl>
            <div><dt>Cube</dt><dd>{link.cube.name}</dd></div>
            <div><dt>Battery</dt><dd>{battery != null ? `${battery}%` : '…'}</dd></div>
            <div><dt>Messages</dt><dd>{received}</dd></div>
            <div><dt>State</dt><dd>{!facelets ? 'waiting for the cube' : matches ? 'matches the scramble' : isSolved(fromFaceletString(facelets)) ? 'solved' : 'scrambled'}</dd></div>
          </dl>
          {showCube && <div className="camera-cube-view">
            {live
              ? <CubeView state={live.state} animate={live.move} animMs={90} label="The smart cube's current state" />
              : <p className="camera-note">Waiting for the cube’s state.</p>}
          </div>}
          <div>
            <p className="camera-label">{moves.length ? `Moves (${moves.length})` : 'Moves'}</p>
            <p className="camera-cube-moves t-condensed">
              {moves.length
                ? moves.slice(-48).map((m, i, a) => (
                    <span key={moves.length - a.length + i} data-last={i === a.length - 1 || undefined}>{m.move}</span>
                  ))
                : <span className="t-dim">Turn a face.</span>}
            </p>
          </div>
          {facelets && matches === false && !recording && !isSolved(fromFaceletString(facelets)) && <p className="camera-note">The cube’s memory does not match the scramble shown. If you scrambled it while it was off, that is fine: when the solve ends, PIVOT uses whichever start actually ends solved.</p>}
          {silent && <p className="camera-error">Nothing readable has come from the cube. Turn a face. If Messages stays at 0, the address PIVOT used is probably wrong: forget it and connect again.</p>}
          {!silent && received > 0 && !facelets && <p className="camera-note">The cube is talking but has not sent its state yet. Turn a face once.</p>}
          <p className="camera-note">Reset cube tells the cube it is solved now. Use it when the cube in your hands is solved but the view shows otherwise.</p>
          <button className="btn" disabled={recording} onClick={() => void smart.reset()}>Reset cube</button>{' '}
          <button className="btn btn-quiet" disabled={recording} onClick={() => void smart.disconnect()}>Disconnect</button>{' '}
          {silent && <button className="btn btn-quiet" onClick={() => void smart.forget()}>Forget address</button>}
        </>
      )}
    </div>
  )
}
