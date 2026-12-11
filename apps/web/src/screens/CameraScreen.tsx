import { useCallback, useEffect, useRef, useState } from 'react'
import { COLOR_NAMES, SOLVED, applyAlg, applyMove, formatAlg, fromFaceletString, isSolved, parseAlg, randomMoveScramble, statesEqual, toFaceletString, type CubeState } from '@pivot/cube-engine'
import { appendEvent, createSession, makeEvent, sessionToWire, solveDuration, type SolveSession } from '@pivot/solve-model'
import { startRecording, pickMimeType, type RecorderHandle } from '../recording/recorder.ts'
import { watchFrames, type FrameStats } from '../vision/frameStats.ts'
import { classify, meanLuma, nominalReferences, rgbToLab, sampleGrid, type References } from '../vision/color.ts'
import { recordingBlob, saveSensorLog, saveSession, type SensorLog } from '../storage/db.ts'
import { useSmartCube } from '../smartcube/useSmartCube.ts'
import { CubeView } from '../ui/CubeView.tsx'
import { isTypingTarget } from '../lib/keymap.ts'
import { formatTime } from '../lib/format.ts'
import { navigate } from '../lib/router.ts'
import './CameraScreen.css'

/*
 * Webcam capture. What works today: camera access, measured frame timing,
 * lighting check, centre-calibrated sticker colour reading of the face held
 * in the guide, and full solve recording (footage + inspection/solve timing)
 * persisted chunk by chunk. Live move recognition is not implemented yet;
 * moves for a webcam solve are added in replay, or measured by a connected
 * Bluetooth smart cube: then the solve starts on the first turn after
 * inspection, ends when the cube reports solved, and the raw cube messages
 * are kept beside the session (training data for the move reader).
 */

type Phase = 'off' | 'starting' | 'preview' | 'inspecting' | 'solving' | 'saving' | 'saved' | 'error'

const STICKER_VAR = ['--st-white', '--st-red', '--st-green', '--st-yellow', '--st-orange', '--st-blue']
const GUIDE = 0.42 // guide square, as a fraction of the frame height

export function CameraScreen() {
  const video = useRef<HTMLVideoElement>(null)
  const canvas = useRef<HTMLCanvasElement | null>(null)
  const [stream, setStream] = useState<MediaStream | null>(null)
  const [phase, setPhase] = useState<Phase>('off')
  const [error, setError] = useState<string | null>(null)
  const [stats, setStats] = useState<FrameStats | null>(null)
  const [luma, setLuma] = useState<number | null>(null)
  const [refs, setRefs] = useState<References>(nominalReferences)
  const [calibrated, setCalibrated] = useState<Set<number>>(new Set())
  const [reading, setReading] = useState<{ color: number; confidence: number }[] | null>(null)
  const [scramble, setScramble] = useState(() => formatAlg(randomMoveScramble(20)))
  const [session, setSession] = useState<SolveSession | null>(null)
  const [now, setNow] = useState(0)
  const recorder = useRef<RecorderHandle | null>(null)
  const mime = pickMimeType()
  const smart = useSmartCube()
  // the cube listener runs outside React's render cycle: it reads and writes these
  const sessionRef = useRef<SolveSession | null>(null)
  const phaseRef = useRef<Phase>('off')
  const log = useRef<SensorLog | null>(null)
  /*
   * Candidate starting states, each followed through the measured moves: what
   * the cube reported, and the scramble shown. A cube scrambled while it was off
   * or not connected still believes it is solved, so its report can be wrong;
   * whichever candidate reaches solved is the real start.
   */
  const tracks = useRef<{ start: string; state: CubeState; from: 'cube' | 'scramble' }[]>([])
  const finishRef = useRef<(dnf: boolean, at?: number) => Promise<void>>(async () => {})
  const updateSession = useCallback((s: SolveSession) => {
    sessionRef.current = s
    setSession(s)
  }, [])
  useEffect(() => {
    phaseRef.current = phase
  }, [phase])

  const start = useCallback(async () => {
    setPhase('starting')
    setError(null)
    try {
      const s = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 }, facingMode: 'user' },
        audio: false,
      })
      setStream(s)
      setPhase('preview')
    } catch (e) {
      const err = e as DOMException
      setError(
        err.name === 'NotAllowedError'
          ? 'Camera permission was denied. Allow camera access for this site in your browser settings, then try again.'
          : err.name === 'NotFoundError'
            ? 'No camera was found. Connect a webcam and try again.'
            : `The camera could not be started: ${err.message}`,
      )
      setPhase('error')
    }
  }, [])

  useEffect(() => () => stream?.getTracks().forEach((t) => t.stop()), [stream])

  useEffect(() => {
    const v = video.current
    if (!v || !stream) return
    v.srcObject = stream
    void v.play()
    return watchFrames(v, setStats)
  }, [stream])

  // Colour reading of the guide square, ~8 times a second.
  useEffect(() => {
    if (!stream || phase === 'off') return
    canvas.current ??= document.createElement('canvas')
    const id = window.setInterval(() => {
      const v = video.current
      const c = canvas.current
      if (!v || !c || v.videoWidth === 0) return
      const w = 320
      const h = Math.round((v.videoHeight / v.videoWidth) * w)
      c.width = w
      c.height = h
      const ctx = c.getContext('2d', { willReadFrequently: true })!
      ctx.drawImage(v, 0, 0, w, h)
      const img = ctx.getImageData(0, 0, w, h)
      setLuma(meanLuma(img))
      const size = h * GUIDE
      const samples = sampleGrid(img, { x: (w - size) / 2, y: (h - size) / 2, size })
      setReading(samples.map((s) => classify(s, refs)))
      ;(c as HTMLCanvasElement & { lastSamples?: typeof samples }).lastSamples = samples
    }, 125)
    return () => window.clearInterval(id)
  }, [stream, phase, refs])

  const calibrateCenter = () => {
    const c = canvas.current as (HTMLCanvasElement & { lastSamples?: [number, number, number][] }) | null
    const centre = c?.lastSamples?.[4]
    if (!centre || !reading) return
    // assign the centre sample to the colour it most resembles, unless already taken
    const guess = reading[4]!.color
    setRefs((r) => ({ ...r, [guess]: rgbToLab(centre) }))
    setCalibrated((s) => new Set(s).add(guess))
  }

  // timing clock
  useEffect(() => {
    if (phase !== 'inspecting' && phase !== 'solving') return
    let raf = 0
    const tick = () => {
      if (recorder.current) setNow(performance.now() - recorder.current.t0)
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [phase])

  const beginAttempt = useCallback(async () => {
    if (!stream) return
    const cube = smart.link.status === 'connected' ? smart.link.cube : null
    // with a smart cube, the starting state is what the cube reports, not what the scramble should give
    const start = cube && smart.facelets ? smart.facelets : null
    const s = createSession({ alg: scramble, source: 'generated' }, start ? { initialState: start } : {})
    try {
      const r = await startRecording(stream, s.id)
      recorder.current = r
      const vs = stream.getVideoTracks()[0]?.getSettings()
      const scrambled = applyAlg(SOLVED, scramble)
      tracks.current = start
        ? [{ start, state: fromFaceletString(start), from: 'cube' as const }, ...(statesEqual(fromFaceletString(start), scrambled) ? [] : [{ start: toFaceletString(scrambled), state: scrambled, from: 'scramble' as const }])]
        : []
      smart.clearMoves()
      log.current = cube ? { sessionId: s.id, device: cube.name, t0: r.t0, moves: [], states: start ? [{ hostT: r.t0, facelets: start }] : [] } : null
      updateSession({
        ...s,
        tags: cube ? ['webcam', 'smartcube'] : ['webcam'],
        video: { recordingId: r.recordingId, mimeType: r.mimeType, mediaOffset: 0, width: vs?.width, height: vs?.height },
        timing: { ...s.timing, inspectionStart: 0 },
      })
      phaseRef.current = 'inspecting'
      setPhase('inspecting')
    } catch (e) {
      setError((e as Error).message)
      setPhase('error')
    }
  }, [stream, scramble, smart, updateSession])

  const finishAttempt = useCallback(async (dnf: boolean, at?: number) => {
    const r = recorder.current
    const session = sessionRef.current
    if (!r || !session) return
    recorder.current = null
    const t = at ?? performance.now() - r.t0
    phaseRef.current = 'saving'
    setPhase('saving')
    const { persistErrors } = await r.stop()
    if (log.current) await saveSensorLog(log.current)
    const s: SolveSession = {
      ...session,
      status: dnf ? 'dnf' : 'complete',
      penalty: dnf ? 'dnf' : session.penalty,
      timing: { ...session.timing, solveEnd: t },
      notes: persistErrors.length ? `Some footage was not saved: ${persistErrors.join('; ')}` : session.notes,
    }
    await saveSession(s)
    updateSession(s)
    setPhase('saved')
  }, [updateSession])
  useEffect(() => {
    finishRef.current = finishAttempt
  }, [finishAttempt])

  // smart cube: every turn while recording becomes a measured move event
  useEffect(() => {
    if (smart.link.status !== 'connected') return
    return smart.link.cube.listen({
      state: (st) => log.current?.states.push(st),
      move: (m) => {
        const r = recorder.current, s = sessionRef.current, ph = phaseRef.current
        if (!r || !s || (ph !== 'inspecting' && ph !== 'solving')) return
        log.current?.moves.push(m)
        const move = parseAlg(m.move)[0]
        if (!move) return
        // a move re-sent after a missed message has no arrival time: place it just after the previous one
        const t = m.hostT != null ? m.hostT - r.t0 : (s.events.at(-1)?.t ?? performance.now() - r.t0) + 1
        let next = appendEvent(s, makeEvent({ move, t, source: 'smartcube' }))
        if (ph === 'inspecting') {
          const penalty = t > 17000 ? 'dnf' : t > 15000 ? '+2' : 'none'
          next = { ...next, penalty, timing: { ...next.timing, inspectionEnd: t, solveStart: t } }
          phaseRef.current = 'solving'
          setPhase('solving')
        }
        updateSession(next)
        for (const tr of tracks.current) tr.state = applyMove(tr.state, move)
        const done = tracks.current.find((tr) => isSolved(tr.state))
        if (done) {
          if (done.start !== sessionRef.current?.initialState) {
            updateSession({ ...sessionRef.current!, initialState: done.start, notes: 'The cube reported a different starting state; the scramble shown is the one that ends solved, so it is used.' })
          }
          void finishRef.current(false, t)
        }
      },
    })
  }, [smart.link, updateSession])

  const downloadForTraining = useCallback(async () => {
    const s = sessionRef.current
    if (!s?.video) return
    const blob = await recordingBlob(s.video.recordingId)
    const name = `pivot-${s.createdAt.slice(0, 19).replace(/[:T]/g, '-')}-${s.id.slice(0, 8)}`
    const save = (b: Blob, file: string) => {
      const a = document.createElement('a')
      a.href = URL.createObjectURL(b)
      a.download = file
      a.click()
      setTimeout(() => URL.revokeObjectURL(a.href), 10_000)
    }
    const ext = s.video.mimeType.includes('mp4') ? 'mp4' : 'webm'
    if (blob) save(blob, `${name}.${ext}`)
    const meta = { format: 'pivot-smartcube-1', video: `${name}.${ext}`, session: sessionToWire(s), sensor: log.current }
    save(new Blob([JSON.stringify(meta)], { type: 'application/json' }), `${name}.json`)
  }, [])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTypingTarget(e.target, 'input, textarea, select, button')) return
      if (e.key === ' ') {
        e.preventDefault()
        if (phase === 'preview' || phase === 'saved') void beginAttempt()
        else if (phase === 'inspecting' && session) {
          const t = performance.now() - recorder.current!.t0
          const penalty = t > 17000 ? 'dnf' : t > 15000 ? '+2' : 'none'
          updateSession({ ...session, penalty, timing: { ...session.timing, inspectionEnd: t, solveStart: t } })
          phaseRef.current = 'solving'
          setPhase('solving')
        } else if (phase === 'solving') void finishAttempt(false)
      } else if (e.key === 'Escape' && (phase === 'solving' || phase === 'inspecting')) void finishAttempt(true)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [phase, session, beginAttempt, finishAttempt, updateSession])

  const recording = phase === 'inspecting' || phase === 'solving'
  const cubeOn = smart.link.status === 'connected'
  const cubeMatches = (() => {
    if (!smart.facelets) return null
    try {
      return statesEqual(fromFaceletString(smart.facelets), applyAlg(SOLVED, scramble))
    } catch {
      return null
    }
  })()
  const measured = session?.events.filter((e) => e.source === 'smartcube').length ?? 0
  const lightingNote = luma == null ? null : luma < 70 ? 'Too dark: add light in front of you.' : luma > 200 ? 'Overexposed: reduce direct light on the cube.' : 'Lighting looks usable.'

  return (
    <div className="camera">
      <section className="camera-feed" aria-label="Camera">
        {phase === 'off' || phase === 'error' || phase === 'starting' ? (
          <div className="camera-start">
            <p>Place the laptop so the camera sees the cube held in front of you, with your hands in frame.</p>
            {error && <p className="camera-error">{error}</p>}
            {!mime && <p className="camera-error">This browser cannot record video, so webcam solves are unavailable here.</p>}
            <button className="btn btn-primary" onClick={start} disabled={phase === 'starting'}>
              {phase === 'starting' ? 'Starting camera…' : 'Turn on camera'}
            </button>
            <p className="t-dim camera-privacy">Video stays on this device. Nothing is uploaded.</p>
          </div>
        ) : (
          <div className="camera-frame">
            <video ref={video} muted playsInline className="camera-video" />
            <div className="camera-guide" style={{ height: `${GUIDE * 100}%` }} aria-hidden>
              {reading?.map((r, i) => (
                <span key={i} style={{ background: `var(${STICKER_VAR[r.color]})`, opacity: 0.35 + 0.65 * r.confidence }} />
              ))}
            </div>
            {recording && <span className="status-tag camera-rec" data-tone="rec">Recording</span>}
          </div>
        )}
      </section>

      <section className="camera-side">
        <div>
          <p className="t-dim camera-label">Scramble</p>
          <p className="camera-scramble t-condensed">{scramble}</p>
          <button className="btn btn-quiet" disabled={recording} onClick={() => setScramble(formatAlg(randomMoveScramble(20)))}>New scramble</button>
        </div>

        <div className="camera-timer">
          <span className="t-expanded camera-time">
            {phase === 'inspecting'
              ? Math.max(0, Math.ceil((15000 - now) / 1000))
              : phase === 'solving'
                ? formatTime(now - (session?.timing.solveStart ?? now), 2)
                : phase === 'saved' && session
                  ? formatTime(solveDuration(session))
                  : '0.000'}
          </span>
          <p className="camera-hint">
            {phase === 'preview' && <>Scramble the cube, then press <span className="kbd">Space</span> to start recording and inspection.</>}
            {phase === 'inspecting' && (cubeOn
              ? <>Inspecting. The timer starts on your first turn.</>
              : <>Inspecting. Press <span className="kbd">Space</span> when you start solving.</>)}
            {phase === 'solving' && (cubeOn
              ? <>Stops when the cube is solved. <span className="kbd">Esc</span> records a DNF.</>
              : <>Press <span className="kbd">Space</span> when the cube is solved. <span className="kbd">Esc</span> records a DNF.</>)}
            {phase === 'saving' && 'Saving footage…'}
            {phase === 'saved' && session && (measured ? (
              <>
                Saved with footage and {measured} moves measured by the cube.{' '}
                <button className="btn" onClick={() => navigate(`/replay/${session.id}`)}>Open replay</button>{' '}
                <button className="btn btn-quiet" onClick={() => void downloadForTraining()}>Download for training</button>
              </>
            ) : (
              <>
                Saved with footage. Moves are not recognised yet; open the replay to review the footage and enter moves.{' '}
                <button className="btn" onClick={() => navigate(`/replay/${session.id}`)}>Open replay</button>
              </>
            ))}
          </p>
        </div>

        <SmartCubePanel smart={smart} recording={recording} matches={cubeMatches} />

        {stream && (
          <div className="camera-calib">
            <p className="camera-label">Calibration</p>
            <dl>
              <div><dt>Measured frame rate</dt><dd>{stats ? `${stats.fps.toFixed(1)} fps` : '…'}</dd></div>
              <div><dt>Frame jitter</dt><dd>{stats ? `${stats.jitterMs.toFixed(1)} ms` : '…'}</dd></div>
              <div><dt>Capture delay</dt><dd>{stats?.captureLatencyMs != null ? `${stats.captureLatencyMs.toFixed(0)} ms` : 'not reported'}</dd></div>
              <div><dt>Recording format</dt><dd>{mime ?? 'unsupported'}</dd></div>
            </dl>
            {lightingNote && <p className="camera-note">{lightingNote}</p>}
            {stats && stats.fps < 24 && <p className="camera-note">Under 24 fps; fast turns will blur. More light usually raises the frame rate.</p>}
            <p className="camera-note">
              Hold each face flat in the square and press <em>Use centre</em> to teach PIVOT your sticker colours under this light.
              {' '}{calibrated.size}/6 calibrated{calibrated.size ? `: ${[...calibrated].map((c) => (COLOR_NAMES as Record<number, string>)[c]).join(', ')}` : ''}.
            </p>
            <button className="btn" onClick={calibrateCenter} disabled={!reading || recording}>Use centre</button>
          </div>
        )}

        <p className="status-tag" data-tone="experimental">Live move recognition is not available yet.</p>
      </section>
    </div>
  )
}

function SmartCubePanel({ smart, recording, matches }: { smart: ReturnType<typeof useSmartCube>; recording: boolean; matches: boolean | null }) {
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
          <div className="camera-cube-view">
            {live
              ? <CubeView state={live.state} animate={live.move} animMs={90} label="The smart cube's current state" />
              : <p className="camera-note">Waiting for the cube’s state.</p>}
          </div>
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
          {facelets && matches === false && !recording && <p className="camera-note">The cube’s memory does not match the scramble shown. If you scrambled it while it was off, that is fine: when the solve ends, PIVOT uses whichever start actually ends solved.</p>}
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
