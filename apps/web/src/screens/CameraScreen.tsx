import { useCallback, useEffect, useRef, useState } from 'react'
import { COLOR_NAMES, formatAlg, randomMoveScramble } from '@pivot/cube-engine'
import { createSession, solveDuration, type SolveSession } from '@pivot/solve-model'
import { startRecording, pickMimeType, type RecorderHandle } from '../recording/recorder.ts'
import { watchFrames, type FrameStats } from '../vision/frameStats.ts'
import { classify, meanLuma, nominalReferences, rgbToLab, sampleGrid, type References } from '../vision/color.ts'
import { saveSession } from '../storage/db.ts'
import { isTypingTarget } from '../lib/keymap.ts'
import { formatTime } from '../lib/format.ts'
import { navigate } from '../lib/router.ts'
import './CameraScreen.css'

/*
 * Webcam capture. What works today: camera access, measured frame timing,
 * lighting check, centre-calibrated sticker colour reading of the face held
 * in the guide, and full solve recording (footage + inspection/solve timing)
 * persisted chunk by chunk. Live move recognition is not implemented yet;
 * moves for a webcam solve are added in replay.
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
    const s = createSession({ alg: scramble, source: 'generated' })
    try {
      const r = await startRecording(stream, s.id)
      recorder.current = r
      const vs = stream.getVideoTracks()[0]?.getSettings()
      setSession({
        ...s,
        tags: ['webcam'],
        video: { recordingId: r.recordingId, mimeType: r.mimeType, mediaOffset: 0, width: vs?.width, height: vs?.height },
        timing: { ...s.timing, inspectionStart: 0 },
      })
      setPhase('inspecting')
    } catch (e) {
      setError((e as Error).message)
      setPhase('error')
    }
  }, [stream, scramble])

  const finishAttempt = useCallback(async (dnf: boolean) => {
    const r = recorder.current
    if (!r || !session) return
    const t = performance.now() - r.t0
    setPhase('saving')
    const { persistErrors } = await r.stop()
    const s: SolveSession = {
      ...session,
      status: dnf ? 'dnf' : 'complete',
      penalty: dnf ? 'dnf' : session.penalty,
      timing: { ...session.timing, solveEnd: t },
      notes: persistErrors.length ? `Some footage was not saved: ${persistErrors.join('; ')}` : session.notes,
    }
    await saveSession(s)
    recorder.current = null
    setSession(s)
    setPhase('saved')
  }, [session])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTypingTarget(e.target, 'input, textarea, select, button')) return
      if (e.key === ' ') {
        e.preventDefault()
        if (phase === 'preview' || phase === 'saved') void beginAttempt()
        else if (phase === 'inspecting' && session) {
          const t = performance.now() - recorder.current!.t0
          const penalty = t > 17000 ? 'dnf' : t > 15000 ? '+2' : 'none'
          setSession({ ...session, penalty, timing: { ...session.timing, inspectionEnd: t, solveStart: t } })
          setPhase('solving')
        } else if (phase === 'solving') void finishAttempt(false)
      } else if (e.key === 'Escape' && (phase === 'solving' || phase === 'inspecting')) void finishAttempt(true)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [phase, session, beginAttempt, finishAttempt])

  const recording = phase === 'inspecting' || phase === 'solving'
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
            {phase === 'inspecting' && <>Inspecting. Press <span className="kbd">Space</span> when you start solving.</>}
            {phase === 'solving' && <>Press <span className="kbd">Space</span> when the cube is solved. <span className="kbd">Esc</span> records a DNF.</>}
            {phase === 'saving' && 'Saving footage…'}
            {phase === 'saved' && session && (
              <>
                Saved with footage. Moves are not recognised yet; open the replay to review the footage and enter moves.{' '}
                <button className="btn" onClick={() => navigate(`/replay/${session.id}`)}>Open replay</button>
              </>
            )}
          </p>
        </div>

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
