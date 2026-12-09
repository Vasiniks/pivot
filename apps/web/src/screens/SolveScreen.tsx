import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  applyMove,
  formatAlg,
  formatMove,
  fromFaceletString,
  isSolved,
  randomMoveScramble,
  type CubeState,
  type Move,
} from '@pivot/cube-engine'
import {
  appendEvent,
  createSession,
  makeEvent,
  reconstructSession,
  solveDuration,
  type SolveSession,
} from '@pivot/solve-model'
import { segmentCfop, tpsSummary, turningConsistency } from '@pivot/analytics'
import { CubeView } from '../ui/CubeView.tsx'
import { SolveTrack } from '../ui/SolveTrack.tsx'
import { StageSplits } from '../ui/StageSplits.tsx'
import { KEYMAP, KEY_GROUPS, isTypingTarget } from '../lib/keymap.ts'
import { formatTime, formatTps } from '../lib/format.ts'
import { saveSession } from '../storage/db.ts'
import { navigate } from '../lib/router.ts'
import './SolveScreen.css'

type Phase = 'ready' | 'inspecting' | 'solving' | 'done'

const INSPECTION_MS = 15000

function newScramble() {
  return formatAlg(randomMoveScramble(20))
}

export function SolveScreen() {
  const [scramble, setScramble] = useState(newScramble)
  const [session, setSession] = useState<SolveSession>(() => createSession({ alg: scramble, source: 'generated' }))
  const [phase, setPhase] = useState<Phase>('ready')
  const [cube, setCube] = useState<CubeState>(() => fromFaceletString(session.initialState))
  const [lastMove, setLastMove] = useState<Move | null>(null)
  const [now, setNow] = useState(0)
  const [saveError, setSaveError] = useState<string | null>(null)
  const t0 = useRef(0)
  const sessionRef = useRef(session)
  sessionRef.current = session
  const cubeRef = useRef(cube)
  cubeRef.current = cube
  const phaseRef = useRef(phase)
  phaseRef.current = phase

  const reset = useCallback((alg = newScramble()) => {
    const s = createSession({ alg, source: 'generated' })
    setScramble(alg)
    setSession(s)
    setCube(fromFaceletString(s.initialState))
    setLastMove(null)
    setPhase('ready')
    setNow(0)
    setSaveError(null)
  }, [])

  const finish = useCallback(async (s: SolveSession) => {
    setSession(s)
    setPhase('done')
    try {
      await saveSession(s)
    } catch (e) {
      setSaveError((e as Error).message)
    }
  }, [])

  // clock while inspecting/solving
  useEffect(() => {
    if (phase !== 'inspecting' && phase !== 'solving') return
    let raf = 0
    const tick = () => {
      setNow(performance.now() - t0.current)
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [phase])

  const startInspection = useCallback(() => {
    t0.current = performance.now()
    setSession((s) => ({ ...s, timing: { ...s.timing, inspectionStart: 0 } }))
    setPhase('inspecting')
  }, [])

  const doMove = useCallback(
    (move: Move) => {
      const p = phaseRef.current
      // moves only count inside a timed attempt
      if (p === 'ready' || p === 'done') return
      const t = performance.now() - t0.current
      const ev = makeEvent({ move, t, source: 'keyboard' })
      let s = appendEvent(sessionRef.current, ev)
      if (p === 'inspecting' && ev.type === 'turn') {
        const penalty = t > INSPECTION_MS + 2000 ? 'dnf' : t > INSPECTION_MS ? '+2' : 'none'
        s = { ...s, penalty, timing: { ...s.timing, inspectionEnd: t, solveStart: t } }
        setPhase('solving')
      }
      const next = applyMove(cubeRef.current, move)
      setCube(next)
      setLastMove(move)
      if (ev.type === 'turn' && isSolved(next) && (p === 'solving' || p === 'inspecting')) {
        void finish({ ...s, status: 'complete', timing: { ...s.timing, solveEnd: t } })
      } else {
        setSession(s)
      }
    },
    [finish],
  )

  const stopAsDnf = useCallback(() => {
    const s = sessionRef.current
    const t = performance.now() - t0.current
    void finish({ ...s, status: 'dnf', penalty: 'dnf', timing: { ...s.timing, solveEnd: t } })
  }, [finish])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return
      if (isTypingTarget(e.target, 'input, textarea, select, button')) return
      const p = phaseRef.current
      if (e.key === ' ') {
        e.preventDefault()
        if (p === 'ready') startInspection()
        else if (p === 'done') reset()
        return
      }
      if (e.key === 'Escape') {
        if (p === 'solving') stopAsDnf()
        else if (p === 'inspecting') reset(scramble)
        return
      }
      const move = KEYMAP[e.key.toLowerCase()]
      if (move && !e.repeat) {
        e.preventDefault()
        doMove(move)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [doMove, reset, scramble, startInspection, stopAsDnf])

  const rec = useMemo(() => reconstructSession(session), [session])
  const seg = useMemo(() => (session.events.length ? segmentCfop(rec, { startTime: session.timing.solveStart ?? undefined }) : null), [rec, session])
  const tps = tpsSummary(phase === 'solving' ? { ...session, timing: { ...session.timing, solveEnd: now } } : session)
  const consistency = turningConsistency(session)
  const recentTps = useMemo(() => {
    const turns = session.events.filter((e) => e.type === 'turn' && e.t > now - 1000)
    return phase === 'solving' ? turns.length : null
  }, [session, now, phase])

  const elapsed =
    phase === 'solving' ? now - (session.timing.solveStart ?? now) : phase === 'done' ? solveDuration(session) : 0
  const inspectionLeft = phase === 'inspecting' ? INSPECTION_MS - now : null

  const trackStart = session.timing.solveStart ?? session.events[0]?.t ?? 0
  const trackEnd = phase === 'solving' ? Math.max(trackStart + 3000, now) : (session.timing.solveEnd ?? trackStart + 3000)

  return (
    <div className="solve">
      <section className="solve-cube" aria-label="Cube">
        <CubeView state={cube} animate={lastMove} label="Virtual cube driven by keyboard input" />
        <div className="solve-input">
          <span className="status-tag">Input: keyboard</span>
          <a className="status-tag" data-tone="experimental" href="#/camera">
            Webcam capture is experimental
          </a>
        </div>
      </section>

      <section className="solve-side">
        <div className="solve-scramble">
          <p className="t-dim">Scramble</p>
          <p className="solve-scramble-alg t-condensed">{scramble}</p>
          <button className="btn btn-quiet" onClick={() => reset()} disabled={phase === 'solving' || phase === 'inspecting'}>
            New scramble
          </button>
        </div>

        <div className="solve-timer" aria-live="off">
          {phase === 'inspecting' ? (
            <span className="t-expanded solve-time" data-warn={inspectionLeft! < 3000}>
              {inspectionLeft! > 0 ? Math.ceil(inspectionLeft! / 1000) : inspectionLeft! > -2000 ? '+2' : 'DNF'}
            </span>
          ) : (
            <span className="t-expanded solve-time" data-dnf={phase === 'done' && elapsed == null}>
              {formatTime(elapsed, phase === 'solving' ? 2 : 3)}
            </span>
          )}
          <p className="solve-hint">
            {phase === 'ready' && <>Press <span className="kbd">Space</span> to start inspection. The timer starts on your first turn.</>}
            {phase === 'inspecting' && <>Inspecting. Rotations are allowed; your first turn starts the timer. <span className="kbd">Esc</span> cancels.</>}
            {phase === 'solving' && <><span className="kbd">Esc</span> stops the solve as a DNF.</>}
            {phase === 'done' && (
              <>
                {session.status === 'complete' ? 'Solved.' : 'Stopped as DNF.'} {saveError ? `Not saved: ${saveError}` : 'Saved to this browser.'}{' '}
                <button className="btn" onClick={() => navigate(`/replay/${session.id}`)}>Open replay</button>{' '}
                <span className="kbd">Space</span> for the next scramble.
              </>
            )}
          </p>
        </div>

        <dl className="solve-stats">
          <div><dt>Turns</dt><dd>{tps.turnCount}</dd></div>
          <div><dt>Rotations</dt><dd>{tps.rotationCount}</dd></div>
          <div><dt>TPS</dt><dd>{formatTps(tps.tps)}</dd></div>
          <div><dt>Last second</dt><dd>{recentTps ?? '—'}</dd></div>
          <div><dt>Gap variation</dt><dd title="Coefficient of variation of gaps between turns, pauses excluded. Lower is steadier.">{consistency ? consistency.cv.toFixed(2) : '—'}</dd></div>
        </dl>

        <StageSplits session={session} segmentation={seg} />

        <details className="solve-keys">
          <summary>Keyboard layout</summary>
          <ul>
            {KEY_GROUPS.map((g) => (
              <li key={g.label}>
                <span className="t-condensed">{formatMove(KEYMAP[g.keys[0]!]!)} / {formatMove(KEYMAP[g.keys[1]!]!)}</span>
                <span><span className="kbd">{g.keys[0]}</span> <span className="kbd">{g.keys[1]}</span></span>
              </li>
            ))}
          </ul>
        </details>
      </section>

      <section className="solve-track" aria-label="Solve track">
        {session.events.length > 0 ? (
          <SolveTrack session={session} segmentation={seg} start={trackStart} end={trackEnd} playhead={phase === 'solving' ? now : null} />
        ) : (
          <p className="t-dim solve-track-empty">Turns, rotations, pauses and TPS appear here as you solve.</p>
        )}
      </section>
    </div>
  )
}
