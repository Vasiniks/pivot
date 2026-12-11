import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  applyMove,
  formatAlg,
  formatMove,
  fromFaceletString,
  isSolved,
  parseAlg,
  randomMoveScramble,
  type CubeState,
  type Move,
} from '@pivot/cube-engine'
import {
  appendEvent,
  appendMeasuredTurn,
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
import { randomScrambleInWorker, warmTwoPhase } from '../lib/twophaseClient.ts'
import { useCube } from '../smartcube/cubeContext.ts'
import { useScrambleGuide } from '../smartcube/useScrambleGuide.ts'
import { GuideSteps } from '../smartcube/GuideSteps.tsx'
import './SolveScreen.css'

type Phase = 'ready' | 'inspecting' | 'solving' | 'done'

const INSPECTION_MS = 15000

function newScramble() {
  return formatAlg(randomMoveScramble(20))
}

/** A WCA-style random-state scramble from the solver worker; a random-move one if it is not ready in time. */
async function nextScramble(): Promise<string> {
  try {
    return await Promise.race([randomScrambleInWorker(), new Promise<never>((_, no) => setTimeout(() => no(new Error('timeout')), 2500))])
  } catch {
    return newScramble()
  }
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
  // the latest values for handlers (keys, cube messages); every place that changes them updates these too
  const sessionRef = useRef(session)
  const cubeRef = useRef(cube)
  const phaseRef = useRef(phase)
  const cubeConnected = useRef(false)
  const smart = useCube()
  const smartCube = smart.link.status === 'connected' ? smart.link.cube : null
  useEffect(() => {
    cubeConnected.current = !!smartCube
  }, [smartCube])
  // with a smart cube, the scramble for the next solve is guided while the last result stays on screen
  const [upcoming, setUpcoming] = useState<string | null>(null)

  const reset = useCallback((alg: string) => {
    const s = createSession({ alg, source: 'generated' })
    sessionRef.current = s
    cubeRef.current = fromFaceletString(s.initialState)
    phaseRef.current = 'ready'
    setScramble(alg)
    setSession(s)
    setCube(cubeRef.current)
    setLastMove(null)
    setPhase('ready')
    setNow(0)
    setSaveError(null)
    setUpcoming(null)
  }, [])
  const resetNew = useCallback(() => void nextScramble().then((alg) => reset(alg)), [reset])

  // the first scramble is a quick random-move one; swap in a random-state one once the solver is up,
  // unless an attempt or a guided scramble has begun
  useEffect(() => {
    warmTwoPhase()
    let live = true
    void nextScramble().then((alg) => live && phaseRef.current === 'ready' && !sessionRef.current.events.length && !cubeConnected.current && reset(alg))
    return () => {
      live = false
    }
  }, [reset])

  const finish = useCallback(async (s: SolveSession) => {
    sessionRef.current = s
    setSession(s)
    phaseRef.current = 'done'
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
    sessionRef.current = { ...sessionRef.current, timing: { ...sessionRef.current.timing, inspectionStart: 0 } }
    setSession(sessionRef.current)
    phaseRef.current = 'inspecting'
    setPhase('inspecting')
  }, [])

  const doMove = useCallback(
    (move: Move, source: 'keyboard' | 'smartcube' = 'keyboard', at?: number | null) => {
      const p = phaseRef.current
      // moves only count inside a timed attempt
      if (p === 'ready' || p === 'done') return
      // a smart cube's move carries its own arrival time (performance.now() clock);
      // a turn from before inspection began belongs to the scramble, not the attempt
      const t = at != null ? at - t0.current : performance.now() - t0.current
      if (t <= 0) return
      const ev = makeEvent({ move, t, source })
      let s = source === 'smartcube' ? appendMeasuredTurn(sessionRef.current, ev) : appendEvent(sessionRef.current, ev)
      if (p === 'inspecting' && ev.type === 'turn') {
        const penalty = t > INSPECTION_MS + 2000 ? 'dnf' : t > INSPECTION_MS ? '+2' : 'none'
        s = { ...s, penalty, timing: { ...s.timing, inspectionEnd: t, solveStart: t } }
        phaseRef.current = 'solving'
        setPhase('solving')
      }
      const next = applyMove(cubeRef.current, move)
      // several cube messages can arrive before React renders: keep the refs current
      cubeRef.current = next
      sessionRef.current = s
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
        else if (p === 'done') {
          if (upcoming) reset(upcoming)
          else resetNew()
        }
        return
      }
      if (e.key === 'Escape') {
        if (p === 'solving') stopAsDnf()
        else if (p === 'inspecting') reset(scramble)
        return
      }
      // the smart cube is the input while connected
      if (smartCube) return
      const move = KEYMAP[e.key.toLowerCase()]
      if (move && !e.repeat) {
        e.preventDefault()
        doMove(move)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [doMove, reset, resetNew, scramble, startInspection, stopAsDnf, smartCube, upcoming])

  // smart cube: turns during an attempt are the solve
  useEffect(() => {
    if (!smartCube) return
    return smartCube.listen({
      move: (m) => {
        const move = parseAlg(m.move)[0]
        if (move) doMove(move, 'smartcube', m.hostT)
      },
    })
  }, [smartCube, doMove])

  // after a smart-cube solve, the next scramble is ready to turn straight away
  useEffect(() => {
    if (phase !== 'done' || !smartCube || upcoming) return
    let live = true
    void nextScramble().then((alg) => live && setUpcoming(alg))
    return () => {
      live = false
    }
  }, [phase, smartCube, upcoming])

  const guideScramble = phase === 'done' ? upcoming : phase === 'ready' ? scramble : null
  const guide = useScrambleGuide(
    smart,
    guideScramble ?? '',
    !!smartCube && !!guideScramble,
    useCallback(() => {
      // scrambled: the next attempt begins with inspection
      if (phaseRef.current === 'done' && guideScramble) reset(guideScramble)
      startInspection()
    }, [guideScramble, reset, startInspection]),
  )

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
        {smartCube && smart.live && (phase === 'ready' || phase === 'done')
          ? <CubeView state={smart.live.state} animate={smart.live.move} animMs={90} label={`${smartCube.name}, as it is now`} />
          : <CubeView state={cube} animate={lastMove} animMs={smartCube ? 90 : 140} label={smartCube ? `${smartCube.name} during the solve` : 'Virtual cube driven by keyboard input'} />}
        <div className="solve-input">
          <span className="status-tag">Input: {smartCube ? smartCube.name : 'keyboard'}</span>
          <a className="status-tag" data-tone="experimental" href="#/camera">
            Webcam capture is experimental
          </a>
        </div>
      </section>

      <section className="solve-side">
        <div className="solve-scramble">
          <p className="t-dim">{phase === 'done' && smartCube ? 'Next scramble' : 'Scramble'}</p>
          {smartCube && guideScramble
            ? <GuideSteps view={guide} scramble={guideScramble} />
            : smartCube && phase === 'done'
              ? <p className="guide-status">Making the next scramble…</p>
              : <p className="solve-scramble-alg t-condensed">{scramble}</p>}
          <button className="btn btn-quiet" onClick={() => (phase === 'done' && smartCube ? setUpcoming(null) : resetNew())} disabled={phase === 'solving' || phase === 'inspecting'}>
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
            {phase === 'ready' && (smartCube
              ? <>Turn the scramble on your cube. Inspection starts when it is scrambled, or press <span className="kbd">Space</span> to start it now.</>
              : <>Press <span className="kbd">Space</span> to start inspection. The timer starts on your first turn.</>)}
            {phase === 'inspecting' && <>Inspecting. Rotations are allowed; your first turn starts the timer. <span className="kbd">Esc</span> cancels.</>}
            {phase === 'solving' && (smartCube
              ? <>The timer stops when the cube is solved. <span className="kbd">Esc</span> stops the solve as a DNF.</>
              : <><span className="kbd">Esc</span> stops the solve as a DNF.</>)}
            {phase === 'done' && (
              <>
                {session.status === 'complete' ? 'Solved.' : 'Stopped as DNF.'} {saveError ? `Not saved: ${saveError}` : 'Saved to this browser.'}{' '}
                <button className="btn" onClick={() => navigate(`/replay/${session.id}`)}>Open replay</button>{' '}
                {smartCube ? <>Turn the next scramble to go again.</> : <><span className="kbd">Space</span> for the next scramble.</>}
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
