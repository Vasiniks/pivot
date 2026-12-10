import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { COLOR_NAMES, formatMove, parseAlg, type Move } from '@pivot/cube-engine'
import {
  applyCorrection,
  eventIndexAt,
  makeEvent,
  reconstructSession,
  solveDuration,
  type CorrectionOp,
  type SolveSession,
} from '@pivot/solve-model'
import { confidenceSummary, findPauses, segmentCfop, tpsSummary, turningConsistency } from '@pivot/analytics'
import { CubeView } from '../ui/CubeView.tsx'
import { SolveTrack } from '../ui/SolveTrack.tsx'
import { StageSplits } from '../ui/StageSplits.tsx'
import { CrossAnalysis } from '../ui/CrossAnalysis.tsx'
import { VideoPane, type VideoPaneHandle } from '../ui/VideoPane.tsx'
import { loadSession, saveSession } from '../storage/db.ts'
import { formatDate, formatTime, formatTps } from '../lib/format.ts'
import { isTypingTarget } from '../lib/keymap.ts'
import './ReplayScreen.css'

type View = 'both' | '3d' | 'video'
const SPEEDS = [0.25, 0.5, 1, 2]

export function ReplayScreen({ id }: { id: string }) {
  const [session, setSession] = useState<SolveSession | null | undefined>(undefined)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    loadSession(id).then(setSession, (e: Error) => setError(e.message))
  }, [id])

  if (error) return <p className="replay-msg">This solve could not be loaded: {error}</p>
  if (session === undefined) return <p className="replay-msg t-dim">Loading solve…</p>
  if (session === null) return <p className="replay-msg">No solve with this id is stored in this browser. <a href="#/history">Back to history</a></p>
  return <Replay session={session} onChange={async (s) => { setSession(s); await saveSession(s) }} />
}

function Replay({ session, onChange }: { session: SolveSession; onChange: (s: SolveSession) => void }) {
  const rec = useMemo(() => reconstructSession(session), [session])
  const seg = useMemo(() => segmentCfop(rec, { startTime: session.timing.solveStart ?? undefined }), [rec, session])
  const events = session.events

  const start = Math.min(session.timing.solveStart ?? Infinity, events[0]?.t ?? 0)
  const end = Math.max(session.timing.solveEnd ?? 0, (events.at(-1)?.t ?? 0) + (events.at(-1)?.duration ?? 0), start + 500)

  const [t, setT] = useState(start)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [view, setView] = useState<View>(session.video ? 'both' : '3d')
  const [animMove, setAnimMove] = useState<Move | null>(null)
  const video = useRef<VideoPaneHandle>(null)

  const index = eventIndexAt(events, t)
  const state = index < 0 ? rec.initial : rec.steps[index]!.after
  const prevIndex = useRef(index)
  useEffect(() => {
    // animate only single forward steps; jumps and rewinds snap
    setAnimMove(index === prevIndex.current + 1 && index >= 0 ? events[index]!.move : null)
    prevIndex.current = index
  }, [index, events])

  const seek = useCallback(
    (nt: number) => {
      const c = Math.min(end, Math.max(start, nt))
      setT(c)
      video.current?.seek(c)
    },
    [start, end],
  )

  // playback clock: the video is the master clock when present
  useEffect(() => {
    if (!playing) return
    let raf = 0
    let last = performance.now()
    const tick = (now: number) => {
      const vt = video.current?.sessionTime()
      setT((cur) => {
        const next = vt != null && view !== '3d' ? vt : cur + (now - last) * speed
        if (next >= end) {
          setPlaying(false)
          return end
        }
        return next
      })
      last = now
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    video.current?.play(speed)
    return () => {
      cancelAnimationFrame(raf)
      video.current?.pause()
    }
  }, [playing, speed, end, view])

  const stepTo = useCallback(
    (i: number) => {
      setPlaying(false)
      if (i < 0) seek(start)
      else if (i < events.length) seek(events[i]!.t)
    },
    [events, seek, start],
  )

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTypingTarget(e.target, 'input, textarea, select')) return
      if (e.key === ' ') { e.preventDefault(); setPlaying((p) => !p) }
      else if (e.key === 'ArrowRight') { e.preventDefault(); stepTo(index + 1) }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); stepTo(index - 1) }
      else if (e.key === 'Home') stepTo(-1)
      else if (e.key === 'End') { setPlaying(false); seek(end) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [index, stepTo, seek, end])

  const correct = (op: CorrectionOp) => onChange(applyCorrection(session, op))

  const tps = tpsSummary(session)
  const consistency = turningConsistency(session)
  const pauses = findPauses(session)
  const conf = confidenceSummary(session)
  const cur = index >= 0 ? rec.steps[index]! : null

  return (
    <div className="replay" data-view={view}>
      <header className="replay-head">
        <div>
          <span className="t-expanded replay-time">{formatTime(solveDuration(session))}</span>
          <span className="t-dim replay-meta">
            {formatDate(session.createdAt)}, {session.status === 'complete' ? 'solved' : session.status}
            {session.penalty !== 'none' ? `, ${session.penalty.toUpperCase()}` : ''}
          </span>
          <p className="replay-scramble t-condensed">{session.scramble.alg}</p>
        </div>
        <div className="replay-views" role="radiogroup" aria-label="View">
          {(['both', '3d', 'video'] as View[]).map((v) => (
            <button key={v} role="radio" aria-checked={view === v} className="btn btn-quiet" data-on={view === v} onClick={() => setView(v)}>
              {v === 'both' ? 'Webcam + 3D' : v === '3d' ? '3D' : 'Webcam'}
            </button>
          ))}
        </div>
      </header>

      <div className="replay-stage">
        {view !== '3d' && (
          <div className="replay-video">
            {session.video ? (
              <VideoPane ref={video} videoRef={session.video} />
            ) : (
              <p className="t-dim replay-novideo">No webcam footage: this solve was entered with the keyboard.</p>
            )}
          </div>
        )}
        {view !== 'video' && (
          <div className="replay-cube">
            <CubeView state={state} animate={playing || animMove ? animMove : null} animMs={Math.min(160, 160 / speed)} label={`Cube state after move ${index + 1}`} />
          </div>
        )}
        <aside className="replay-inspect" aria-label="Selected move">
          {cur ? (
            <MoveInspector
              key={cur.event.id}
              index={index}
              step={cur}
              onCorrect={correct}
            />
          ) : (
            <p className="t-dim">Scrambled state, before the first move. Step forward with <span className="kbd">→</span>.</p>
          )}
          <InsertMove afterIndex={index} session={session} start={start} onCorrect={correct} />
        </aside>
      </div>

      <div className="replay-transport">
        <button className="btn" onClick={() => stepTo(-1)} aria-label="Go to start">|◀</button>
        <button className="btn" onClick={() => stepTo(index - 1)} aria-label="Previous move">◀</button>
        <button className="btn btn-primary replay-play" onClick={() => setPlaying((p) => !p)}>{playing ? 'Pause' : 'Play'}</button>
        <button className="btn" onClick={() => stepTo(index + 1)} aria-label="Next move">▶</button>
        <span className="replay-clock">{formatTime(t - start, 2)} <span className="t-dim">/ {formatTime(end - start, 2)}</span></span>
        <span className="replay-count t-dim">move {Math.max(0, index + 1)} of {events.length}</span>
        <div className="replay-speed" role="radiogroup" aria-label="Playback speed">
          {SPEEDS.map((s) => (
            <button key={s} role="radio" aria-checked={speed === s} className="btn btn-quiet" data-on={speed === s} onClick={() => setSpeed(s)}>{s}×</button>
          ))}
        </div>
      </div>

      <SolveTrack session={session} segmentation={seg} start={start} end={end} playhead={t} selectedIndex={index} onSeek={(nt) => { setPlaying(false); seek(nt) }} onSelectEvent={stepTo} />

      <div className="replay-lower">
        <ol className="replay-moves" aria-label="Moves">
          {events.map((e, i) => (
            <li key={e.id}>
              <button
                className="replay-move"
                data-current={i === index}
                data-rot={e.type === 'rotation'}
                data-flagged={e.flagged || undefined}
                onClick={() => stepTo(i)}
              >
                {formatMove(e.move)}
              </button>
            </li>
          ))}
        </ol>
        <div className="replay-analytics">
          <StageSplits session={session} segmentation={seg} onSelect={stepTo} />
          <dl className="replay-stats">
            <div><dt>Turns</dt><dd>{tps.turnCount}</dd></div>
            <div><dt>Rotations</dt><dd>{tps.rotationCount}</dd></div>
            <div><dt>TPS</dt><dd>{formatTps(tps.tps)}</dd></div>
            <div><dt>Pauses</dt><dd>{pauses.length}</dd></div>
            <div><dt>Gap variation</dt><dd>{consistency ? consistency.cv.toFixed(2) : '—'}</dd></div>
            <div><dt>Recognised moves</dt><dd>{conf.recognised}</dd></div>
            {conf.measured > 0 && <div><dt>Measured by smart cube</dt><dd>{conf.measured}</dd></div>}
            <div><dt>Corrections</dt><dd>{session.corrections.length}</dd></div>
          </dl>
          <CrossAnalysis rec={rec} seg={seg} />
          <p className="replay-analysis-note t-dim">
            F2L, OLL and PLL analysis is not built yet.
          </p>
        </div>
      </div>
    </div>
  )
}

function orientationText(o: { top: number; front: number }) {
  const n = COLOR_NAMES as Record<number, string>
  return `${n[o.top]} top, ${n[o.front]} front`
}

function MoveInspector({ index, step, onCorrect }: {
  index: number
  step: ReturnType<typeof reconstructSession>['steps'][number]
  onCorrect: (op: CorrectionOp) => void
}) {
  const e = step.event
  const [text, setText] = useState(formatMove(e.move))
  const [err, setErr] = useState<string | null>(null)
  const submit = () => {
    try {
      const m = parseAlg(text)
      if (m.length !== 1) throw new Error('Enter exactly one move')
      onCorrect({ kind: 'replace', eventId: e.id, move: m[0]! })
      setErr(null)
    } catch (x) {
      setErr((x as Error).message)
    }
  }
  return (
    <div className="inspect">
      <p className="inspect-move t-expanded">{formatMove(e.move)}</p>
      <dl>
        <div><dt>Move</dt><dd>{index + 1}, {e.type === 'rotation' ? 'whole-cube rotation' : 'layer turn'}</dd></div>
        <div><dt>Source</dt><dd>{e.source}{e.confidence != null ? `, ${(e.confidence * 100).toFixed(0)}% confidence` : ''}</dd></div>
        <div><dt>Orientation after</dt><dd>{orientationText(step.orientationAfter)}</dd></div>
        {e.flagged && <div><dt>Status</dt><dd className="inspect-flag">Flagged for review</dd></div>}
      </dl>
      <form className="inspect-fix" onSubmit={(x) => { x.preventDefault(); submit() }}>
        <label>
          <span>Correct to</span>
          <input value={text} onChange={(x) => setText(x.target.value)} aria-invalid={!!err} size={5} />
        </label>
        <button className="btn" type="submit">Replace</button>
        <button className="btn btn-quiet" type="button" onClick={() => onCorrect({ kind: 'delete', eventId: e.id })}>Delete move</button>
        {e.flagged && <button className="btn btn-quiet" type="button" onClick={() => onCorrect({ kind: 'unflag', eventId: e.id })}>Mark correct</button>}
      </form>
      {err && <p className="inspect-err">{err}</p>}
    </div>
  )
}

function InsertMove({ afterIndex, session, start, onCorrect }: {
  afterIndex: number
  session: SolveSession
  start: number
  onCorrect: (op: CorrectionOp) => void
}) {
  const [text, setText] = useState('')
  const [err, setErr] = useState<string | null>(null)
  const ev = session.events
  const tPrev = afterIndex >= 0 ? ev[afterIndex]!.t : start
  const tNext = ev[afterIndex + 1]?.t ?? tPrev + 200
  return (
    <form
      className="inspect-insert"
      onSubmit={(x) => {
        x.preventDefault()
        try {
          const m = parseAlg(text)
          if (m.length !== 1) throw new Error('Enter exactly one move')
          // a missed move: placed between its neighbours; its exact time is unknown
          onCorrect({ kind: 'insert', event: makeEvent({ move: m[0]!, t: (tPrev + tNext) / 2, source: 'correction' }) })
          setText('')
          setErr(null)
        } catch (y) {
          setErr((y as Error).message)
        }
      }}
    >
      <label>
        <span>Insert a missed move here</span>
        <input value={text} onChange={(x) => setText(x.target.value)} placeholder="e.g. U'" size={5} />
      </label>
      <button className="btn" type="submit" disabled={!text.trim()}>Insert</button>
      {err && <p className="inspect-err">{err}</p>}
    </form>
  )
}
