import { useCallback, useEffect, useRef, useState } from 'react'
import { parseAlg, NotationError } from '@pivot/cube-engine'
import { createSession, makeEvent, type SolveSession } from '@pivot/solve-model'
import { VisionClient } from '../lib/visionClient.ts'
import type { DecodeReply, FrameReply } from '../workers/vision.worker.ts'
import { createRecording, appendChunk, finalizeRecording, saveSession } from '../storage/db.ts'
import { navigate } from '../lib/router.ts'
import { formatTime } from '../lib/format.ts'
import './AnalyseScreen.css'

/*
 * Analyse a solve video: the cube is found and tracked in every frame
 * (anywhere in the frame, any viewing angle), then the whole clip is decoded
 * into moves, verified against every frame. With a known scramble the decoder
 * runs forward from it; without one, the clip must end with the cube solved
 * and it runs backward from there.
 */

type Phase = 'empty' | 'ready' | 'analysing' | 'decoding' | 'done' | 'saving' | 'error'

const STICKER_VAR = ['--st-white', '--st-red', '--st-green', '--st-yellow', '--st-orange', '--st-blue']
const MAX_ANALYSIS_WIDTH = 1280
const FLAG_BELOW = 0.6

function finderLabel(f: FrameReply['finder'] | undefined): string {
  if (!f || f.state === 'loading') return 'Loading'
  if (f.state === 'unavailable') return 'Not installed'
  return `${f.backend === 'webgpu' ? 'GPU' : 'CPU'}, ${f.ms.toFixed(0)} ms`
}

interface Progress {
  finder?: FrameReply['finder']
  frames: number
  tracked: number
  ms: number
  skipped: number
  mediaTime: number
}

export function AnalyseScreen() {
  const video = useRef<HTMLVideoElement>(null)
  const overlay = useRef<HTMLCanvasElement>(null)
  const grab = useRef<HTMLCanvasElement | null>(null)
  const client = useRef<VisionClient | null>(null)
  const lastReply = useRef<FrameReply | null>(null)
  const scale = useRef(1)
  const [file, setFile] = useState<File | null>(null)
  const [url, setUrl] = useState<string | null>(null)
  const [meta, setMeta] = useState<{ w: number; h: number; duration: number } | null>(null)
  const [phase, setPhase] = useState<Phase>('empty')
  const [error, setError] = useState<string | null>(null)
  const [scramble, setScramble] = useState('')
  const [speed, setSpeed] = useState(0.5)
  const [progress, setProgress] = useState<Progress>({ frames: 0, tracked: 0, ms: 0, skipped: 0, mediaTime: 0 })
  const [result, setResult] = useState<DecodeReply | null>(null)

  useEffect(() => () => client.current?.dispose(), [])
  useEffect(() => () => { if (url) URL.revokeObjectURL(url) }, [url])

  const choose = (f: File | null) => {
    if (!f) return
    setFile(f)
    setUrl(URL.createObjectURL(f))
    setResult(null)
    setError(null)
    setPhase('ready')
  }

  // overlay drawing, in the video element's letterboxed content box
  const draw = useCallback(() => {
    const c = overlay.current, v = video.current, r = lastReply.current
    if (!c || !v || !v.videoWidth) return
    const box = v.getBoundingClientRect()
    const dpr = window.devicePixelRatio || 1
    c.width = Math.round(box.width * dpr)
    c.height = Math.round(box.height * dpr)
    const ctx = c.getContext('2d')!
    ctx.clearRect(0, 0, c.width, c.height)
    if (!r) return
    const k = Math.min(box.width / v.videoWidth, box.height / v.videoHeight)
    const ox = (box.width - v.videoWidth * k) / 2, oy = (box.height - v.videoHeight * k) / 2
    const s = (k / scale.current) * dpr
    const X = (x: number) => ox * dpr + x * s
    const Y = (y: number) => oy * dpr + y * s
    const css = getComputedStyle(document.documentElement)
    if (r.roi) {
      ctx.setLineDash([4 * dpr, 4 * dpr])
      ctx.strokeStyle = css.getPropertyValue('--alu-3')
      ctx.lineWidth = dpr
      ctx.strokeRect(X(r.roi.x), Y(r.roi.y), r.roi.width * s, r.roi.height * s)
      ctx.setLineDash([])
    }
    if (r.box) {
      // the learned finder's box: corner brackets, so it reads as "where", not as a fitted outline
      const x0 = X(r.box.x), y0 = Y(r.box.y), x1 = X(r.box.x + r.box.width), y1 = Y(r.box.y + r.box.height)
      const L = Math.min(x1 - x0, y1 - y0) * 0.22
      ctx.lineWidth = 2 * dpr
      ctx.strokeStyle = css.getPropertyValue('--graphite-3')
      ctx.beginPath()
      for (const [cx, cy, dx, dy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x1, y1, -1, -1], [x0, y1, 1, -1]] as const) {
        ctx.moveTo(cx + dx * L, cy); ctx.lineTo(cx, cy); ctx.lineTo(cx, cy + dy * L)
      }
      ctx.stroke()
    }
    for (const f of r.faces) {
      ctx.beginPath()
      f.outline.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))))
      ctx.closePath()
      ctx.lineWidth = 2 * dpr
      ctx.setLineDash(f.consistent ? [] : [5 * dpr, 4 * dpr])
      ctx.strokeStyle = css.getPropertyValue(f.consistent ? '--ink' : '--amber')
      ctx.stroke()
    }
    ctx.setLineDash([])
    for (const st of r.stickers) {
      ctx.beginPath()
      ctx.arc(X(st.x), Y(st.y), 4.5 * dpr, 0, Math.PI * 2)
      const col = css.getPropertyValue(STICKER_VAR[st.colour]!)
      if (st.model) {
        ctx.lineWidth = 2 * dpr
        ctx.strokeStyle = col
        ctx.stroke()
      } else {
        ctx.fillStyle = col
        ctx.fill()
        ctx.lineWidth = 1 * dpr
        ctx.strokeStyle = css.getPropertyValue('--graphite-3')
        ctx.stroke()
      }
    }
  }, [])

  useEffect(() => {
    const onResize = () => draw()
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [draw])

  const analyse = useCallback(async () => {
    const v = video.current
    if (!v || !file) return
    let scr: string | null = scramble.trim() || null
    if (scr) {
      try {
        parseAlg(scr)
      } catch (e) {
        setError(e instanceof NotationError ? `The scramble could not be read: ${e.message}` : String(e))
        return
      }
    }
    setError(null)
    setResult(null)
    client.current?.dispose()
    const vc = new VisionClient()
    client.current = vc
    vc.reset()
    const stats: Progress = { frames: 0, tracked: 0, ms: 0, skipped: 0, mediaTime: 0 }
    vc.onFrame = (r) => {
      stats.frames++
      if (r.tracked) stats.tracked++
      stats.ms += r.ms
      stats.skipped = vc.skipped
      stats.finder = r.finder
      lastReply.current = r
      setProgress({ ...stats })
      draw()
    }
    scale.current = Math.min(1, MAX_ANALYSIS_WIDTH / v.videoWidth)
    const w = Math.round(v.videoWidth * scale.current), h = Math.round(v.videoHeight * scale.current)
    grab.current ??= document.createElement('canvas')
    const g = grab.current
    g.width = w
    g.height = h
    const gctx = g.getContext('2d', { willReadFrequently: true })!
    setPhase('analysing')
    v.pause()
    v.currentTime = 0
    await new Promise<void>((res) => v.addEventListener('seeked', () => res(), { once: true }))
    v.muted = true
    v.playbackRate = speed

    let lastT = -1
    const onFrame = (mediaTime: number) => {
      const t = mediaTime * 1000
      if (t === lastT) return
      lastT = t
      stats.mediaTime = t
      gctx.drawImage(v, 0, 0, w, h)
      vc.sendFrame(t, gctx.getImageData(0, 0, w, h))
    }
    const hasRvfc = 'requestVideoFrameCallback' in HTMLVideoElement.prototype
    let raf = 0
    const loopRvfc = () =>
      v.requestVideoFrameCallback((_now, m) => {
        onFrame(m.mediaTime)
        if (!v.ended && !v.paused) loopRvfc()
      })
    const loopRaf = () => {
      onFrame(v.currentTime)
      if (!v.ended && !v.paused) raf = requestAnimationFrame(loopRaf)
    }
    const ended = new Promise<void>((res) => v.addEventListener('ended', () => res(), { once: true }))
    await v.play()
    if (hasRvfc) loopRvfc()
    else loopRaf()
    await ended
    cancelAnimationFrame(raf)
    await vc.idle()
    setPhase('decoding')
    const res = await vc.decode(scr)
    setResult(res)
    if (!res.ok) {
      setError(res.error ?? 'Decoding failed.')
      setPhase('error')
    } else setPhase('done')
  }, [file, scramble, speed, draw])

  const save = useCallback(async () => {
    if (!result || !file || !meta) return
    setPhase('saving')
    try {
      const scr = scramble.trim()
      const base = createSession({ alg: scr, source: scr ? 'manual' : 'scanned' }, { initialState: result.initialState })
      const events = result.moves.map((m) =>
        makeEvent({
          move: parseAlg(m.move)[0]!,
          t: m.t,
          duration: m.duration,
          confidence: Math.min(1, Math.max(0, m.confidence)),
          source: 'vision',
          flagged: m.confidence < FLAG_BELOW,
        }),
      )
      // keep the video with the solve
      const recordingId = crypto.randomUUID()
      await createRecording({
        id: recordingId,
        sessionId: base.id,
        mimeType: file.type || 'video/mp4',
        createdAt: new Date().toISOString(),
        chunkCount: 0,
        bytes: 0,
        chunkTimes: [],
        finalized: false,
        durationMs: null,
      })
      const CHUNK = 8 * 1024 * 1024
      for (let off = 0, seq = 0; off < file.size; off += CHUNK, seq++) {
        await appendChunk(recordingId, seq, await file.slice(off, off + CHUNK).arrayBuffer(), 0)
      }
      await finalizeRecording(recordingId, meta.duration * 1000)
      const last = events.at(-1)
      const s: SolveSession = {
        ...base,
        events,
        timing: { inspectionStart: null, inspectionEnd: null, solveStart: events[0]?.t ?? null, solveEnd: last ? last.t + (last.duration ?? 0) : null },
        video: { recordingId, mimeType: file.type || 'video/mp4', mediaOffset: 0, width: meta.w, height: meta.h },
        status: result.finalSolved ? 'complete' : 'interrupted',
        tags: ['video-import', 'vision'],
        notes: `Recognised from ${file.name}.${scr ? '' : ' Scramble inferred from the video (decoded backward from the solved end).'} Confidence values are model estimates; flagged moves need checking.`,
      }
      await saveSession(s)
      navigate(`/replay/${s.id}`)
    } catch (e) {
      setError(`The solve could not be saved: ${(e as Error).message}`)
      setPhase('done')
    }
  }, [result, file, meta, scramble])

  const busy = phase === 'analysing' || phase === 'decoding' || phase === 'saving'
  const pct = meta && meta.duration ? Math.min(100, (progress.mediaTime / 10 / meta.duration)) : 0
  const flagged = result?.moves.filter((m) => m.confidence < FLAG_BELOW).length ?? 0

  return (
    <div className="analyse">
      <section className="analyse-stage" aria-label="Video">
        {url ? (
          <div className="analyse-frame">
            <video
              ref={video}
              className="analyse-video"
              src={url}
              playsInline
              muted
              controls={!busy}
              onLoadedMetadata={(e) => {
                const v = e.currentTarget
                setMeta({ w: v.videoWidth, h: v.videoHeight, duration: v.duration })
                draw()
              }}
            />
            <canvas ref={overlay} className="analyse-overlay" aria-hidden="true" />
          </div>
        ) : (
          <label className="analyse-drop">
            <span className="t-expanded analyse-drop-title">Open a solve video</span>
            <span className="t-dim">A recording of one solve, from any angle. MP4 or WebM from your own camera or a clip you have saved. Nothing leaves this device.</span>
            <input type="file" accept="video/*" onChange={(e) => choose(e.target.files?.[0] ?? null)} />
          </label>
        )}
      </section>

      <section className="analyse-side">
        <div>
          <p className="analyse-label">Video</p>
          {file && meta ? (
            <p className="analyse-file">
              <span className="analyse-name">{file.name}</span>
              <span className="t-dim">{meta.w}×{meta.h} · {formatTime(meta.duration * 1000)}</span>
            </p>
          ) : (
            <p className="t-dim analyse-note">No video open.</p>
          )}
          {file && (
            <label className="btn btn-quiet analyse-replace">
              Open another video
              <input type="file" accept="video/*" disabled={busy} onChange={(e) => choose(e.target.files?.[0] ?? null)} />
            </label>
          )}
        </div>

        <div>
          <label className="analyse-label" htmlFor="analyse-scramble">Scramble</label>
          <input
            id="analyse-scramble"
            className="analyse-input t-condensed"
            value={scramble}
            disabled={busy}
            spellCheck={false}
            placeholder="Optional"
            onChange={(e) => setScramble(e.target.value)}
          />
          <p className="analyse-note">
            {scramble.trim()
              ? 'Moves are decoded forward from this scramble, held in any orientation.'
              : 'Without a scramble the clip must end with the cube solved; moves are decoded backward from there.'}
          </p>
        </div>

        <fieldset className="analyse-speed" disabled={busy}>
          <legend className="analyse-label">Analysis speed</legend>
          {[0.25, 0.5, 1].map((s) => (
            <label key={s} className="analyse-radio">
              <input type="radio" name="speed" checked={speed === s} onChange={() => setSpeed(s)} />
              {s}×
            </label>
          ))}
          <p className="analyse-note">Slower playback lets every frame be analysed on slower machines. Frames that arrive while the previous one is still being analysed are skipped and counted.</p>
        </fieldset>

        <div className="analyse-actions">
          <button className="btn btn-primary" disabled={!file || busy} onClick={() => void analyse()}>
            {phase === 'done' ? 'Analyse again' : 'Analyse video'}
          </button>
          {phase === 'done' && result?.ok && (
            <button className="btn" onClick={() => void save()}>Save as solve</button>
          )}
        </div>

        {(phase === 'analysing' || phase === 'decoding' || progress.frames > 0) && (
          <dl className="analyse-stats">
            <div><dt>Progress</dt><dd>{phase === 'decoding' ? 'Decoding moves' : `${pct.toFixed(0)}%`}</dd></div>
            <div><dt>Frames analysed</dt><dd>{progress.frames}</dd></div>
            <div><dt>Cube found</dt><dd>{progress.frames ? `${((100 * progress.tracked) / progress.frames).toFixed(0)}%` : '–'}</dd></div>
            <div><dt>Per frame</dt><dd>{progress.frames ? `${(progress.ms / progress.frames).toFixed(0)} ms` : '–'}</dd></div>
            <div><dt>Skipped</dt><dd>{progress.skipped}</dd></div>
            <div><dt>Cube finder</dt><dd>{finderLabel(progress.finder)}</dd></div>
          </dl>
        )}

        {error && <p className="analyse-error" role="alert">{error}</p>}

        {result?.ok && (
          <div className="analyse-result">
            <p className="analyse-label">
              {result.moves.length} moves recognised{flagged ? `, ${flagged} flagged` : ''}
            </p>
            <p className="analyse-moves t-condensed">
              {result.moves.map((m, i) => (
                <span key={i} data-flagged={m.confidence < FLAG_BELOW || undefined} title={`${formatTime(m.t)} · confidence ${(m.confidence * 100).toFixed(0)}% (model estimate)`}>
                  {m.move}
                </span>
              ))}
            </p>
            {!result.finalConstraintMet && (
              <p className="analyse-note analyse-warn">No move sequence consistent with the video ends solved from this scramble. The result is the best unconstrained reading; check the scramble or the clip.</p>
            )}
            <p className="analyse-note">
              Recognised from {result.trackedFrames} of {result.frames} frames. Confidence is the decoder's own estimate, not a measured accuracy; moves below {FLAG_BELOW * 100}% are flagged for review in the replay.
            </p>
          </div>
        )}
      </section>
    </div>
  )
}
