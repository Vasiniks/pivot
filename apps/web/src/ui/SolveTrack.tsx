import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { formatMove } from '@pivot/cube-engine'
import type { SolveSession } from '@pivot/solve-model'
import { findPauses, tpsSeries, type CfopSegmentation } from '@pivot/analytics'
import './SolveTrack.css'

/*
 * The solve track: one shared time axis for the TPS curve, CFOP stages, layer
 * turns and whole-cube rotations. Used identically live and in replay.
 */

const H_TPS = 64
const H_STAGE = 18
const H_TURN = 34
const H_ROT = 24
const H_AXIS = 18
const PAD_L = 58
const PAD_R = 12

const STAGE_LABEL: Record<string, string> = {
  cross: 'Cross', f2l1: 'Pair 1', f2l2: 'Pair 2', f2l3: 'Pair 3', f2l4: 'Pair 4', oll: 'OLL', pll: 'PLL',
}

export interface SolveTrackProps {
  session: SolveSession
  segmentation?: CfopSegmentation | null
  /** Visible window; defaults to solve start..end (or last event). */
  start: number
  end: number
  playhead?: number | null
  selectedIndex?: number | null
  onSeek?: (t: number) => void
  onSelectEvent?: (index: number) => void
}

export function SolveTrack({ session, segmentation, start, end, playhead, selectedIndex, onSeek, onSelectEvent }: SolveTrackProps) {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(800)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(240, e!.contentRect.width)))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const span = Math.max(1, end - start)
  const x = (t: number) => PAD_L + ((t - start) / span) * (width - PAD_L - PAD_R)
  const tFromX = (px: number) => start + ((px - PAD_L) / (width - PAD_L - PAD_R)) * span

  const series = useMemo(() => tpsSeries({ ...session, timing: { ...session.timing, solveStart: start, solveEnd: end } }, 1000, Math.max(16, span / 300)), [session, start, end, span])
  const maxTps = Math.max(4, ...series.map((p) => p.tps))
  const pauses = useMemo(() => findPauses(session), [session])

  const yTps = (v: number) => H_TPS - 4 - (v / maxTps) * (H_TPS - 10)
  const tpsPath = series.length
    ? `M${x(series[0]!.t)},${H_TPS} ` + series.map((p) => `L${x(p.t).toFixed(1)},${yTps(p.tps).toFixed(1)}`).join(' ') + ` L${x(series[series.length - 1]!.t)},${H_TPS} Z`
    : ''

  const yStage = H_TPS
  const yTurn = yStage + H_STAGE
  const yRot = yTurn + H_TURN
  const yAxis = yRot + H_ROT
  const total = yAxis + H_AXIS

  // label density: only label turns if there is room
  const turnCount = session.events.filter((e) => e.type === 'turn').length
  const labelTurns = (width - PAD_L - PAD_R) / Math.max(1, turnCount) > 18

  const ticks = useMemo(() => {
    const step = [500, 1000, 2000, 5000, 10000, 30000, 60000].find((s) => span / s <= 12) ?? 120000
    const out: number[] = []
    for (let t = Math.ceil(start / step) * step; t <= end; t += step) out.push(t)
    return out
  }, [start, end, span])

  const dragging = useRef(false)
  const seekFromPointer = (e: ReactPointerEvent<SVGSVGElement>) => {
    if (!onSeek) return
    const r = e.currentTarget.getBoundingClientRect()
    onSeek(Math.min(end, Math.max(start, tFromX(e.clientX - r.left))))
  }

  return (
    <div className="track" ref={ref}>
      <svg
        width={width}
        height={total}
        role="group"
        aria-label="Solve track: TPS, stages, turns and rotations over time"
        onPointerDown={(e) => {
          if ((e.target as Element).closest('[data-event]')) return
          dragging.current = true
          e.currentTarget.setPointerCapture(e.pointerId)
          seekFromPointer(e)
        }}
        onPointerMove={(e) => dragging.current && seekFromPointer(e)}
        onPointerUp={() => (dragging.current = false)}
      >
        {/* lanes */}
        <rect className="track-lane" x={0} y={yTurn} width={width} height={H_TURN} />
        <rect className="track-lane track-lane-rot" x={0} y={yRot} width={width} height={H_ROT} />
        <text className="track-lane-label" x={6} y={yTurn + H_TURN / 2 + 3}>Turns</text>
        <text className="track-lane-label" x={6} y={yRot + H_ROT / 2 + 3}>Rotations</text>
        <text className="track-lane-label" x={6} y={H_TPS / 2}>TPS</text>

        {/* pauses */}
        {pauses.map((p, i) => (
          <rect key={i} className="track-pause" x={x(p.start)} y={0} width={Math.max(1, x(p.end) - x(p.start))} height={yAxis}>
            <title>Pause {(p.duration / 1000).toFixed(2)} s</title>
          </rect>
        ))}

        {/* TPS */}
        <path className="track-tps" d={tpsPath} />
        <text className="track-scale" x={width - 4} y={10} textAnchor="end">{maxTps.toFixed(0)} tps</text>

        {/* stages */}
        {segmentation?.stages.filter((s) => s.lastEvent >= s.firstEvent).map((s) => {
          const a = session.events[s.firstEvent]!
          const b = session.events[s.lastEvent]!
          const x0 = x(a.t)
          const x1 = Math.max(x0 + 2, x(b.t + (b.duration ?? 0)))
          return (
            <g key={s.name} className="track-stage" data-reliable={s.reliable}>
              <rect x={x0} y={yStage + 3} width={x1 - x0} height={H_STAGE - 6} rx={2} />
              {x1 - x0 > 34 && (
                <text x={x0 + 4} y={yStage + 12.5}>{STAGE_LABEL[s.name]}{s.merged.length ? '+' : ''}</text>
              )}
            </g>
          )
        })}

        {/* events */}
        {session.events.map((e, i) => {
          const cx = x(e.t)
          const rot = e.type === 'rotation'
          const y0 = rot ? yRot : yTurn
          const h = rot ? H_ROT : H_TURN
          const low = e.confidence != null && e.confidence < 0.9
          return (
            <g
              key={e.id}
              data-event={i}
              className="track-event"
              data-selected={selectedIndex === i}
              data-flagged={e.flagged || undefined}
              data-low={low || undefined}
              onClick={() => onSelectEvent?.(i)}
            >
              <rect x={cx - 1} y={y0 + 4} width={2} height={h - 8} className="track-tick" />
              <rect x={cx - 6} y={y0} width={12} height={h} fill="transparent" />
              {(labelTurns || rot || selectedIndex === i) && (
                <text x={cx + 3} y={y0 + h - 7} className="track-move">{formatMove(e.move)}</text>
              )}
              <title>
                {formatMove(e.move)} at {((e.t - start) / 1000).toFixed(3)} s
                {e.confidence != null ? ` · confidence ${(e.confidence * 100).toFixed(0)}%` : ''}
                {e.flagged ? ' · flagged for review' : ''}
              </title>
            </g>
          )
        })}

        {/* axis */}
        {ticks.map((t) => (
          <g key={t} className="track-axis">
            <line x1={x(t)} x2={x(t)} y1={yAxis} y2={yAxis + 4} />
            <text x={x(t)} y={yAxis + 14} textAnchor="middle">{((t - start) / 1000).toFixed(span < 4000 ? 1 : 0)}s</text>
          </g>
        ))}

        {playhead != null && (
          <line className="track-playhead" x1={x(playhead)} x2={x(playhead)} y1={0} y2={yAxis} />
        )}
      </svg>
    </div>
  )
}
