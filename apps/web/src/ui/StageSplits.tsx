import type { SolveSession } from '@pivot/solve-model'
import type { CfopSegmentation } from '@pivot/analytics'
import { formatTime } from '../lib/format.ts'
import './StageSplits.css'

const LABEL: Record<string, string> = {
  cross: 'Cross', f2l1: 'Pair 1', f2l2: 'Pair 2', f2l3: 'Pair 3', f2l4: 'Pair 4', oll: 'OLL', pll: 'PLL',
}
const COLOR_NAME = ['white', 'red', 'green', 'yellow', 'orange', 'blue']

/**
 * CFOP splits derived from the reconstructed states. Stages built from
 * low-confidence or flagged events are marked as unverified rather than hidden.
 */
export function StageSplits({ session, segmentation, onSelect }: {
  session: SolveSession
  segmentation: CfopSegmentation | null
  onSelect?: (eventIndex: number) => void
}) {
  if (!segmentation || !segmentation.stages.length) {
    return <p className="splits-empty t-dim">CFOP stages appear once the cross is solved.</p>
  }
  const rows = segmentation.stages.filter((s) => s.lastEvent >= s.firstEvent)
  return (
    <div className="splits">
      <p className="splits-head t-dim">
        {COLOR_NAME[segmentation.crossColor]} cross{segmentation.xcross ? ', x-cross' : ''}
        {!segmentation.complete && ' (in progress)'}
      </p>
      <table>
        <thead>
          <tr><th scope="col">Stage</th><th scope="col">Time</th><th scope="col">Turns</th><th scope="col">TPS</th></tr>
        </thead>
        <tbody>
          {rows.map((s) => (
            <tr key={s.name} data-reliable={s.reliable} onClick={() => onSelect?.(s.firstEvent)} style={{ cursor: onSelect ? 'pointer' : undefined }}>
              <th scope="row">
                {LABEL[s.name]}
                {s.merged.length > 0 && <span className="t-dim"> + {s.merged.map((m) => LABEL[m]).join(', ')}</span>}
                {!s.reliable && <span className="splits-flag" title="Contains low-confidence or flagged moves"> unverified</span>}
              </th>
              <td>{s.durationMs != null ? formatTime(s.durationMs, 2) : '—'}</td>
              <td>{s.turnCount}{s.rotationCount ? <span className="t-dim"> +{s.rotationCount}r</span> : null}</td>
              <td>{s.durationMs ? (s.turnCount / (s.durationMs / 1000)).toFixed(1) : '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {session.events.some((e) => e.flagged) && <p className="splits-note">Flagged moves are awaiting review.</p>}
    </div>
  )
}
