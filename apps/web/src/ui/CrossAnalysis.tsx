import { useEffect, useState } from 'react'
import { serializeState, type Color } from '@pivot/cube-engine'
import type { Reconstruction } from '@pivot/solve-model'
import type { CfopSegmentation } from '@pivot/analytics'
import { solveCrossInWorker } from '../lib/solverClient.ts'
import type { CrossResponse } from '../workers/solver.worker.ts'

const COLOR = ['white', 'red', 'green', 'yellow', 'orange', 'blue']

/**
 * Cross analysis: what the solver measured in the solve vs. the computed
 * optimum from the same starting state. Both numbers are exact; the only
 * prediction-free claim made is the move-count difference.
 */
export function CrossAnalysis({ rec, seg }: { rec: Reconstruction; seg: CfopSegmentation | null }) {
  const cross = seg?.stages.find((s) => s.name === 'cross')
  // Start of the cross: after any inspection rotations, before the first layer turn.
  const firstTurn = rec.steps.findIndex((s) => s.event.type === 'turn')
  const startState = firstTurn <= 0 ? rec.initial : rec.steps[firstTurn - 1]!.after
  const stateKey = serializeState(startState)
  const crossColor = seg?.crossColor
  const [res, setRes] = useState<CrossResponse | null>(null)
  const [err, setErr] = useState<string | null>(null)

  useEffect(() => {
    if (crossColor === undefined) return
    setRes(null)
    solveCrossInWorker(stateKey, crossColor as Color).then(setRes, (e: Error) => setErr(e.message))
  }, [stateKey, crossColor])

  if (!seg || !cross || crossColor === undefined) {
    return <p className="t-dim analysis-note">Cross analysis needs a solve whose cross can be found in the move stream.</p>
  }
  if (err) return <p className="analysis-note">Cross analysis failed: {err}</p>
  if (!res) return <p className="t-dim analysis-note">Computing the optimal {COLOR[crossColor]} cross…</p>

  const yours = cross.turnCount
  const diff = yours - res.length
  return (
    <div className="analysis">
      <p className="analysis-title">{COLOR[crossColor]} cross</p>
      <dl className="analysis-compare">
        <div><dt>Your cross</dt><dd>{yours} turns{cross.merged.length ? ' (incl. pairs solved with it)' : ''}</dd></div>
        <div><dt>Shortest possible</dt><dd>{res.length} turns</dd></div>
      </dl>
      <p className="analysis-verdict">
        {cross.merged.length
          ? 'Your cross was solved together with F2L pairs, so the counts are not directly comparable.'
          : diff <= 0
            ? 'Your cross was optimal in move count.'
            : `An optimal cross saves ${diff} turn${diff > 1 ? 's' : ''} from the same starting position.`}
      </p>
      <ol className="analysis-solutions t-condensed">
        {res.solutions.slice(0, 5).map((s) => (
          <li key={s}>{res.rotation ? <span className="t-dim">{res.rotation} </span> : null}{s || '(already solved)'}</li>
        ))}
      </ol>
      <p className="t-dim analysis-note">
        Shortest by move count only. Which of these is fastest to execute, and how each sets up the first pair, is not analysed yet.
      </p>
    </div>
  )
}
