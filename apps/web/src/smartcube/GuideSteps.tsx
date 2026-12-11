import { formatMove } from '@pivot/cube-engine'
import type { GuideView } from './useScrambleGuide.ts'
import './smartcube.css'

/** The scramble as it is being turned: done moves greyed, fixes for wrong turns in amber, the next turn underlined. */
export function GuideSteps({ view, scramble }: { view: GuideView; scramble: string }) {
  const g = view.guide
  if (!g) return <p className="solve-scramble-alg t-condensed">{scramble}</p>
  const fixes = g.plan.filter((s) => s.fix)
  const rest = g.plan.filter((s) => !s.fix)
  const next = g.plan[0]
  const status = view.error
    ? { text: `No path could be found: ${view.error}`, warn: true }
    : view.finding
      ? { text: 'Your cube is not where this scramble starts. Finding a path from its current state…', warn: false }
      : !next
        ? { text: 'Scrambled.', warn: false }
        : next.fix
          ? { text: `Wrong turn. Undo with ${fixes.map((s) => formatMove(s.move)).join(' ')}, then carry on.`, warn: true }
          : next.partial
            ? { text: `Half done: turn ${formatMove(next.move)} once more.`, warn: false }
            : { text: `Turn ${formatMove(next.move)}.`, warn: false }
  return (
    <>
      {view.rerouted && !view.finding && <p className="guide-status">Path from your cube’s current state to: <span className="t-condensed">{scramble}</span></p>}
      <p className="guide-steps t-condensed" aria-label={`Scramble progress: ${g.done} of ${g.total} turns done`}>
        {g.script.slice(0, g.done).map((m, i) => <span key={`d${i}`} data-s="done">{formatMove(m)}</span>)}
        {fixes.map((s, i) => <span key={`f${i}`} data-s="fix" data-now={i === 0 || undefined}>{formatMove(s.move)}</span>)}
        {rest.map((s, i) => <span key={`r${i}`} data-s={i === 0 && !fixes.length ? 'now' : undefined}>{formatMove(s.move)}</span>)}
      </p>
      <p className="guide-status" data-tone={status.warn ? 'warn' : undefined} aria-live="polite">
        {status.text}
        {g.mistakes > 0 && !status.warn && <span className="t-dim"> {g.mistakes} wrong {g.mistakes === 1 ? 'turn' : 'turns'} fixed.</span>}
      </p>
    </>
  )
}
