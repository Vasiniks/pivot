import { useEffect, useRef, useState } from 'react'
import { SOLVED, applyAlg, applyMove, fromFaceletString, guideComplete, isSolved, parseAlg, replan, startGuide, statesEqual, stepGuide, type CubeState, type ScrambleGuide } from '@pivot/cube-engine'
import { pathBetweenInWorker } from '../lib/twophaseClient.ts'
import type { SmartCubeHandle } from './cubeContext.ts'

export interface GuideView {
  guide: ScrambleGuide | null
  /** a new path is being found (the cube was not where the plan expected) */
  finding: boolean
  /** the plan comes from the cube's state, not the scramble as written */
  rerouted: boolean
  error: string | null
}

/**
 * Guides scrambling on a connected smart cube while `active`; calls
 * `onComplete` once when the cube reaches the scramble's state.
 */
export function useScrambleGuide(smart: SmartCubeHandle, scramble: string, active: boolean, onComplete: () => void): GuideView {
  const [view, setView] = useState<GuideView>({ guide: null, finding: false, rerouted: false, error: null })
  const state = useRef<CubeState | null>(null)
  const guide = useRef<ScrambleGuide | null>(null)
  const ask = useRef(0)
  const done = useRef(false)
  const finding = useRef(false)
  const complete = useRef(onComplete)
  useEffect(() => {
    complete.current = onComplete
  }, [onComplete])

  const cube = smart.link.status === 'connected' ? smart.link.cube : null
  const ready = !!smart.live

  useEffect(() => {
    if (!active || !cube || !ready) {
      guide.current = null
      return
    }
    const moves = parseAlg(scramble)
    const target = applyAlg(SOLVED, moves)
    done.current = false

    const publish = (extra: Partial<GuideView> = {}) => {
      if (extra.finding !== undefined) finding.current = extra.finding
      setView((v) => ({ ...v, guide: guide.current, ...extra }))
    }
    const finish = () => {
      if (done.current) return
      done.current = true
      // after the turn that completed the scramble has reached every listener, so it is not
      // also taken as the first turn of the attempt that starts now
      queueMicrotask(() => complete.current())
    }
    // find a path from the cube's state now; if the cube moves meanwhile, ask again
    const reroute = () => {
      const id = ++ask.current
      const from = state.current!
      publish({ finding: true, rerouted: true })
      pathBetweenInWorker(from, target).then(
        (alg) => {
          if (id !== ask.current) return
          if (!statesEqual(state.current!, from)) return reroute()
          guide.current = replan(guide.current ?? startGuide([], target), parseAlg(alg))
          publish({ finding: false })
          if (guideComplete(guide.current, state.current!)) finish()
        },
        (err: Error) => id === ask.current && publish({ finding: false, error: err.message }),
      )
    }

    // from the cube's state: the scramble as written if solved, else a path from where it is
    const begin = (from: CubeState) => {
      ask.current++
      state.current = from
      guide.current = startGuide(moves, target)
      if (statesEqual(from, target)) {
        guide.current = replan(guide.current, [])
        publish({ rerouted: false, finding: false, error: null })
        finish()
      } else if (isSolved(from)) publish({ rerouted: false, finding: false, error: null })
      else reroute()
    }
    begin(smart.live!.state)

    const stop = cube.listen({
      move: (m) => {
        const move = parseAlg(m.move)[0]
        if (!move || !state.current || !guide.current || done.current) return
        state.current = applyMove(state.current, move)
        if (finding.current) return reroute()
        guide.current = stepGuide(guide.current, move, state.current)
        if (guide.current.lost) return reroute()
        publish()
        if (guideComplete(guide.current, state.current)) finish()
      },
      // the cube's own report wins over our tracking (e.g. after Reset cube)
      state: (st) => {
        if (done.current || !state.current) return
        const reported = fromFaceletString(st.facelets)
        if (!statesEqual(reported, state.current)) begin(reported)
      },
    })
    const asks = ask
    return () => {
      stop()
      asks.current++
    }
    // restart only when the scramble, the activity or the cube changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, cube, ready, scramble])

  return active && cube && ready ? view : IDLE
}

const IDLE: GuideView = { guide: null, finding: false, rerouted: false, error: null }
