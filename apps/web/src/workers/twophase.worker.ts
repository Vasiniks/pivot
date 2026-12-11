/// <reference lib="webworker" />
import { formatAlg, fromFaceletString } from '@pivot/cube-engine'
import { initTwoPhase, pathBetween, randomStateScramble } from '@pivot/solver/twophase'

/*
 * Two-phase solver worker: builds its tables once at start-up (a few seconds),
 * then finds random-state scrambles and paths between cube states.
 */

export type TwoPhaseRequest =
  | { id: number; kind: 'path'; from: string; to: string }
  | { id: number; kind: 'scramble' }

export type TwoPhaseResponse =
  | { id: number; ok: true; alg: string; ms: number }
  | { id: number; ok: false; error: string }

const ready = new Promise<void>((resolve) => {
  initTwoPhase()
  resolve()
})

self.onmessage = async (e: MessageEvent<TwoPhaseRequest>) => {
  const req = e.data
  const post = (r: TwoPhaseResponse) => (self as unknown as Worker).postMessage(r)
  await ready
  const t = performance.now()
  try {
    const alg = req.kind === 'path' ? pathBetween(fromFaceletString(req.from), fromFaceletString(req.to)) : randomStateScramble().alg
    post({ id: req.id, ok: true, alg: formatAlg(alg), ms: performance.now() - t })
  } catch (err) {
    post({ id: req.id, ok: false, error: (err as Error).message })
  }
}
