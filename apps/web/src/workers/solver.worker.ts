/// <reference lib="webworker" />
import { fromFaceletString, formatAlg, type Color } from '@pivot/cube-engine'
import { solveCross } from '@pivot/solver/cross'

/*
 * Solver worker: keeps table generation and search off the UI thread.
 * Input states are raw facelet strings (orientation preserved).
 */

export interface CrossRequest {
  id: number
  kind: 'cross'
  state: string
  crossColor: Color
  limit?: number
}

export interface CrossResponse {
  id: number
  kind: 'cross'
  length: number
  rotation: string
  solutions: string[]
  ms: number
}

self.onmessage = (e: MessageEvent<CrossRequest>) => {
  const req = e.data
  const t = performance.now()
  const r = solveCross(fromFaceletString(req.state), req.crossColor, req.limit ?? 8)
  const res: CrossResponse = {
    id: req.id,
    kind: 'cross',
    length: r.length,
    rotation: formatAlg(r.rotation),
    solutions: r.solutions.map((s) => formatAlg(s)),
    ms: performance.now() - t,
  }
  ;(self as unknown as Worker).postMessage(res)
}
