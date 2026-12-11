import { toFaceletString, type CubeState } from '@pivot/cube-engine'
import type { TwoPhaseRequest, TwoPhaseResponse } from '../workers/twophase.worker.ts'

/* Client for the two-phase solver worker (started on first use, shared by all screens). */

let worker: Worker | null = null
let nextId = 1
const pending = new Map<number, (r: TwoPhaseResponse) => void>()

function get(): Worker {
  if (!worker) {
    worker = new Worker(new URL('../workers/twophase.worker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = (e: MessageEvent<TwoPhaseResponse>) => {
      pending.get(e.data.id)?.(e.data)
      pending.delete(e.data.id)
    }
  }
  return worker
}

type Body = TwoPhaseRequest extends infer R ? (R extends TwoPhaseRequest ? Omit<R, 'id'> : never) : never

function ask(req: Body): Promise<string> {
  const id = nextId++
  return new Promise((resolve, reject) => {
    pending.set(id, (r) => (r.ok ? resolve(r.alg) : reject(new Error(r.error))))
    get().postMessage({ ...req, id } as TwoPhaseRequest)
  })
}

/** Start building the solver's tables now, so the first request is quick. */
export const warmTwoPhase = () => void get()

/** Moves that take the cube from `from` to `to`. */
export const pathBetweenInWorker = (from: CubeState, to: CubeState) => ask({ kind: 'path', from: toFaceletString(from), to: toFaceletString(to) })

/** A WCA-style random-state scramble. */
export const randomScrambleInWorker = () => ask({ kind: 'scramble' })
