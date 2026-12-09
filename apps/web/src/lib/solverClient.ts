import type { Color } from '@pivot/cube-engine'
import type { CrossRequest, CrossResponse } from '../workers/solver.worker.ts'

let worker: Worker | null = null
let nextId = 1
const pending = new Map<number, (r: CrossResponse) => void>()

function get(): Worker {
  if (!worker) {
    worker = new Worker(new URL('../workers/solver.worker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = (e: MessageEvent<CrossResponse>) => {
      pending.get(e.data.id)?.(e.data)
      pending.delete(e.data.id)
    }
  }
  return worker
}

export function solveCrossInWorker(state: string, crossColor: Color, limit = 8): Promise<CrossResponse> {
  const id = nextId++
  return new Promise((resolve) => {
    pending.set(id, resolve)
    get().postMessage({ id, kind: 'cross', state, crossColor, limit } satisfies CrossRequest)
  })
}
