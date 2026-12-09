import { appendChunk, createRecording, finalizeRecording } from '../storage/db.ts'

/*
 * Webcam recording lifecycle. The session timebase origin t0 is taken
 * immediately before MediaRecorder.start(), so media time 0 ≈ session time 0.
 * (Encoder start-up delay is device dependent and not yet measured; see
 * docs/research/recording-and-storage.md.) Every chunk is persisted as it
 * arrives so an interrupted session keeps all footage up to the last chunk.
 */

const PREFERRED_TYPES = [
  'video/webm;codecs=vp9',
  'video/webm;codecs=vp8',
  'video/webm',
  'video/mp4;codecs=avc1',
  'video/mp4',
]

export function pickMimeType(): string | null {
  if (typeof MediaRecorder === 'undefined') return null
  return PREFERRED_TYPES.find((t) => MediaRecorder.isTypeSupported(t)) ?? null
}

export interface RecorderHandle {
  recordingId: string
  mimeType: string
  /** performance.now() at the session origin. */
  t0: number
  stop(): Promise<{ durationMs: number; persistErrors: string[] }>
}

export async function startRecording(stream: MediaStream, sessionId: string, timesliceMs = 1000): Promise<RecorderHandle> {
  const mimeType = pickMimeType()
  if (!mimeType) throw new Error('This browser cannot record video (MediaRecorder unavailable).')
  const recordingId = globalThis.crypto.randomUUID()
  await createRecording({
    id: recordingId,
    sessionId,
    mimeType,
    createdAt: new Date().toISOString(),
    chunkCount: 0,
    bytes: 0,
    chunkTimes: [],
    finalized: false,
    durationMs: null,
  })
  const rec = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 4_000_000 })
  let seq = 0
  let writes = Promise.resolve()
  const persistErrors: string[] = []
  const t0 = performance.now()
  rec.ondataavailable = (e) => {
    if (!e.data.size) return
    const n = seq++
    const at = performance.now() - t0
    // serialise writes so chunk order and manifest updates stay consistent
    writes = writes.then(async () => {
      try {
        await appendChunk(recordingId, n, await e.data.arrayBuffer(), at)
      } catch (err) {
        persistErrors.push(`chunk ${n}: ${(err as Error).message}`)
      }
    })
  }
  rec.start(timesliceMs)
  return {
    recordingId,
    mimeType,
    t0,
    stop: () =>
      new Promise((resolve) => {
        rec.onstop = async () => {
          await writes
          const durationMs = performance.now() - t0
          await finalizeRecording(recordingId, durationMs)
          resolve({ durationMs, persistErrors })
        }
        if (rec.state === 'inactive') rec.onstop(new Event('stop'))
        else rec.stop()
      }),
  }
}
