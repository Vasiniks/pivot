import { openDB, type DBSchema, type IDBPDatabase } from 'idb'
import { sessionFromWire, sessionToWire, type SolveSession, type WireSession } from '@pivot/solve-model'

/*
 * Local persistence.
 *  sessions   — solve sessions in wire format (event stream, timing, scramble…)
 *  recordings — one manifest per webcam recording; written first, `finalized` last
 *  chunks     — video bytes, one record per MediaRecorder chunk, as ArrayBuffer
 *               (Safari has known failures storing Blobs in IndexedDB)
 * Derived data (states, analytics) is never stored; it is recomputed from events.
 */

export interface RecordingManifest {
  id: string
  sessionId: string
  mimeType: string
  createdAt: string
  /** performance.now() offset handling is in the session's VideoRef. */
  chunkCount: number
  bytes: number
  /** Session-time of each chunk's arrival, for recovery and duration estimates. */
  chunkTimes: number[]
  finalized: boolean
  durationMs: number | null
}

export interface ChunkRecord {
  recordingId: string
  seq: number
  data: ArrayBuffer
}

/**
 * Raw smart-cube messages for one session, kept with both clocks so the
 * session's measured moves can be re-timed later (cube clock fit, video sync).
 */
export interface SensorLog {
  sessionId: string
  device: string
  /** performance.now() of the session origin (recorder t0); host times below are absolute */
  t0: number
  moves: { move: string; hostT: number | null; cubeT: number | null }[]
  states: { hostT: number; facelets: string }[]
}

interface PivotDB extends DBSchema {
  sensorLogs: { key: string; value: SensorLog }
  sessions: { key: string; value: WireSession; indexes: { createdAt: string } }
  recordings: { key: string; value: RecordingManifest; indexes: { sessionId: string } }
  chunks: { key: [string, number]; value: ChunkRecord; indexes: { recordingId: string } }
}

let dbPromise: Promise<IDBPDatabase<PivotDB>> | null = null

export function db() {
  dbPromise ??= openDB<PivotDB>('pivot', 2, {
    upgrade(d, oldVersion) {
      if (oldVersion < 1) {
        d.createObjectStore('sessions', { keyPath: 'id' }).createIndex('createdAt', 'createdAt')
        d.createObjectStore('recordings', { keyPath: 'id' }).createIndex('sessionId', 'sessionId')
        d.createObjectStore('chunks', { keyPath: ['recordingId', 'seq'] }).createIndex('recordingId', 'recordingId')
      }
      if (oldVersion < 2) d.createObjectStore('sensorLogs', { keyPath: 'sessionId' })
    },
  })
  return dbPromise
}

export async function saveSession(s: SolveSession) {
  await (await db()).put('sessions', sessionToWire(s))
}

export async function loadSession(id: string): Promise<SolveSession | null> {
  const w = await (await db()).get('sessions', id)
  return w ? sessionFromWire(w) : null
}

/** All sessions, oldest first. Corrupt records are skipped and reported. */
export async function listSessions(): Promise<{ sessions: SolveSession[]; errors: string[] }> {
  const all = await (await db()).getAllFromIndex('sessions', 'createdAt')
  const sessions: SolveSession[] = []
  const errors: string[] = []
  for (const w of all) {
    try {
      sessions.push(sessionFromWire(w))
    } catch (e) {
      errors.push(`${w.id}: ${(e as Error).message}`)
    }
  }
  return { sessions, errors }
}

export async function deleteSession(id: string) {
  const d = await db()
  const recs = await d.getAllFromIndex('recordings', 'sessionId', id)
  for (const r of recs) await deleteRecording(r.id)
  await d.delete('sensorLogs', id)
  await d.delete('sessions', id)
}

// ── recordings ────────────────────────────────────────────────────────────

export async function createRecording(m: RecordingManifest) {
  await (await db()).put('recordings', m)
}

/** Append one chunk atomically together with the manifest update. */
export async function appendChunk(recordingId: string, seq: number, data: ArrayBuffer, sessionTime: number) {
  const tx = (await db()).transaction(['recordings', 'chunks'], 'readwrite')
  const m = await tx.objectStore('recordings').get(recordingId)
  if (!m) throw new Error(`Recording ${recordingId} not found`)
  await tx.objectStore('chunks').put({ recordingId, seq, data })
  m.chunkCount = Math.max(m.chunkCount, seq + 1)
  m.bytes += data.byteLength
  m.chunkTimes[seq] = sessionTime
  await tx.objectStore('recordings').put(m)
  await tx.done
}

export async function finalizeRecording(recordingId: string, durationMs: number) {
  const d = await db()
  const m = await d.get('recordings', recordingId)
  if (!m) return
  await d.put('recordings', { ...m, finalized: true, durationMs })
}

export async function getRecording(id: string) {
  return (await db()).get('recordings', id)
}

export async function recordingBlob(id: string): Promise<Blob | null> {
  const d = await db()
  const m = await d.get('recordings', id)
  if (!m) return null
  const chunks = await d.getAllFromIndex('chunks', 'recordingId', id)
  chunks.sort((a, b) => a.seq - b.seq)
  return new Blob(
    chunks.map((c) => c.data),
    { type: m.mimeType },
  )
}

export async function deleteRecording(id: string) {
  const d = await db()
  const tx = d.transaction(['recordings', 'chunks'], 'readwrite')
  const keys = await tx.objectStore('chunks').index('recordingId').getAllKeys(id)
  for (const k of keys) await tx.objectStore('chunks').delete(k)
  await tx.objectStore('recordings').delete(id)
  await tx.done
}

/** Recordings that never got finalized (tab closed or crashed mid-solve). */
export async function unfinishedRecordings(): Promise<RecordingManifest[]> {
  const all = await (await db()).getAll('recordings')
  return all.filter((r) => !r.finalized)
}

// ── export / import ───────────────────────────────────────────────────────

export interface ExportBundle {
  format: 'pivot-export'
  version: 1
  exportedAt: string
  sessions: WireSession[]
}

/** Export solve data (event streams, timing, analysis inputs). Video is exported separately. */
export async function exportSessions(): Promise<ExportBundle> {
  const sessions = await (await db()).getAll('sessions')
  return { format: 'pivot-export', version: 1, exportedAt: new Date().toISOString(), sessions }
}

export async function importSessions(raw: unknown): Promise<{ imported: number; skipped: string[] }> {
  const b = raw as ExportBundle
  if (b?.format !== 'pivot-export' || !Array.isArray(b.sessions)) throw new Error('Not a PIVOT export file')
  const skipped: string[] = []
  let imported = 0
  for (const w of b.sessions) {
    try {
      await saveSession(sessionFromWire(w))
      imported++
    } catch (e) {
      skipped.push(`${(w as { id?: string }).id ?? '?'}: ${(e as Error).message}`)
    }
  }
  return { imported, skipped }
}

export async function saveSensorLog(log: SensorLog) {
  await (await db()).put('sensorLogs', log)
}

export async function loadSensorLog(sessionId: string): Promise<SensorLog | null> {
  return (await (await db()).get('sensorLogs', sessionId)) ?? null
}

export async function storageEstimate() {
  if (!navigator.storage?.estimate) return null
  return navigator.storage.estimate()
}
