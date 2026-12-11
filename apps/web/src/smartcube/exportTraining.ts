import { sessionToWire, type SolveSession } from '@pivot/solve-model'
import { listSessions, loadSensorLog, recordingBlob, type SensorLog } from '../storage/db.ts'

/*
 * Training export for smart-cube recordings: the video and a JSON of the
 * session plus the raw cube messages, named alike so
 * scripts/ingest-smartcube.ts can pair them.
 */

function save(b: Blob, file: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(b)
  a.download = file
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000)
}

/** Download one recorded smart-cube session; false if it has no video or no cube log. */
export async function downloadForTraining(s: SolveSession, log?: SensorLog | null): Promise<boolean> {
  if (!s.video) return false
  const sensor = log ?? (await loadSensorLog(s.id))
  if (!sensor) return false
  const blob = await recordingBlob(s.video.recordingId)
  if (!blob) return false
  const name = `pivot-${s.createdAt.slice(0, 19).replace(/[:T]/g, '-')}-${s.id.slice(0, 8)}`
  const ext = s.video.mimeType.includes('mp4') ? 'mp4' : 'webm'
  save(blob, `${name}.${ext}`)
  save(new Blob([JSON.stringify({ format: 'pivot-smartcube-1', video: `${name}.${ext}`, session: sessionToWire(s), sensor })], { type: 'application/json' }), `${name}.json`)
  return true
}

/** Every saved session with video and a smart-cube log. */
export async function trainingSessions(): Promise<SolveSession[]> {
  const { sessions } = await listSessions()
  return sessions.filter((s) => s.video && s.events.some((e) => e.source === 'smartcube'))
}
