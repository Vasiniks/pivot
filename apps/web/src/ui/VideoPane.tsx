import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react'
import type { VideoRef } from '@pivot/solve-model'
import { getRecording, recordingBlob } from '../storage/db.ts'

export interface VideoPaneHandle {
  /** Seek so the frame shown corresponds to session time `t` (ms). */
  seek(t: number): void
  play(rate: number): void
  pause(): void
  /** Current session time of the video while playing, else null. */
  sessionTime(): number | null
}

/**
 * Original webcam footage, mapped onto the session timebase via the
 * recording's media offset (session time of media time 0).
 */
export const VideoPane = forwardRef<VideoPaneHandle, { videoRef: VideoRef }>(function VideoPane({ videoRef }, ref) {
  const el = useRef<HTMLVideoElement>(null)
  const [url, setUrl] = useState<string | null>(null)
  const [status, setStatus] = useState<string>('Loading footage…')

  useEffect(() => {
    let revoked: string | null = null
    ;(async () => {
      const m = await getRecording(videoRef.recordingId)
      const blob = await recordingBlob(videoRef.recordingId)
      if (!m || !blob || blob.size === 0) {
        setStatus('The footage for this solve is missing from this browser.')
        return
      }
      revoked = URL.createObjectURL(blob)
      setUrl(revoked)
      setStatus(m.finalized ? '' : 'Recovered from an interrupted recording; the end may be missing.')
    })().catch((e: Error) => setStatus(`Footage could not be loaded: ${e.message}`))
    return () => {
      if (revoked) URL.revokeObjectURL(revoked)
    }
  }, [videoRef.recordingId])

  useImperativeHandle(ref, () => ({
    seek(t) {
      const v = el.current
      if (v) v.currentTime = Math.max(0, (t - videoRef.mediaOffset) / 1000)
    },
    play(rate) {
      const v = el.current
      if (!v) return
      v.playbackRate = rate
      void v.play().catch(() => {})
    },
    pause() {
      el.current?.pause()
    },
    sessionTime() {
      const v = el.current
      if (!v || v.paused || v.readyState < 2) return null
      return v.currentTime * 1000 + videoRef.mediaOffset
    },
  }), [videoRef.mediaOffset])

  return (
    <div className="videopane">
      {url && <video ref={el} src={url} muted playsInline preload="auto" style={{ width: '100%', height: '100%', objectFit: 'contain', background: 'var(--graphite-3)' }} />}
      {status && <p className="t-dim" style={{ fontSize: 'var(--t-sm)' }}>{status}</p>}
    </div>
  )
})
