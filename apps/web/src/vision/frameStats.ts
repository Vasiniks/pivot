/**
 * Measures real frame delivery from the camera using requestVideoFrameCallback
 * (falls back to requestAnimationFrame + currentTime changes). Reports the
 * observed frame rate and inter-frame jitter rather than trusting the
 * advertised camera frame rate.
 */
export interface FrameStats {
  fps: number
  jitterMs: number
  method: 'rvfc' | 'raf'
  /** Mean time from camera capture to callback, if the browser reports captureTime. */
  captureLatencyMs: number | null
}

export function watchFrames(video: HTMLVideoElement, onStats: (s: FrameStats) => void, windowSize = 60): () => void {
  const times: number[] = []
  const lat: number[] = []
  let stopped = false
  const push = (t: number, latency: number | null) => {
    times.push(t)
    if (latency != null) lat.push(latency)
    if (times.length > windowSize) times.shift()
    if (lat.length > windowSize) lat.shift()
    if (times.length >= 10 && times.length % 10 === 0) {
      const gaps = times.slice(1).map((v, i) => v - times[i]!)
      const mean = gaps.reduce((a, b) => a + b, 0) / gaps.length
      const sd = Math.sqrt(gaps.reduce((a, g) => a + (g - mean) ** 2, 0) / gaps.length)
      onStats({
        fps: 1000 / mean,
        jitterMs: sd,
        method: hasRvfc ? 'rvfc' : 'raf',
        captureLatencyMs: lat.length ? lat.reduce((a, b) => a + b, 0) / lat.length : null,
      })
    }
  }
  const hasRvfc = 'requestVideoFrameCallback' in HTMLVideoElement.prototype
  if (hasRvfc) {
    const cb = (now: number, meta: VideoFrameCallbackMetadata) => {
      if (stopped) return
      push(meta.presentationTime ?? now, meta.captureTime != null ? now - meta.captureTime : null)
      video.requestVideoFrameCallback(cb)
    }
    video.requestVideoFrameCallback(cb)
  } else {
    let lastT = -1
    const tick = (now: number) => {
      if (stopped) return
      if (video.currentTime !== lastT) {
        lastT = video.currentTime
        push(now, null)
      }
      requestAnimationFrame(tick)
    }
    requestAnimationFrame(tick)
  }
  return () => {
    stopped = true
  }
}
