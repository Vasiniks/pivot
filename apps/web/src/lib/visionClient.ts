import type { DecodeReply, FrameReply, VisionRequest } from '../workers/vision.worker.ts'

/*
 * Client for the vision worker. Frames are sent with their pixel buffer
 * transferred (no copy). At most one frame is in flight: if the worker is
 * still busy when the next frame is ready, that frame is skipped and counted,
 * so analysis never falls behind or queues unboundedly.
 */

export class VisionClient {
  private worker = new Worker(new URL('../workers/vision.worker.ts', import.meta.url), { type: 'module' })
  private busy = false
  private nextId = 1
  private decodeWaiter: ((r: DecodeReply) => void) | null = null
  onFrame: ((r: FrameReply) => void) | null = null
  skipped = 0

  constructor() {
    this.worker.onmessage = (e: MessageEvent<FrameReply | DecodeReply>) => {
      if (e.data.kind === 'frame') {
        this.busy = false
        this.onFrame?.(e.data)
      } else {
        this.decodeWaiter?.(e.data)
        this.decodeWaiter = null
      }
    }
  }

  reset() {
    this.skipped = 0
    this.busy = false
    this.post({ kind: 'reset' })
  }

  /** Returns false if the frame was skipped because the worker is busy. */
  sendFrame(t: number, image: ImageData): boolean {
    if (this.busy) {
      this.skipped++
      return false
    }
    this.busy = true
    const pixels = image.data.buffer as ArrayBuffer
    this.worker.postMessage(
      { kind: 'frame', id: this.nextId++, t, width: image.width, height: image.height, pixels } satisfies VisionRequest,
      [pixels],
    )
    return true
  }

  /** Resolves once the in-flight frame (if any) is done. */
  async idle(): Promise<void> {
    while (this.busy) await new Promise((r) => setTimeout(r, 10))
  }

  decode(scramble: string | null): Promise<DecodeReply> {
    return new Promise((resolve) => {
      this.decodeWaiter = resolve
      this.post({ kind: 'decode', scramble })
    })
  }

  dispose() {
    this.worker.terminate()
  }

  private post(m: VisionRequest) {
    this.worker.postMessage(m)
  }
}
