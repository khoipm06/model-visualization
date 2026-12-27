import { executeRunBatch } from './worker.ts'
import type { BatchRunParams, BatchRunResult, WorkerReplyMessage, WorkerRequestMessage } from './worker.ts'

export interface WorkerLike {
  postMessage(message: WorkerRequestMessage): void
  addEventListener(type: 'message', listener: (ev: MessageEvent<WorkerReplyMessage>) => void): void
  addEventListener(type: 'error', listener: (ev: ErrorEvent) => void): void
  terminate(): void
}

export interface ExecutionCallbacks {
  readonly onResult: (result: BatchRunResult, requestId: number) => void
  readonly onError: (message: string, requestId: number) => void
}

/**
 * Coordinates inference execution on a dedicated Web Worker with monotonic
 * request IDs so superseded in-flight work is cancelled/discarded cleanly.
 */
export class ExecutionClient {
  private worker: WorkerLike | null = null
  private latestRequestId = 0
  private inFlight = false
  private readonly callbacks: ExecutionCallbacks
  private readonly createWorker: () => WorkerLike | null

  constructor(callbacks: ExecutionCallbacks, customFactory?: () => WorkerLike | null) {
    this.callbacks = callbacks
    this.createWorker = customFactory ?? (() => {
      if (typeof Worker === 'undefined') return null
      try {
        return new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
      } catch {
        return null
      }
    })
  }

  private ensureWorker(): WorkerLike | null {
    if (!this.worker) {
      this.worker = this.createWorker()
      if (this.worker) {
        this.worker.addEventListener('message', (ev) => {
          const msg = ev.data
          if (!msg || msg.requestId !== this.latestRequestId) return // drop superseded reply
          this.inFlight = false
          if (msg.kind === 'result' && msg.result) {
            this.callbacks.onResult(msg.result, msg.requestId)
          } else if (msg.kind === 'error') {
            this.callbacks.onError(msg.message ?? 'Worker execution failed', msg.requestId)
          }
        })
        const worker = this.worker
        worker.addEventListener('error', (err) => {
          if (worker !== this.worker) return
          this.inFlight = false
          this.callbacks.onError(err.message || 'Worker runtime error', this.latestRequestId)
        })
      }
    }
    return this.worker
  }

  public dispatch(params: BatchRunParams): number {
    const requestId = ++this.latestRequestId
    // Terminate an active worker if a previous run is superseded so CPU work stops immediately.
    if (this.inFlight && this.worker) {
      this.worker.terminate()
      this.worker = null
      this.inFlight = false
    }
    const w = this.ensureWorker()
    if (w) {
      this.inFlight = true
      w.postMessage({ kind: 'runBatch', requestId, params })
      return requestId
    }
    // Fallback when Worker API is unavailable (e.g. Node.js unit tests)
    try {
      const result = executeRunBatch(params)
      if (requestId === this.latestRequestId) {
        this.callbacks.onResult(result, requestId)
      }
    } catch (err) {
      if (requestId === this.latestRequestId) {
        this.callbacks.onError(err instanceof Error ? err.message : String(err), requestId)
      }
    }
    return requestId
  }

  public dispose(): void {
    this.latestRequestId++
    if (this.worker) {
      this.worker.terminate()
      this.worker = null
    }
    this.inFlight = false
  }
}
