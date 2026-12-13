/*
 * ORCHESTRA desktop — API service layer
 *
 * Talks to the Orchestra backend (FastAPI) over HTTP (default :8001).
 * Supports health, models, router status, streaming chat completions (SSE) and metrics.
 * All network functions surface typed errors and support cancellation/timeout.
 */

export type Locale = 'en' | 'ru' | 'ja'

export const DEFAULT_BACKEND_URL = 'http://localhost:8001'
const STORAGE_URL_KEY = 'orchestra.backendUrl'
const STORAGE_KEY_KEY = 'orchestra.apiKey'

// --------------------------------------------------------------------------- //
// Shared types mirroring the Orchestra backend schema
// --------------------------------------------------------------------------- //

export interface HealthCheck {
  status: string
  checks: Record<string, unknown>
}

export interface BackendHealth {
  id: string
  engine: string
  backend_model?: string
  health: string
  availability: string
  weight?: number
  cost_per_1k_completion_tokens?: number | null
  labels?: Record<string, string>
}

export interface ModelSummary {
  id: string
  object: string
  created: number
  owned_by: string
  version: string | null
  engine: string | null
  capabilities: string[]
  max_context_tokens: number | null
  backends: BackendHealth[]
}

export interface ListModelsResponse {
  object: string
  data: ModelSummary[]
}

export interface CircuitSnapshot {
  state: 'closed' | 'open' | 'half_open'
  failures: number
  successes: number
  opened_at: number
}

export interface CircuitBreakers {
  [key: string]: CircuitSnapshot
}

export interface SchedulerSnapshot {
  queue_depth: number
  active: number
  max_queue_size: number
  global_concurrency: number
  per_user_concurrency: number
  per_backend_concurrency: number
  active_per_user: Record<string, number>
  active_per_backend: Record<string, number>
  total_admitted: number
  total_completed: number
  total_rejected: number
  total_cancelled: number
}

export interface RoutingDecisionSummary {
  request_id: string
  model_id: string
  version: string
  backend_id: string
  engine: string
  policy: string
  score: number
  explanation: string[]
  candidates_considered: string[]
  rejected: Array<Record<string, unknown>>
  ts: number
}

export interface BackendRuntimeStat {
  backend_id: string
  backend_model: string
  requests: number
  errors: number
  avg_latency_ms: number | null
  last_latency_ms: number | null
  prompt_tokens: number
  completion_tokens: number
  last_used_ts: number
}

export interface LatencyPoint {
  ts: number
  backend_id: string
  backend_model: string
  policy: string
  latency_ms: number
  prompt_tokens: number
  completion_tokens: number
  failover: boolean
}

export interface RouterStatusResponse {
  policy: string | null
  breakers: CircuitBreakers
  scheduler: SchedulerSnapshot
  recent_decisions: RoutingDecisionSummary[]
  backend_stats?: Record<string, BackendRuntimeStat>
  latency_history?: LatencyPoint[]
  simulated_failures?: string[]
}

export interface ChatCompletionResult {
  content: string
  model: string
  backendId: string
  backendModel: string
  policy: string
  latencyMs: number
  failover: boolean
  promptTokens: number
  completionTokens: number
}

export interface RegisterModelPayload {
  model_id: string
  engine: 'mock' | 'vllm' | 'sglang' | 'ollama'
  capabilities?: string[]
  max_context_tokens?: number
  availability?: 'available' | 'degraded' | 'unavailable' | 'unknown'
  backends: Array<{
    id: string
    engine: 'mock' | 'vllm' | 'sglang' | 'ollama'
    endpoint: string
    concurrency_limit?: number
    weight?: number
    health?: 'healthy' | 'degraded' | 'unhealthy' | 'unknown'
    availability?: 'available' | 'degraded' | 'unavailable' | 'unknown'
  }>
}

export interface DesktopHealthResponse {
  status: string
  mode: string
  backend_url: string
  detail?: string | null
}

export interface ChatMessage {
  role: 'system' | 'developer' | 'user' | 'assistant' | 'tool'
  content: string
}

export interface ChatRequest {
  model: string
  messages: ChatMessage[]
  stream?: boolean
  temperature?: number
  top_p?: number
  max_tokens?: number
}

export interface ChatChunk {
  id: string
  object: string
  created: number
  model: string
  choices: Array<{
    index: number
    delta: { role?: string; content?: string }
    finish_reason?: string | null
  }>
}

export interface StreamEvent {
  type: 'token' | 'done' | 'error'
  content?: string
  finishReason?: string | null
  error?: string
  model?: string
}

export interface MetricsSnapshot {
  raw: string
}

export interface ParsedMetrics {
  totalRequests: number
  totalErrors: number
  queueDepth: number
  inFlightByKey: Record<string, number>
  totalInFlight: number
  circuitsByKey: Record<string, CircuitSnapshot>
  cpuPercent: number | null
  memoryUsedBytes: number | null
  memoryTotalBytes: number | null
}

// --------------------------------------------------------------------------- //
// Prometheus text parser
// --------------------------------------------------------------------------- //

function parseLabels(raw: string): Record<string, string> {
  const labels: Record<string, string> = {}
  const re = /([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"/g
  let m: RegExpExecArray | null
  while ((m = re.exec(raw)) !== null) {
    labels[m[1]] = m[2].replace(/\\"/g, '"').replace(/\\\\/g, '\\')
  }
  return labels
}

export function parsePrometheusMetrics(raw: string): ParsedMetrics {
  let totalRequests = 0
  let totalErrors = 0
  let queueDepth = 0
  let totalInFlight = 0
  const inFlightByKey: Record<string, number> = {}
  const circuitsByKey: Record<string, CircuitSnapshot> = {}
  let cpuPercent: number | null = null
  let memoryUsedBytes: number | null = null
  let memoryTotalBytes: number | null = null

  const lineRe = /^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+0-9.eE]+)(?:\s+\d+)?$/
  for (const rawLine of raw.split('\n')) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const m = lineRe.exec(line)
    if (!m) continue
    const name = m[1]
    const labels = m[2] ? parseLabels(m[2]) : {}
    const val = Number(m[3])
    if (!Number.isFinite(val)) continue

    if (name === 'orchestra_requests_total') {
      totalRequests += val
      if (labels.status === 'error') totalErrors += val
    } else if (name === 'orchestra_queue_depth') {
      queueDepth += val
    } else if (name === 'orchestra_in_flight') {
      const key = `${labels.model ?? ''}:${labels.backend ?? ''}`
      inFlightByKey[key] = (inFlightByKey[key] ?? 0) + val
      totalInFlight += val
    } else if (name === 'orchestra_circuit_state') {
      const key = `${labels.model ?? ''}:${labels.backend ?? ''}`
      const state: CircuitSnapshot['state'] =
        val >= 1 ? 'open' : val >= 0.5 ? 'half_open' : 'closed'
      circuitsByKey[key] = { state, failures: 0, successes: 0, opened_at: 0 }
    } else if (name === 'orchestra_host_cpu_percent') {
      cpuPercent = val
    } else if (name === 'orchestra_host_memory_bytes') {
      if (labels.kind === 'used') memoryUsedBytes = val
      if (labels.kind === 'total') memoryTotalBytes = val
    }
  }

  return {
    totalRequests,
    totalErrors,
    queueDepth,
    inFlightByKey,
    totalInFlight,
    circuitsByKey,
    cpuPercent,
    memoryUsedBytes,
    memoryTotalBytes,
  }
}

// --------------------------------------------------------------------------- //
// Errors
// --------------------------------------------------------------------------- //

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public body?: unknown,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

export class TimeoutError extends Error {
  constructor(message = 'Request timed out') {
    super(message)
    this.name = 'TimeoutError'
  }
}

// --------------------------------------------------------------------------- //
// Storage helpers
// --------------------------------------------------------------------------- //

function readStorage(key: string): string | null {
  try {
    return typeof localStorage !== 'undefined' ? localStorage.getItem(key) : null
  } catch {
    return null
  }
}

function writeStorage(key: string, value: string): void {
  try {
    if (typeof localStorage !== 'undefined') {
      if (value) localStorage.setItem(key, value)
      else localStorage.removeItem(key)
    }
  } catch {
    // Ignore storage errors in restricted WebViews
  }
}

// --------------------------------------------------------------------------- //
// Client
// --------------------------------------------------------------------------- //

export class OrchestraApi {
  private baseUrl: string
  private apiKey: string

  constructor(baseUrl?: string) {
    const stored = readStorage(STORAGE_URL_KEY)
    this.baseUrl = (baseUrl || stored || DEFAULT_BACKEND_URL).replace(/\/$/, '')
    this.apiKey = readStorage(STORAGE_KEY_KEY) ?? ''
  }

  setBaseUrl(url: string) {
    const clean = (url.trim() || DEFAULT_BACKEND_URL).replace(/\/$/, '')
    this.baseUrl = clean
    writeStorage(STORAGE_URL_KEY, clean)
  }

  getBaseUrl() {
    return this.baseUrl
  }

  setApiKey(key: string) {
    this.apiKey = key.trim()
    writeStorage(STORAGE_KEY_KEY, this.apiKey)
  }

  getApiKey() {
    return this.apiKey
  }

  private authHeaders(): Record<string, string> {
    return this.apiKey ? { Authorization: `Bearer ${this.apiKey}` } : {}
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const controller = new AbortController()
    const timeoutId = setTimeout(() => controller.abort(), 15_000)

    try {
      const res = await fetch(`${this.baseUrl}${path}`, {
        ...init,
        signal: controller.signal,
        headers: {
          Accept: 'application/json',
          'Content-Type': 'application/json',
          ...this.authHeaders(),
          ...init.headers,
        },
      })

      if (!res.ok) {
        let detail: unknown
        try {
          detail = await res.json()
        } catch {
          detail = await res.text()
        }
        const errMsg =
          detail && typeof detail === 'object' && 'error' in detail
            ? String((detail as { error?: { message?: unknown } }).error?.message ?? `HTTP ${res.status}`)
            : detail && typeof detail === 'object' && 'message' in detail
              ? String((detail as { message: unknown }).message)
              : `HTTP ${res.status}`
        throw new ApiError(errMsg, res.status, detail)
      }

      const ct = res.headers.get('content-type') || ''
      if (ct.includes('application/json')) {
        return (await res.json()) as T
      }
      return (await res.text()) as unknown as T
    } catch (e) {
      if (e instanceof ApiError) throw e
      if (e instanceof DOMException && e.name === 'AbortError') {
        throw new TimeoutError()
      }
      throw new ApiError(e instanceof Error ? e.message : String(e ?? 'Request failed'), 0)
    } finally {
      clearTimeout(timeoutId)
    }
  }

  // ---- health -------------------------------------------------------------- //

  async getHealthLive(): Promise<{ status: string }> {
    return this.request<{ status: string }>('/health/live')
  }

  async getHealthReady(): Promise<HealthCheck> {
    return this.request<HealthCheck>('/health/ready')
  }

  // ---- models & router ----------------------------------------------------- //

  async getModels(): Promise<ListModelsResponse> {
    return this.request<ListModelsResponse>('/v1/models')
  }

  async getRouterStatus(): Promise<RouterStatusResponse> {
    return this.request<RouterStatusResponse>('/v1/router/status')
  }

  async setRouterPolicy(policy: string): Promise<{ policy: string }> {
    return this.request<{ policy: string }>('/v1/router/policy', {
      method: 'PUT',
      body: JSON.stringify({ policy }),
    })
  }

  async registerModel(payload: RegisterModelPayload): Promise<{ id: string; backends: string[] }> {
    return this.request<{ id: string; backends: string[] }>('/v1/models', {
      method: 'POST',
      body: JSON.stringify(payload),
    })
  }

  async deleteModel(modelId: string): Promise<{ deleted: string }> {
    return this.request<{ deleted: string }>(`/v1/models/${encodeURIComponent(modelId)}`, {
      method: 'DELETE',
    })
  }

  async probeHealth(): Promise<{ status: string }> {
    return this.request<{ status: string }>('/v1/health/probe', {
      method: 'POST',
    })
  }

  async simulateBackendFailure(
    modelId: string,
    backendId: string,
    failed: boolean,
  ): Promise<{ key: string; failed: boolean; health: string; breaker: CircuitSnapshot }> {
    return this.request<{ key: string; failed: boolean; health: string; breaker: CircuitSnapshot }>(
      `/v1/backends/${encodeURIComponent(modelId)}/${encodeURIComponent(backendId)}/simulate-failure`,
      {
        method: 'POST',
        body: JSON.stringify({ failed, trip_breaker: true }),
      },
    )
  }

  async chatCompletion(request: ChatRequest, signal?: AbortSignal): Promise<ChatCompletionResult> {
    const controller = new AbortController()
    const combined = abortSignal(signal, controller)
    const timeoutId = setTimeout(() => controller.abort(), 120_000)
    const t0 = performance.now()
    try {
      const res = await fetch(`${this.baseUrl}/v1/chat/completions`, {
        method: 'POST',
        body: JSON.stringify({ ...request, stream: false }),
        signal: combined,
        headers: {
          Accept: 'application/json',
          'Content-Type': 'application/json',
          ...this.authHeaders(),
        },
      })
      if (!res.ok) {
        let detail: unknown
        try {
          detail = await res.json()
        } catch {
          detail = await res.text()
        }
        const errMsg =
          detail && typeof detail === 'object' && 'error' in detail
            ? String((detail as { error?: { message?: unknown } }).error?.message ?? `HTTP ${res.status}`)
            : `HTTP ${res.status}`
        throw new ApiError(errMsg, res.status, detail)
      }
      const data = (await res.json()) as {
        model?: string
        choices?: Array<{ message?: { content?: string } }>
        usage?: { prompt_tokens?: number; completion_tokens?: number }
      }
      const headerLatency = Number(res.headers.get('X-Orchestra-Latency-Ms') ?? '')
      const latencyMs = Number.isFinite(headerLatency) && headerLatency > 0
        ? headerLatency
        : Math.round(performance.now() - t0)
      return {
        content: data.choices?.[0]?.message?.content ?? '',
        model: data.model ?? request.model,
        backendId: res.headers.get('X-Orchestra-Backend') ?? 'unknown',
        backendModel: res.headers.get('X-Orchestra-Backend-Model') ?? '',
        policy: res.headers.get('X-Orchestra-Policy') ?? 'unknown',
        latencyMs,
        failover: res.headers.get('X-Orchestra-Failover') === 'true',
        promptTokens: data.usage?.prompt_tokens ?? 0,
        completionTokens: data.usage?.completion_tokens ?? 0,
      }
    } catch (e) {
      if (e instanceof ApiError) throw e
      if (e instanceof DOMException && e.name === 'AbortError') {
        throw new TimeoutError('Inference request timed out')
      }
      throw new ApiError(e instanceof Error ? e.message : String(e ?? 'Request failed'), 0)
    } finally {
      clearTimeout(timeoutId)
    }
  }

  // ---- streaming chat ------------------------------------------------------ //

  /**
   * Stream a chat completion. Yields parsed SSE events. The caller can break
   * the loop to cancel (client disconnect).
   */
  async *streamChat(
    request: ChatRequest,
    signal?: AbortSignal,
  ): AsyncGenerator<StreamEvent, void, unknown> {
    const body = { ...request, stream: true }
    const controller = new AbortController()
    const combined = abortSignal(signal, controller)

    let overallTimer: ReturnType<typeof setTimeout> | null = null
    const streamTimeoutMs = 120_000

    try {
      const res = await fetch(`${this.baseUrl}/v1/chat/completions`, {
        method: 'POST',
        body: JSON.stringify(body),
        signal: combined,
        headers: {
          Accept: 'text/event-stream',
          'Content-Type': 'application/json',
          'Cache-Control': 'no-cache',
          ...this.authHeaders(),
        },
      })

      if (!res.ok || !res.body) {
        let detail: unknown
        try {
          detail = await res.json()
        } catch {
          detail = await res.text()
        }
        const errMsg =
          detail && typeof detail === 'object' && 'error' in detail
            ? String((detail as { error?: { message?: unknown } }).error?.message ?? `HTTP ${res.status}`)
            : detail && typeof detail === 'object' && 'message' in detail
              ? String((detail as { message: unknown }).message)
              : `HTTP ${res.status}`
        throw new ApiError(errMsg, res.status, detail)
      }

      const resetDeadline = () => {
        if (overallTimer) clearTimeout(overallTimer)
        overallTimer = setTimeout(() => {
          controller.abort()
        }, streamTimeoutMs)
      }
      resetDeadline()

      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      try {
        while (true) {
          const { done, value } = await reader.read()
          if (done) break

          buffer += decoder.decode(value, { stream: true })
          const lines = buffer.split('\n\n')
          buffer = lines.pop() ?? ''

          for (const line of lines) {
            const trimmed = line.trim()
            if (!trimmed || !trimmed.startsWith('data:')) continue
            const payload = trimmed.slice(5).trim()
            if (payload === '[DONE]') {
              yield { type: 'done' }
              return
            }
            try {
              const parsed = JSON.parse(payload) as
                | ChatChunk
                | { error?: { message?: string; code?: string } | string }
              if ('error' in parsed && parsed.error) {
                const msg =
                  typeof parsed.error === 'string'
                    ? parsed.error
                    : parsed.error.message || parsed.error.code || 'Stream error'
                yield { type: 'error', error: msg }
                return
              }
              const chunk = parsed as ChatChunk
              const content = chunk.choices?.[0]?.delta?.content ?? null
              if (content) {
                resetDeadline()
                yield { type: 'token', content, model: chunk.model }
              }
              if (chunk.choices?.[0]?.finish_reason) {
                yield {
                  type: 'done',
                  finishReason: chunk.choices[0].finish_reason,
                  model: chunk.model,
                }
                return
              }
            } catch {
              // Ignore malformed SSE lines; keep streaming.
            }
          }
        }
      } finally {
        reader.releaseLock()
        if (overallTimer) clearTimeout(overallTimer)
      }

      yield { type: 'done' }
    } catch (e) {
      if (e instanceof ApiError) {
        yield { type: 'error', error: e.message }
      } else if (e instanceof DOMException && e.name === 'AbortError') {
        yield { type: 'error', error: 'The stream was cancelled or timed out.' }
      } else {
        yield { type: 'error', error: e instanceof Error ? e.message : String(e ?? 'Stream failed') }
      }
    }
  }

  // ---- metrics ------------------------------------------------------------- //

  async getMetrics(): Promise<MetricsSnapshot> {
    const text = await this.request<string>('/metrics', {
      headers: { Accept: 'text/plain' },
    })
    return { raw: text }
  }
}

// --------------------------------------------------------------------------- //
// Tauri native command helper
// --------------------------------------------------------------------------- //

export async function invokeDesktopHealth(
  backendUrl?: string,
): Promise<DesktopHealthResponse | null> {
  if (typeof window === 'undefined' || !('__TAURI_INTERNALS__' in window)) {
    return null
  }
  try {
    const { invoke } = await import('@tauri-apps/api/core')
    return await invoke<DesktopHealthResponse>('health', {
      backendUrl: backendUrl ?? api.getBaseUrl(),
    })
  } catch {
    return null
  }
}

// --------------------------------------------------------------------------- //
// Helpers
// --------------------------------------------------------------------------- //

function abortSignal(signal: AbortSignal | undefined, controller: AbortController): AbortSignal {
  if (!signal) return controller.signal
  if (typeof AbortSignal.any === 'function') {
    return AbortSignal.any([signal, controller.signal])
  }
  if (signal.aborted) controller.abort()
  else signal.addEventListener('abort', () => controller.abort(), { once: true })
  return controller.signal
}

// --------------------------------------------------------------------------- //
// Shared singleton
// --------------------------------------------------------------------------- //

export const api = new OrchestraApi()
