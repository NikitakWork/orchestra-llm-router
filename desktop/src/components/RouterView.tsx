/*
 * ORCHESTRA — Control-plane views (Router, Backends, Streaming Chat, Settings)
 *
 * Connected directly to the FastAPI Orchestra backend via src/services/api.ts.
 */

import React from 'react'
import { useTranslation } from 'react-i18next'
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  GitBranch,
  MessageSquare,
  Plus,
  RefreshCw,
  Send,
  Server,
  Settings as SettingsIcon,
  Square,
  Trash2,
} from 'lucide-react'
import {
  api,
  invokeDesktopHealth,
  parsePrometheusMetrics,
  type CircuitSnapshot,
  type DesktopHealthResponse,
  type ModelSummary,
  type RouterStatusResponse,
} from '../services/api'

interface ChatEntry {
  role: 'user' | 'assistant' | 'error'
  text: string
  model?: string
  ttftMs?: number
  durationMs?: number
}

function circuitBadgeClass(state: string) {
  switch (state) {
    case 'closed':
      return 'orch-badge orch-badge--closed'
    case 'open':
      return 'orch-badge orch-badge--open'
    case 'half_open':
      return 'orch-badge orch-badge--half'
    default:
      return 'orch-badge orch-badge--unknown'
  }
}

function healthBadgeClass(health: string) {
  switch (health) {
    case 'healthy':
      return 'orch-badge orch-badge--healthy'
    case 'degraded':
      return 'orch-badge orch-badge--half'
    case 'unhealthy':
      return 'orch-badge orch-badge--unhealthy'
    default:
      return 'orch-badge orch-badge--unknown'
  }
}

export function RouterView({ section }: { section: string }) {
  const { t } = useTranslation()

  // Shared live backend state
  const [models, setModels] = React.useState<ModelSummary[]>([])
  const [routerStatus, setRouterStatus] = React.useState<RouterStatusResponse | null>(null)
  const [inFlightByKey, setInFlightByKey] = React.useState<Record<string, number>>({})
  const [circuitsByKey, setCircuitsByKey] = React.useState<Record<string, CircuitSnapshot>>({})
  const [loading, setLoading] = React.useState(false)
  const [loadError, setLoadError] = React.useState<string | null>(null)
  const [actionError, setActionError] = React.useState<string | null>(null)
  const [probing, setProbing] = React.useState(false)
  const [showAddForm, setShowAddForm] = React.useState(false)
  const [newModelId, setNewModelId] = React.useState('')
  const [newBackendId, setNewBackendId] = React.useState('')
  const [newEngine, setNewEngine] = React.useState<'mock' | 'vllm' | 'sglang' | 'ollama'>('ollama')
  const [newEndpoint, setNewEndpoint] = React.useState('http://127.0.0.1:11434')
  const [newConcurrency, setNewConcurrency] = React.useState(8)
  const [newWeight, setNewWeight] = React.useState(1.0)
  const [savingBackend, setSavingBackend] = React.useState(false)

  // Chat state
  const [selectedModel, setSelectedModel] = React.useState<string>('orchestra-local')
  const [temperature, setTemperature] = React.useState<number>(0.7)
  const [maxTokens, setMaxTokens] = React.useState<number>(256)
  const [chat, setChat] = React.useState<ChatEntry[]>([])
  const [input, setInput] = React.useState('')
  const [streaming, setStreaming] = React.useState(false)
  const abortRef = React.useRef<AbortController | null>(null)

  // Settings state
  const [backendUrl, setBackendUrl] = React.useState<string>(() => api.getBaseUrl())
  const [apiKey, setApiKey] = React.useState<string>(() => api.getApiKey())
  const [settingsStatus, setSettingsStatus] = React.useState<string | null>(null)
  const [desktopProbe, setDesktopProbe] = React.useState<DesktopHealthResponse | null>(null)
  const [testingConn, setTestingConn] = React.useState(false)

  const refreshControlPlane = React.useCallback(async () => {
    setLoading(true)
    try {
      const [modelsRes, statusRes, metricsRes] = await Promise.all([
        api.getModels(),
        api.getRouterStatus().catch(() => null),
        api.getMetrics().catch(() => null),
      ])
      setModels(modelsRes.data)
      if (modelsRes.data.length > 0) {
        setSelectedModel((prev) =>
          modelsRes.data.some((m) => m.id === prev) ? prev : modelsRes.data[0].id,
        )
      }
      setRouterStatus(statusRes)
      const parsed = metricsRes ? parsePrometheusMetrics(metricsRes.raw) : null
      if (statusRes) {
        setCircuitsByKey(statusRes.breakers)
        setInFlightByKey(statusRes.scheduler.active_per_backend)
      } else if (parsed) {
        setCircuitsByKey(parsed.circuitsByKey)
        setInFlightByKey(parsed.inFlightByKey)
      }
      setLoadError(null)
    } catch (e: unknown) {
      setLoadError(e instanceof Error ? e.message : t('errors.connectionFailed'))
    } finally {
      setLoading(false)
    }
  }, [t])

  React.useEffect(() => {
    if (section === 'router' || section === 'backends' || section === 'chat') {
      void refreshControlPlane()
    }
  }, [section, refreshControlPlane])

  React.useEffect(() => {
    return () => {
      abortRef.current?.abort()
    }
  }, [])

  const flattenedBackends = React.useMemo(() => {
    const out: Array<{
      key: string
      modelId: string
      capabilities: string[]
      maxContext: number | null
      id: string
      engine: string
      health: string
      availability: string
    }> = []
    for (const m of models) {
      for (const b of m.backends) {
        out.push({
          key: `${m.id}:${b.id}`,
          modelId: m.id,
          capabilities: m.capabilities,
          maxContext: m.max_context_tokens,
          id: b.id,
          engine: b.engine,
          health: b.health,
          availability: b.availability,
        })
      }
    }
    return out
  }, [models])

  const sendMessage = async () => {
    const prompt = input.trim()
    if (!prompt || streaming) return
    const targetModel = selectedModel || models[0]?.id || 'mock-model'

    const history = chat
      .filter((m): m is ChatEntry & { role: 'user' | 'assistant' } => m.role !== 'error')
      .map((m) => ({ role: m.role, content: m.text }))

    setChat((prev) => [
      ...prev,
      { role: 'user', text: prompt },
      { role: 'assistant', text: '', model: targetModel },
    ])
    setInput('')
    setStreaming(true)

    const controller = new AbortController()
    abortRef.current = controller
    const startedAt = performance.now()
    let ttftMs: number | undefined

    try {
      for await (const ev of api.streamChat(
        {
          model: targetModel,
          messages: [...history, { role: 'user', content: prompt }],
          stream: true,
          temperature,
          max_tokens: maxTokens,
        },
        controller.signal,
      )) {
        if (ev.type === 'token' && ev.content) {
          if (ttftMs === undefined) {
            ttftMs = Math.round(performance.now() - startedAt)
          }
          setChat((prev) => {
            const next = [...prev]
            const last = next[next.length - 1]
            if (last && last.role === 'assistant') {
              next[next.length - 1] = {
                ...last,
                text: last.text + ev.content,
                model: ev.model ?? last.model,
                ttftMs,
              }
            }
            return next
          })
        } else if (ev.type === 'error') {
          setChat((prev) => {
            const next = [...prev]
            const last = next[next.length - 1]
            if (last && last.role === 'assistant' && !last.text) {
              next.pop()
            }
            next.push({ role: 'error', text: ev.error || t('chat.error') })
            return next
          })
          break
        } else if (ev.type === 'done') {
          const durationMs = Math.round(performance.now() - startedAt)
          setChat((prev) => {
            const next = [...prev]
            const last = next[next.length - 1]
            if (last && last.role === 'assistant') {
              next[next.length - 1] = {
                ...last,
                model: ev.model ?? last.model,
                ttftMs,
                durationMs,
              }
            }
            return next
          })
        }
      }
    } finally {
      abortRef.current = null
      setStreaming(false)
    }
  }

  const stopStream = () => {
    abortRef.current?.abort()
  }

  const handlePolicyChange = async (policy: string) => {
    setActionError(null)
    try {
      await api.setRouterPolicy(policy)
      await refreshControlPlane()
    } catch (e: unknown) {
      setActionError(e instanceof Error ? e.message : String(e))
    }
  }

  const handleProbeHealth = async () => {
    setActionError(null)
    setProbing(true)
    try {
      await api.probeHealth()
      await refreshControlPlane()
    } catch (e: unknown) {
      setActionError(e instanceof Error ? e.message : String(e))
    } finally {
      setProbing(false)
    }
  }

  const handleAddBackend = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!newModelId.trim() || !newBackendId.trim() || !newEndpoint.trim()) return
    setActionError(null)
    setSavingBackend(true)
    try {
      await api.registerModel({
        model_id: newModelId.trim(),
        engine: newEngine,
        capabilities: ['streaming'],
        availability: newEngine === 'mock' ? 'available' : 'unknown',
        backends: [
          {
            id: newBackendId.trim(),
            engine: newEngine,
            endpoint: newEndpoint.trim(),
            concurrency_limit: Number(newConcurrency) || 8,
            weight: Number(newWeight) || 1.0,
            health: newEngine === 'mock' ? 'healthy' : 'unknown',
            availability: newEngine === 'mock' ? 'available' : 'unknown',
          },
        ],
      })
      setNewModelId('')
      setNewBackendId('')
      setShowAddForm(false)
      await refreshControlPlane()
    } catch (err: unknown) {
      setActionError(err instanceof Error ? err.message : String(err))
    } finally {
      setSavingBackend(false)
    }
  }

  const handleDeleteModel = async (modelId: string) => {
    setActionError(null)
    try {
      await api.deleteModel(modelId)
      await refreshControlPlane()
    } catch (e: unknown) {
      setActionError(e instanceof Error ? e.message : String(e))
    }
  }

  const applySettings = async () => {
    api.setBaseUrl(backendUrl)
    api.setApiKey(apiKey)
    setTestingConn(true)
    setSettingsStatus(null)
    try {
      const [live, ready, native] = await Promise.all([
        api.getHealthLive(),
        api.getHealthReady().catch(() => null),
        invokeDesktopHealth(api.getBaseUrl()),
      ])
      setDesktopProbe(native)
      setSettingsStatus(
        `${t('common.connected')}: ${api.getBaseUrl()} (live=${live.status}, ready=${ready?.status ?? 'unknown'})`,
      )
    } catch (e: unknown) {
      const native = await invokeDesktopHealth(api.getBaseUrl())
      setDesktopProbe(native)
      setSettingsStatus(
        `${t('errors.connectionFailed')}: ${e instanceof Error ? e.message : String(e)}`,
      )
    } finally {
      setTestingConn(false)
    }
  }

  // ------------------------------------------------------------------------- //
  // Chat section
  // ------------------------------------------------------------------------- //
  if (section === 'chat') {
    return (
      <div className="flex flex-col gap-4 h-[calc(100vh-8rem)]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <MessageSquare className="w-5 h-5 text-industrial-ink" />
            <div>
              <h2 className="text-lg font-bold text-industrial-ink">{t('chat.title')}</h2>
              <p className="text-xs text-industrial-ink-muted">{t('chat.subtitle')}</p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="orch-input px-2 py-1.5 text-xs font-mono"
              aria-label={t('chat.model')}
            >
              <option value="auto">auto</option>
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.id}
                </option>
              ))}
            </select>
            <label className="flex items-center gap-1 text-[11px] font-mono text-industrial-ink-muted">
              <span>{t('chat.temperature')}</span>
              <input
                type="number"
                min={0}
                max={2}
                step={0.1}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="orch-input w-16 px-1.5 py-1 text-xs font-mono"
              />
            </label>
            <label className="flex items-center gap-1 text-[11px] font-mono text-industrial-ink-muted">
              <span>{t('chat.maxTokens')}</span>
              <input
                type="number"
                min={1}
                max={8192}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="orch-input w-20 px-1.5 py-1 text-xs font-mono"
              />
            </label>
            <button
              onClick={() => setChat([])}
              disabled={streaming || chat.length === 0}
              className="orch-btn-ghost px-2.5 py-1.5 text-xs flex items-center gap-1 disabled:opacity-40"
            >
              <Trash2 className="w-3.5 h-3.5" /> {t('chat.clear')}
            </button>
          </div>
        </div>

        {loadError && (
          <div className="orch-panel p-3 border-industrial-err text-industrial-err text-xs flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>
              {t('errors.connectionFailed')}: {loadError}
            </span>
          </div>
        )}

        <div className="flex-1 overflow-y-auto orch-panel p-4 space-y-3 orch-scrollbar">
          {chat.length === 0 && (
            <div className="text-industrial-ink-muted text-sm">{t('chat.noResponse')}</div>
          )}
          {chat.map((m, i) => (
            <div
              key={i}
              className={`p-3 border ${
                m.role === 'error'
                  ? 'border-industrial-err bg-industrial-bg text-industrial-err'
                  : m.role === 'user'
                    ? 'border-industrial-border bg-industrial-bg'
                    : 'border-industrial-border bg-industrial-elevated'
              }`}
            >
              <div className="flex items-center justify-between text-[10px] font-mono text-industrial-ink-muted mb-1">
                <span>
                  {m.role === 'user'
                    ? t('chat.user')
                    : m.role === 'error'
                      ? t('common.error')
                      : `${t('chat.assistant')}${m.model ? ` · ${m.model}` : ''}`}
                </span>
                {(m.ttftMs !== undefined || m.durationMs !== undefined) && (
                  <span>
                    {m.ttftMs !== undefined ? `${t('chat.ttft')} ${m.ttftMs}${t('chat.duration')}` : ''}
                    {m.durationMs !== undefined ? ` · ${m.durationMs}${t('chat.duration')}` : ''}
                  </span>
                )}
              </div>
              <div className="text-sm whitespace-pre-wrap break-words text-industrial-ink">
                {m.text || (streaming && m.role === 'assistant' ? t('chat.streaming') : '')}
              </div>
            </div>
          ))}
        </div>

        <div className="flex gap-2">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                void sendMessage()
              }
            }}
            placeholder={t('chat.messagePlaceholder')}
            className="orch-input flex-1 px-3 py-2 text-sm"
          />
          {streaming ? (
            <button
              onClick={stopStream}
              className="orch-btn-ghost px-4 py-2 text-sm flex items-center gap-2"
            >
              <Square className="w-4 h-4" /> {t('chat.stop')}
            </button>
          ) : (
            <button
              onClick={() => {
                void sendMessage()
              }}
              disabled={!input.trim()}
              className="orch-btn-accent px-4 py-2 text-sm flex items-center gap-2 disabled:opacity-50"
            >
              <Send className="w-4 h-4" /> {t('chat.send')}
            </button>
          )}
        </div>
      </div>
    )
  }

  // ------------------------------------------------------------------------- //
  // Backends section
  // ------------------------------------------------------------------------- //
  if (section === 'backends') {
    return (
      <div className="space-y-6">
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-2">
            <Server className="w-5 h-5 text-industrial-ink" />
            <div>
              <h2 className="text-lg font-bold text-industrial-ink">{t('backends.title')}</h2>
              <p className="text-xs text-industrial-ink-muted">{t('backends.subtitle')}</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => {
                setActionError(null)
                setShowAddForm((v) => !v)
              }}
              className="orch-btn-accent px-3 py-2 text-xs flex items-center gap-1.5"
            >
              <Plus className="w-4 h-4" />
              {t('backends.addBackend')}
            </button>
            <button
              onClick={() => {
                void handleProbeHealth()
              }}
              disabled={loading || probing}
              className="orch-btn-ghost px-3 py-2 text-xs flex items-center gap-2"
            >
              <RefreshCw className={`w-4 h-4 ${loading || probing ? 'animate-spin' : ''}`} />
              {t('backends.healthCheck')}
            </button>
          </div>
        </div>

        {(loadError || actionError) && (
          <div className="orch-panel p-4 border-industrial-err text-industrial-err text-xs flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{actionError || loadError}</span>
          </div>
        )}

        {showAddForm && (
          <form onSubmit={(e) => void handleAddBackend(e)} className="orch-panel p-4 space-y-3">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <div>
                <label className="block text-[10px] font-bold uppercase text-industrial-ink-muted mb-1">
                  {t('backends.model')}
                </label>
                <input
                  required
                  value={newModelId}
                  onChange={(e) => setNewModelId(e.target.value)}
                  placeholder="custom-model"
                  className="orch-input w-full px-2.5 py-1.5 text-xs font-mono"
                />
              </div>
              <div>
                <label className="block text-[10px] font-bold uppercase text-industrial-ink-muted mb-1">
                  {t('router.columnBackend')}
                </label>
                <input
                  required
                  value={newBackendId}
                  onChange={(e) => setNewBackendId(e.target.value)}
                  placeholder="backend-1"
                  className="orch-input w-full px-2.5 py-1.5 text-xs font-mono"
                />
              </div>
              <div>
                <label className="block text-[10px] font-bold uppercase text-industrial-ink-muted mb-1">
                  {t('backends.engine')}
                </label>
                <select
                  value={newEngine}
                  onChange={(e) => {
                    const eng = e.target.value as 'mock' | 'vllm' | 'sglang' | 'ollama'
                    setNewEngine(eng)
                    if (eng === 'mock') setNewEndpoint('mock://local')
                    else if (newEndpoint === 'mock://local') setNewEndpoint('https://')
                  }}
                  className="orch-input w-full px-2.5 py-1.5 text-xs font-mono"
                >
                  <option value="mock">mock</option>
                  <option value="vllm">vllm</option>
                  <option value="sglang">sglang</option>
                  <option value="ollama">ollama</option>
                </select>
              </div>
              <div>
                <label className="block text-[10px] font-bold uppercase text-industrial-ink-muted mb-1">
                  {t('backends.endpoint')}
                </label>
                <input
                  required
                  value={newEndpoint}
                  onChange={(e) => setNewEndpoint(e.target.value)}
                  placeholder={t('backends.endpointPlaceholder')}
                  className="orch-input w-full px-2.5 py-1.5 text-xs font-mono"
                />
              </div>
              <div>
                <label className="block text-[10px] font-bold uppercase text-industrial-ink-muted mb-1">
                  {t('backends.concurrencyLimit')}
                </label>
                <input
                  type="number"
                  min={1}
                  value={newConcurrency}
                  onChange={(e) => setNewConcurrency(Number(e.target.value))}
                  className="orch-input w-full px-2.5 py-1.5 text-xs font-mono"
                />
              </div>
              <div>
                <label className="block text-[10px] font-bold uppercase text-industrial-ink-muted mb-1">
                  {t('backends.weight')}
                </label>
                <input
                  type="number"
                  min={0}
                  step={0.1}
                  value={newWeight}
                  onChange={(e) => setNewWeight(Number(e.target.value))}
                  className="orch-input w-full px-2.5 py-1.5 text-xs font-mono"
                />
              </div>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="submit"
                disabled={savingBackend}
                className="orch-btn-accent px-3 py-1.5 text-xs disabled:opacity-50"
              >
                {t('backends.save')}
              </button>
              <button
                type="button"
                onClick={() => setShowAddForm(false)}
                className="orch-btn-ghost px-3 py-1.5 text-xs"
              >
                {t('backends.cancel')}
              </button>
            </div>
          </form>
        )}

        <div className="orch-panel p-4 overflow-x-auto">
          <table>
            <thead>
              <tr>
                <th>{t('backends.model')}</th>
                <th>{t('router.columnBackend')}</th>
                <th>{t('backends.engine')}</th>
                <th>{t('router.health')}</th>
                <th>{t('router.availability')}</th>
                <th>{t('router.circuit')}</th>
                <th>{t('router.inflight')}</th>
                <th>{t('backends.delete')}</th>
              </tr>
            </thead>
            <tbody>
              {flattenedBackends.map((b) => {
                const circuit = circuitsByKey[b.key]?.state ?? 'closed'
                const inflight = inFlightByKey[b.key] ?? 0
                return (
                  <tr key={b.key}>
                    <td className="font-mono text-xs">
                      <div>{b.modelId}</div>
                      <div className="text-[10px] text-industrial-ink-muted">
                        ctx={b.maxContext ?? '—'} · {b.capabilities.join(', ') || '—'}
                      </div>
                    </td>
                    <td className="font-mono text-xs">{b.id}</td>
                    <td className="font-mono text-xs">{b.engine}</td>
                    <td>
                      <span className={healthBadgeClass(b.health)}>{b.health}</span>
                    </td>
                    <td className="font-mono text-xs">{b.availability}</td>
                    <td>
                      <span className={circuitBadgeClass(circuit)}>{circuit}</span>
                    </td>
                    <td className="font-mono text-xs">{inflight}</td>
                    <td>
                      <button
                        onClick={() => {
                          void handleDeleteModel(b.modelId)
                        }}
                        className="orch-btn-ghost px-2 py-1 text-[11px] flex items-center gap-1"
                        title={t('backends.delete')}
                      >
                        <Trash2 className="w-3 h-3" />
                        {t('backends.delete')}
                      </button>
                    </td>
                  </tr>
                )
              })}
              {flattenedBackends.length === 0 && (
                <tr>
                  <td colSpan={8} className="text-center text-industrial-ink-muted text-xs py-6">
                    {t('backends.noBackends')}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    )
  }

  // ------------------------------------------------------------------------- //
  // Settings section
  // ------------------------------------------------------------------------- //
  if (section === 'settings') {
    return (
      <div className="space-y-6 max-w-2xl">
        <div className="flex items-center gap-2">
          <SettingsIcon className="w-5 h-5 text-industrial-ink" />
          <h2 className="text-lg font-bold text-industrial-ink">{t('settings.title')}</h2>
        </div>

        <div className="orch-panel p-5 space-y-4">
          <div>
            <label className="block text-xs font-bold uppercase tracking-wider text-industrial-ink-muted mb-1">
              {t('settings.backendUrl')}
            </label>
            <input
              type="url"
              value={backendUrl}
              onChange={(e) => setBackendUrl(e.target.value)}
              placeholder={t('settings.backendUrlPlaceholder')}
              className="orch-input w-full px-3 py-2 text-sm font-mono"
            />
          </div>

          <div>
            <label className="block text-xs font-bold uppercase tracking-wider text-industrial-ink-muted mb-1">
              API Key (Bearer)
            </label>
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="ORCHESTRA_API_KEYS (optional)"
              className="orch-input w-full px-3 py-2 text-sm font-mono"
            />
          </div>

          <div className="flex items-center gap-3">
            <button
              onClick={() => {
                void applySettings()
              }}
              disabled={testingConn}
              className="orch-btn-accent px-4 py-2 text-xs font-semibold flex items-center gap-2 disabled:opacity-50"
            >
              <CheckCircle2 className="w-4 h-4" /> {t('settings.apply')}
            </button>
          </div>

          {settingsStatus && (
            <div className="border border-industrial-border bg-industrial-bg p-3 text-xs font-mono text-industrial-ink">
              {settingsStatus}
            </div>
          )}

          {desktopProbe && (
            <div className="border border-industrial-border bg-industrial-elevated p-3 text-xs font-mono text-industrial-ink-muted">
              Tauri native probe: status={desktopProbe.status}, mode={desktopProbe.mode}, url=
              {desktopProbe.backend_url}
              {desktopProbe.detail ? ` (${desktopProbe.detail})` : ''}
            </div>
          )}
        </div>
      </div>
    )
  }

  // ------------------------------------------------------------------------- //
  // Router section (default)
  // ------------------------------------------------------------------------- //
  const healthyCount = flattenedBackends.filter((b) => b.health === 'healthy').length
  const openCount = Object.values(circuitsByKey).filter((c) => c.state === 'open').length
  const decisions = routerStatus?.recent_decisions ?? []

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          <GitBranch className="w-5 h-5 text-industrial-ink" />
          <div>
            <h2 className="text-lg font-bold text-industrial-ink">{t('router.title')}</h2>
            <div className="flex items-center gap-2 text-xs text-industrial-ink-muted mt-0.5">
              <span>{t('router.policy')}:</span>
              <select
                value={routerStatus?.policy ?? 'health_load'}
                onChange={(e) => {
                  void handlePolicyChange(e.target.value)
                }}
                aria-label={t('router.policy')}
                className="orch-input px-2 py-0.5 text-xs font-mono"
              >
                <option value="health_load">{t('router.policies.health_load')}</option>
                <option value="load">{t('router.policies.load')}</option>
                <option value="latency">{t('router.policies.latency')}</option>
                <option value="cost">{t('router.policies.cost')}</option>
                <option value="capability">{t('router.policies.capability')}</option>
                <option value="health">{t('router.policies.health')}</option>
              </select>
            </div>
          </div>
        </div>
        <button
          onClick={() => {
            void refreshControlPlane()
          }}
          disabled={loading}
          className="orch-btn-ghost px-3 py-2 text-xs flex items-center gap-2"
        >
          <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
          {t('router.refresh')}
        </button>
      </div>

      {(loadError || actionError) && (
        <div className="orch-panel p-4 border-industrial-err text-industrial-err text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{actionError || loadError}</span>
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="orch-panel p-4">
          <div className="text-xs text-industrial-ink-muted uppercase">{t('dashboard.healthyCount')}</div>
          <div className="text-2xl font-mono text-industrial-ink">
            {healthyCount}/{flattenedBackends.length}
          </div>
        </div>
        <div className="orch-panel p-4">
          <div className="text-xs text-industrial-ink-muted uppercase">{t('dashboard.openCircuits')}</div>
          <div className="text-2xl font-mono text-industrial-ink">{openCount}</div>
        </div>
        <div className="orch-panel p-4">
          <div className="text-xs text-industrial-ink-muted uppercase">{t('metrics.queue')}</div>
          <div className="text-2xl font-mono text-industrial-ink">
            {routerStatus?.scheduler.queue_depth ?? 0}
          </div>
        </div>
      </div>

      <div className="orch-panel p-4">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-semibold text-industrial-ink">{t('router.candidates')}</h3>
          <span className="text-xs text-industrial-ink-muted font-mono">
            {api.getBaseUrl()}
          </span>
        </div>
        <div className="overflow-x-auto">
          <table>
            <thead>
              <tr>
                <th>{t('router.columnModel')}</th>
                <th>{t('router.columnBackend')}</th>
                <th>{t('router.columnEngine')}</th>
                <th>{t('router.columnHealth')}</th>
                <th>{t('router.columnCircuit')}</th>
                <th>{t('router.columnInFlight')}</th>
              </tr>
            </thead>
            <tbody>
              {flattenedBackends.map((b) => {
                const circuit = circuitsByKey[b.key]?.state ?? 'closed'
                const inflight = inFlightByKey[b.key] ?? 0
                return (
                  <tr key={b.key}>
                    <td className="font-mono text-xs">{b.modelId}</td>
                    <td className="font-mono text-xs">{b.id}</td>
                    <td className="font-mono text-xs">{b.engine}</td>
                    <td>
                      <span className={healthBadgeClass(b.health)}>{b.health}</span>
                    </td>
                    <td>
                      <span className={circuitBadgeClass(circuit)}>{circuit}</span>
                    </td>
                    <td className="font-mono text-xs">{inflight}</td>
                  </tr>
                )
              })}
              {flattenedBackends.length === 0 && (
                <tr>
                  <td colSpan={6} className="text-center text-industrial-ink-muted text-xs py-4">
                    {t('router.noBackends')}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-industrial-ink-muted font-mono">{t('circuit.note')}</p>
      </div>

      <div className="orch-panel p-4">
        <div className="flex items-center gap-2 mb-3">
          <Activity className="w-4 h-4 text-industrial-ink" />
          <h3 className="text-sm font-semibold text-industrial-ink">Recent routing decisions</h3>
        </div>
        <div className="overflow-x-auto">
          <table>
            <thead>
              <tr>
                <th>Request</th>
                <th>{t('router.columnModel')}</th>
                <th>{t('router.columnBackend')}</th>
                <th>{t('router.policy')}</th>
                <th>{t('router.columnScore')}</th>
                <th>{t('router.reason')}</th>
              </tr>
            </thead>
            <tbody>
              {decisions.map((d) => (
                <tr key={d.request_id + d.ts}>
                  <td className="font-mono text-xs">{d.request_id}</td>
                  <td className="font-mono text-xs">{d.model_id}</td>
                  <td className="font-mono text-xs">{d.backend_id}</td>
                  <td className="font-mono text-xs">{d.policy}</td>
                  <td className="font-mono text-xs">{d.score}</td>
                  <td className="font-mono text-[11px] text-industrial-ink-muted">
                    {d.explanation[2] ?? d.explanation[0] ?? '—'}
                  </td>
                </tr>
              ))}
              {decisions.length === 0 && (
                <tr>
                  <td colSpan={6} className="text-center text-industrial-ink-muted text-xs py-4">
                    {t('common.noData')}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
