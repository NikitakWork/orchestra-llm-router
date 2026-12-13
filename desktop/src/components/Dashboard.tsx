/*
 * ORCHESTRA — Engineering Monitoring Console (Dashboard)
 *
 * High-contrast, monospace-first control-plane console backed by live FastAPI endpoints:
 * /v1/models, /health/ready, /v1/router/status, /v1/router/policy,
 * /v1/backends/{model}/{backend}/simulate-failure, and /v1/chat/completions.
 */

import React from 'react'
import { useTranslation } from 'react-i18next'
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Zap,
} from 'lucide-react'
import {
  api,
  type BackendRuntimeStat,
  type ChatCompletionResult,
  type CircuitSnapshot,
  type LatencyPoint,
  type ModelSummary,
  type RoutingDecisionSummary,
} from '../services/api'
import { LatencyHistoryChart, RequestDistributionChart } from './MetricsChart'

const POLICIES = [
  { id: 'latency', label: 'LATENCY', hint: 'Fastest measured node' },
  { id: 'cost', label: 'COST', hint: 'Lowest token cost' },
  { id: 'fairness', label: 'FAIRNESS', hint: 'Balanced request count' },
  { id: 'health_load', label: 'HEALTH_LOAD', hint: 'Weighted quality + load' },
] as const

const PRESET_PROMPTS = [
  'Explain circuit breakers in 1 concise sentence.',
  'Compare TCP vs UDP in 2 bullet points.',
  'What is 17 * 23? Answer with the number only.',
]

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

function circuitLabel(state: string) {
  switch (state) {
    case 'closed':
      return 'CLOSED'
    case 'open':
      return 'OPEN CIRCUIT'
    case 'half_open':
      return 'HALF-OPEN'
    default:
      return 'UNKNOWN'
  }
}

function formatClock(tsSec: number): string {
  const d = new Date(tsSec * 1000)
  const hh = String(d.getHours()).padStart(2, '0')
  const mm = String(d.getMinutes()).padStart(2, '0')
  const ss = String(d.getSeconds()).padStart(2, '0')
  return `${hh}:${mm}:${ss}`
}

export function Dashboard() {
  const { t } = useTranslation()
  const [models, setModels] = React.useState<ModelSummary[]>([])
  const [ready, setReady] = React.useState<boolean | null>(null)
  const [policy, setPolicy] = React.useState<string>('health_load')
  const [switchingPolicy, setSwitchingPolicy] = React.useState<string | null>(null)
  const [circuits, setCircuits] = React.useState<Record<string, CircuitSnapshot>>({})
  const [backendStats, setBackendStats] = React.useState<Record<string, BackendRuntimeStat>>({})
  const [latencyHistory, setLatencyHistory] = React.useState<LatencyPoint[]>([])
  const [decisions, setDecisions] = React.useState<RoutingDecisionSummary[]>([])
  const [simulatedFailures, setSimulatedFailures] = React.useState<Set<string>>(new Set())
  const [togglingNode, setTogglingNode] = React.useState<string | null>(null)

  const [loading, setLoading] = React.useState(true)
  const [refreshing, setRefreshing] = React.useState(false)
  const [error, setError] = React.useState<string | null>(null)

  // Live inference console state
  const [selectedModel, setSelectedModel] = React.useState<string>('orchestra-local')
  const [prompt, setPrompt] = React.useState<string>(PRESET_PROMPTS[0])
  const [maxTokens, setMaxTokens] = React.useState<number>(128)
  const [runningInference, setRunningInference] = React.useState(false)
  const [inferenceError, setInferenceError] = React.useState<string | null>(null)
  const [lastResult, setLastResult] = React.useState<ChatCompletionResult | null>(null)

  const load = React.useCallback(async () => {
    setRefreshing(true)
    try {
      const [mRes, hRes, statusRes] = await Promise.all([
        api.getModels(),
        api.getHealthReady(),
        api.getRouterStatus(),
      ])
      setModels(mRes.data)
      if (mRes.data.length > 0) {
        setSelectedModel((prev) =>
          mRes.data.some((m) => m.id === prev) ? prev : mRes.data[0].id,
        )
      }
      setReady(hRes.status === 'ready')
      if (statusRes.policy) setPolicy(statusRes.policy)
      setCircuits(statusRes.breakers ?? {})
      setBackendStats(statusRes.backend_stats ?? {})
      setLatencyHistory(statusRes.latency_history ?? [])
      setDecisions(statusRes.recent_decisions ?? [])
      setSimulatedFailures(new Set(statusRes.simulated_failures ?? []))
      setError(null)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : t('errors.unexpected'))
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }, [t])

  React.useEffect(() => {
    void load()
    const id = setInterval(() => {
      void load()
    }, 2500)
    return () => clearInterval(id)
  }, [load])

  const backends = React.useMemo(() => {
    const out: Array<{
      key: string
      modelId: string
      id: string
      engine: string
      backendModel: string
      health: string
      availability: string
      weight: number | undefined
      costPer1k: number | null | undefined
      tier: string
    }> = []
    for (const m of models) {
      for (const b of m.backends) {
        out.push({
          key: `${m.id}:${b.id}`,
          modelId: m.id,
          id: b.id,
          engine: b.engine,
          backendModel: b.backend_model || m.id,
          health: b.health,
          availability: b.availability,
          weight: b.weight,
          costPer1k: b.cost_per_1k_completion_tokens,
          tier: b.labels?.tier ?? '',
        })
      }
    }
    return out
  }, [models])

  const healthyCount = backends.filter((b) => b.health === 'healthy').length
  const openCircuits = Object.values(circuits).filter((c) => c.state === 'open').length
  const totalRequests = Object.values(backendStats).reduce((acc, s) => acc + (s.requests ?? 0), 0)

  const handlePolicyChange = async (nextPolicy: string) => {
    setSwitchingPolicy(nextPolicy)
    try {
      const res = await api.setRouterPolicy(nextPolicy)
      setPolicy(res.policy)
      await load()
    } catch (e: unknown) {
      setInferenceError(e instanceof Error ? e.message : 'Failed to switch policy')
    } finally {
      setSwitchingPolicy(null)
    }
  }

  const handleToggleFailure = async (modelId: string, backendId: string, currentlyFailed: boolean) => {
    const key = `${modelId}:${backendId}`
    setTogglingNode(key)
    try {
      await api.simulateBackendFailure(modelId, backendId, !currentlyFailed)
      await load()
    } catch (e: unknown) {
      setInferenceError(e instanceof Error ? e.message : 'Failed to toggle node state')
    } finally {
      setTogglingNode(null)
    }
  }

  const handleRunInference = async (e?: React.FormEvent) => {
    e?.preventDefault()
    const trimmed = prompt.trim()
    if (!trimmed || runningInference) return
    setRunningInference(true)
    setInferenceError(null)
    try {
      const res = await api.chatCompletion({
        model: selectedModel,
        messages: [{ role: 'user', content: trimmed }],
        max_tokens: maxTokens,
        temperature: 0.2,
      })
      setLastResult(res)
      await load()
    } catch (err: unknown) {
      setInferenceError(err instanceof Error ? err.message : 'Inference request failed')
    } finally {
      setRunningInference(false)
    }
  }

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center h-64 text-industrial-ink-muted font-mono">
        <Clock className="w-7 h-7 animate-spin mb-2" />
        <span className="text-xs uppercase tracking-wider">{t('common.loading')}</span>
      </div>
    )
  }

  if (error) {
    return (
      <div className="orch-panel p-4 border-industrial-err text-industrial-err flex items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          <AlertCircle className="w-5 h-5 shrink-0" />
          <div>
            <div className="text-sm font-bold">{t('errors.connectionFailed')}</div>
            <div className="text-xs text-industrial-ink-muted font-mono">
              {error} ({api.getBaseUrl()})
            </div>
          </div>
        </div>
        <button
          onClick={() => void load()}
          className="orch-btn-ghost px-3 py-1.5 text-xs flex items-center gap-1.5"
        >
          <RefreshCw className="w-3.5 h-3.5" /> {t('common.retry')}
        </button>
      </div>
    )
  }

  return (
    <div className="space-y-5">
      {/* Header + Control-Plane Status */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3 border-b border-industrial-border pb-4">
        <div>
          <div className="flex items-center gap-2.5">
            <span className={`orch-dot ${ready ? 'orch-dot--live' : 'orch-dot--dead'}`} />
            <h2 className="text-base font-bold tracking-tight text-industrial-ink uppercase">
              ORCHESTRA CONTROL PLANE
            </h2>
            <span className={ready ? 'orch-badge orch-badge--healthy' : 'orch-badge orch-badge--unhealthy'}>
              {ready ? 'READY' : 'NOT READY'}
            </span>
          </div>
          <p className="text-xs text-industrial-ink-muted font-mono mt-1">
            ENDPOINT: {api.getBaseUrl()} · TARGET: {selectedModel} · ENGINE: OLLAMA LOCAL
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => void api.probeHealth().then(() => load())}
            className="orch-btn-ghost flex items-center gap-1.5 px-3 py-1.5 text-xs font-mono"
          >
            <Activity className="w-3.5 h-3.5" /> PROBE
          </button>
          <button
            onClick={() => void load()}
            disabled={refreshing}
            className="orch-btn-ghost flex items-center gap-1.5 px-3 py-1.5 text-xs font-mono disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin' : ''}`} />
            REFRESH
          </button>
        </div>
      </div>

      {/* KPI Strip + Routing Policy Selector */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
        <div className="xl:col-span-5 grid grid-cols-2 sm:grid-cols-4 gap-3">
          <div className="orch-panel p-3">
            <div className="text-[10px] font-bold tracking-wider text-industrial-ink-muted uppercase">
              NODES HEALTHY
            </div>
            <div className="text-xl font-mono font-bold tabular-nums text-industrial-ink mt-1">
              {healthyCount}/{backends.length}
            </div>
          </div>
          <div className="orch-panel p-3">
            <div className="text-[10px] font-bold tracking-wider text-industrial-ink-muted uppercase">
              OPEN CIRCUITS
            </div>
            <div
              className={`text-xl font-mono font-bold tabular-nums mt-1 ${
                openCircuits > 0 ? 'text-industrial-err' : 'text-industrial-ink'
              }`}
            >
              {openCircuits}
            </div>
          </div>
          <div className="orch-panel p-3">
            <div className="text-[10px] font-bold tracking-wider text-industrial-ink-muted uppercase">
              REQUESTS
            </div>
            <div className="text-xl font-mono font-bold tabular-nums text-industrial-ink mt-1">
              {totalRequests}
            </div>
          </div>
          <div className="orch-panel p-3">
            <div className="text-[10px] font-bold tracking-wider text-industrial-ink-muted uppercase">
              LAST LATENCY
            </div>
            <div className="text-xl font-mono font-bold tabular-nums text-industrial-ink mt-1">
              {lastResult ? `${lastResult.latencyMs}ms` : '—'}
            </div>
          </div>
        </div>

        {/* Routing Policy Selector */}
        <div className="xl:col-span-7 orch-panel p-3 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-2">
            <span className="text-[10px] font-bold tracking-wider text-industrial-ink-muted uppercase">
              ACTIVE ROUTING POLICY
            </span>
            <span className="text-[10px] font-mono text-industrial-ink-muted">
              policy={policy}
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {POLICIES.map((p) => {
              const active = policy === p.id
              return (
                <button
                  key={p.id}
                  onClick={() => void handlePolicyChange(p.id)}
                  disabled={switchingPolicy === p.id}
                  className={`px-2.5 py-2 text-left border transition-colors ${
                    active
                      ? 'bg-[#0f172a] text-white border-[#0f172a]'
                      : 'bg-white text-industrial-ink border-industrial-border hover:border-industrial-ink'
                  }`}
                >
                  <div className="text-[11px] font-mono font-bold tracking-wide">{p.label}</div>
                  <div
                    className={`text-[9px] font-mono mt-0.5 ${
                      active ? 'text-slate-300' : 'text-industrial-ink-muted'
                    }`}
                  >
                    {p.hint}
                  </div>
                </button>
              )
            })}
          </div>
        </div>
      </div>

      {/* Connected Backends + Simulate Failure Controls */}
      <div className="orch-panel">
        <div className="px-4 py-2.5 border-b border-industrial-border flex items-center justify-between bg-industrial-elevated/60">
          <span className="text-[11px] font-bold tracking-wider text-industrial-ink uppercase">
            BACKEND NODES &amp; CIRCUIT BREAKERS
          </span>
          <span className="text-[10px] font-mono text-industrial-ink-muted">
            FAILOVER ENABLED · REAL OLLAMA ADAPTER
          </span>
        </div>
        <div className="overflow-x-auto">
          <table>
            <thead>
              <tr>
                <th>NODE ID</th>
                <th>MODEL</th>
                <th>HEALTH</th>
                <th>CIRCUIT BREAKER</th>
                <th>AVG LATENCY</th>
                <th>REQS / TOKS</th>
                <th>COST / 1K</th>
                <th className="text-right">FAILOVER TEST</th>
              </tr>
            </thead>
            <tbody className="font-mono text-xs">
              {backends.map((b) => {
                const cb = circuits[b.key]
                const st = backendStats[b.key]
                const isFailed = simulatedFailures.has(b.key) || cb?.state === 'open'
                const totalToks = st ? st.prompt_tokens + st.completion_tokens : 0
                return (
                  <tr key={b.key}>
                    <td className="font-bold text-industrial-ink">
                      {b.id}
                      {b.tier && (
                        <span className="ml-2 text-[10px] px-1.5 py-0.5 border border-industrial-border text-industrial-ink-muted uppercase">
                          {b.tier}
                        </span>
                      )}
                    </td>
                    <td className="text-industrial-ink">{b.backendModel}</td>
                    <td>
                      <span className={healthBadgeClass(b.health)}>{b.health}</span>
                    </td>
                    <td>
                      <span className={circuitBadgeClass(cb?.state ?? 'closed')}>
                        {circuitLabel(cb?.state ?? 'closed')}
                      </span>
                    </td>
                    <td className="tabular-nums">
                      {st?.avg_latency_ms != null ? `${st.avg_latency_ms} ms` : '—'}
                    </td>
                    <td className="tabular-nums">
                      {st?.requests ?? 0} req · {totalToks} tok
                    </td>
                    <td className="tabular-nums">
                      {b.costPer1k != null ? `$${b.costPer1k.toFixed(2)}` : '—'}
                    </td>
                    <td className="text-right">
                      <button
                        onClick={() => void handleToggleFailure(b.modelId, b.id, isFailed)}
                        disabled={togglingNode === b.key}
                        className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-mono border transition-colors ${
                          isFailed
                            ? 'bg-[#0f172a] text-white border-[#0f172a] hover:bg-[#334155]'
                            : 'bg-white text-[#dc2626] border-[#dc2626]/40 hover:bg-red-50'
                        }`}
                      >
                        {isFailed ? (
                          <>
                            <RotateCcw className="w-3 h-3" /> Recover Node
                          </>
                        ) : (
                          <>
                            <ShieldAlert className="w-3 h-3" /> Simulate node failure
                          </>
                        )}
                      </button>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Live Inference Test Prompt + Routing Proof */}
      <div className="orch-panel p-4 space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Zap className="w-4 h-4 text-industrial-ink" />
            <span className="text-[11px] font-bold tracking-wider text-industrial-ink uppercase">
              LIVE INFERENCE &amp; ROUTING CONSOLE
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {PRESET_PROMPTS.map((preset, i) => (
              <button
                key={i}
                type="button"
                onClick={() => setPrompt(preset)}
                className="orch-btn-ghost px-2 py-0.5 text-[10px] font-mono"
              >
                Preset {i + 1}
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={(e) => void handleRunInference(e)} className="flex flex-col md:flex-row gap-2">
          <select
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            className="orch-input px-2.5 py-2 text-xs font-mono md:w-48"
            aria-label="Target model"
          >
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.id}
              </option>
            ))}
          </select>
          <input
            type="text"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Enter prompt to test live Ollama routing..."
            className="orch-input flex-1 px-3 py-2 text-xs font-mono"
          />
          <select
            value={maxTokens}
            onChange={(e) => setMaxTokens(Number(e.target.value))}
            className="orch-input px-2 py-2 text-xs font-mono w-28"
            aria-label="Max tokens"
          >
            <option value={64}>64 tok</option>
            <option value={128}>128 tok</option>
            <option value={256}>256 tok</option>
          </select>
          <button
            type="submit"
            disabled={runningInference || !prompt.trim()}
            className="orch-btn-accent px-4 py-2 text-xs font-mono font-bold flex items-center justify-center gap-1.5 disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" />
            {runningInference ? 'ROUTING...' : 'SEND REQUEST'}
          </button>
        </form>

        {inferenceError && (
          <div className="p-3 border border-industrial-err bg-red-50 text-industrial-err text-xs font-mono flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{inferenceError}</span>
          </div>
        )}

        {lastResult && (
          <div className="border border-industrial-border bg-white">
            {/* Prominent Node + Latency + Policy Banner */}
            <div className="px-3 py-2 bg-[#0f172a] text-white flex flex-wrap items-center justify-between gap-2 font-mono text-xs">
              <div className="flex flex-wrap items-center gap-3">
                <span className="flex items-center gap-1.5 font-bold">
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                  NODE: {lastResult.backendId}
                </span>
                <span className="text-slate-300">MODEL: {lastResult.backendModel}</span>
                <span className="text-amber-300 font-bold">
                  LATENCY: {lastResult.latencyMs} ms
                </span>
                <span className="text-slate-300">POLICY: {lastResult.policy}</span>
              </div>
              <div className="flex items-center gap-2">
                {lastResult.failover && (
                  <span className="px-2 py-0.5 bg-red-600 text-white text-[10px] font-bold uppercase">
                    FAILOVER REDIRECTED
                  </span>
                )}
                <span className="text-slate-300 text-[11px] tabular-nums">
                  TOKENS: {lastResult.promptTokens} in / {lastResult.completionTokens} out
                </span>
              </div>
            </div>
            <div className="p-3 text-xs font-mono text-industrial-ink whitespace-pre-wrap leading-relaxed">
              {lastResult.content || '(empty response)'}
            </div>
          </div>
        )}
      </div>

      {/* Live Charts: Latency + Request Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <LatencyHistoryChart history={latencyHistory} />
        <RequestDistributionChart
          backendIds={backends.map((b) => b.id)}
          stats={backendStats}
        />
      </div>

      {/* Recent Routing Decisions */}
      <div className="orch-panel">
        <div className="px-4 py-2 border-b border-industrial-border flex items-center justify-between bg-industrial-elevated/60">
          <span className="text-[11px] font-bold tracking-wider text-industrial-ink uppercase">
            RECENT ROUTING DECISIONS
          </span>
          <span className="text-[10px] font-mono text-industrial-ink-muted">
            LAST {Math.min(decisions.length, 8)} EVENTS
          </span>
        </div>
        {decisions.length === 0 ? (
          <div className="p-4 text-xs font-mono text-industrial-ink-muted">
            No routing decisions recorded yet. Send a test prompt above to inspect live decisions.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table>
              <thead>
                <tr>
                  <th>TIME</th>
                  <th>POLICY</th>
                  <th>SELECTED NODE</th>
                  <th>SCORE</th>
                  <th>REJECTED / NOTES</th>
                </tr>
              </thead>
              <tbody className="font-mono text-[11px]">
                {decisions.slice(0, 8).map((d) => (
                  <tr key={d.request_id}>
                    <td className="tabular-nums text-industrial-ink-muted">{formatClock(d.ts)}</td>
                    <td className="uppercase font-bold">{d.policy}</td>
                    <td className="font-bold text-industrial-ink">{d.backend_id}</td>
                    <td className="tabular-nums">{d.score.toFixed(4)}</td>
                    <td className="text-industrial-ink-muted">
                      {d.rejected && d.rejected.length > 0
                        ? d.rejected
                            .map((r) => `${String(r.backend ?? '')}:${String(r.reason ?? '')}`)
                            .join(', ')
                        : 'all healthy'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
