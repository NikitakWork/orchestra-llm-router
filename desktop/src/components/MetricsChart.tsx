/*
 * ORCHESTRA — MetricsChart & Telemetry Charts
 *
 * Chart.js + react-chartjs-2 visualizations backed by real backend telemetry.
 */

import { useEffect, useRef, useState } from 'react'
import {
  BarController,
  BarElement,
  Chart,
  CategoryScale,
  Filler,
  LineController,
  LineElement,
  LinearScale,
  Legend,
  PointElement,
  Title,
  Tooltip,
} from 'chart.js'
import { Bar, Line } from 'react-chartjs-2'
import { api, parsePrometheusMetrics, type BackendRuntimeStat, type LatencyPoint } from '../services/api'

Chart.register(
  BarController,
  BarElement,
  LineController,
  LineElement,
  PointElement,
  CategoryScale,
  LinearScale,
  Tooltip,
  Legend,
  Title,
  Filler,
)

export interface MetricPoint {
  label: string
  value: number
}

interface MetricsChartProps {
  height?: number
  points?: MetricPoint[]
}

const COLORS = {
  line: '#0f172a',
  fill: 'rgba(15, 23, 42, 0.10)',
  fast: '#0f172a',
  quality: '#ea580c',
  failover: '#dc2626',
  grid: '#e2e8f0',
  text: '#475569',
}

function formatClock(ts: number): string {
  const d = new Date(ts)
  const hh = String(d.getHours()).padStart(2, '0')
  const mm = String(d.getMinutes()).padStart(2, '0')
  const ss = String(d.getSeconds()).padStart(2, '0')
  return `${hh}:${mm}:${ss}`
}

export function MetricsChart({ height = 180, points: externalPoints }: MetricsChartProps) {
  const [internalPoints, setInternalPoints] = useState<MetricPoint[]>(() => [
    { label: formatClock(Date.now()), value: 0 },
  ])
  const lastSampleRef = useRef<{ total: number; ts: number } | null>(null)

  useEffect(() => {
    if (externalPoints !== undefined) return
    let cancelled = false

    const poll = async () => {
      try {
        const snap = await api.getMetrics()
        if (cancelled) return
        const parsed = parsePrometheusMetrics(snap.raw)
        const now = Date.now()
        const prev = lastSampleRef.current
        let rps = 0
        if (prev) {
          const dt = Math.max(0.1, (now - prev.ts) / 1000)
          rps = Math.max(0, Number(((parsed.totalRequests - prev.total) / dt).toFixed(2)))
        }
        lastSampleRef.current = { total: parsed.totalRequests, ts: now }
        setInternalPoints((curr) => {
          const next = [...curr, { label: formatClock(now), value: rps }]
          return next.length > 30 ? next.slice(next.length - 30) : next
        })
      } catch {
        // Retain last known points
      }
    }

    poll()
    const id = setInterval(poll, 3000)
    return () => {
      cancelled = true
      clearInterval(id)
    }
  }, [externalPoints])

  const series = externalPoints && externalPoints.length > 0 ? externalPoints : internalPoints

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 0 },
    interaction: { mode: 'nearest' as const, intersect: false },
    plugins: {
      legend: { display: false },
      title: { display: false },
      tooltip: {
        enabled: true,
        backgroundColor: '#0f172a',
        titleColor: '#f8fafc',
        bodyColor: '#ffffff',
        borderColor: '#cbd5e1',
        borderWidth: 1,
        padding: 8,
        displayColors: false,
        titleFont: { family: 'monospace', size: 10 },
        bodyFont: { family: 'monospace', size: 11 },
      },
    },
    scales: {
      x: {
        type: 'category' as const,
        grid: { color: COLORS.grid },
        ticks: { color: COLORS.text, font: { family: 'monospace', size: 9 }, maxTicksLimit: 6 },
      },
      y: {
        beginAtZero: true,
        suggestedMax: 5,
        grid: { color: COLORS.grid },
        ticks: { color: COLORS.text, font: { family: 'monospace', size: 9 } },
      },
    },
  }

  const data = {
    labels: series.map((p) => p.label),
    datasets: [
      {
        label: 'req/s',
        data: series.map((p) => p.value),
        borderColor: COLORS.line,
        backgroundColor: COLORS.fill,
        borderWidth: 2,
        pointRadius: 2,
        fill: true,
        tension: 0.2,
      },
    ],
  }

  return (
    <div className="orch-panel p-3 h-full flex flex-col">
      <div className="text-[10px] font-bold tracking-wider text-industrial-ink-muted mb-2 uppercase">
        requests / second
      </div>
      <div className="flex-1 relative min-h-[140px]">
        <Line height={height} data={data} options={options} />
      </div>
    </div>
  )
}

export function LatencyHistoryChart({ history }: { history: LatencyPoint[] }) {
  const recent = history.slice(-20)
  const labels = recent.length > 0 ? recent.map((p) => formatClock(p.ts * 1000)) : ['--:--:--']
  const values = recent.length > 0 ? recent.map((p) => p.latency_ms) : [0]
  const pointColors = recent.length > 0
    ? recent.map((p) =>
        p.failover
          ? COLORS.failover
          : p.backend_id.includes('fast')
            ? COLORS.fast
            : COLORS.quality,
      )
    : [COLORS.line]

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 0 },
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: '#0f172a',
        titleColor: '#f8fafc',
        bodyColor: '#ffffff',
        padding: 8,
        displayColors: false,
        titleFont: { family: 'monospace', size: 10 },
        bodyFont: { family: 'monospace', size: 11 },
        callbacks: {
          label: (ctx: { dataIndex: number; parsed: { y: number | null } }) => {
            const pt = recent[ctx.dataIndex]
            if (!pt) return `${ctx.parsed.y ?? 0} ms`
            const tag = pt.failover ? ' [FAILOVER]' : ''
            return `${pt.backend_id} (${pt.backend_model}): ${pt.latency_ms} ms [${pt.policy}]${tag}`
          },
        },
      },
    },
    scales: {
      x: {
        type: 'category' as const,
        grid: { color: COLORS.grid },
        ticks: { color: COLORS.text, font: { family: 'monospace', size: 9 }, maxTicksLimit: 6 },
      },
      y: {
        beginAtZero: true,
        suggestedMax: 500,
        grid: { color: COLORS.grid },
        ticks: {
          color: COLORS.text,
          font: { family: 'monospace', size: 9 },
          callback: (v: string | number) => `${v}ms`,
        },
      },
    },
  }

  const data = {
    labels,
    datasets: [
      {
        label: 'Latency (ms)',
        data: values,
        borderColor: COLORS.line,
        backgroundColor: COLORS.fill,
        borderWidth: 2,
        pointRadius: 4,
        pointBackgroundColor: pointColors,
        pointBorderColor: pointColors,
        fill: true,
        tension: 0.15,
      },
    ],
  }

  return (
    <div className="orch-panel p-4 flex flex-col h-full">
      <div className="flex items-center justify-between mb-2">
        <span className="text-[11px] font-bold tracking-wider text-industrial-ink uppercase">
          OBSERVED LATENCY (MS)
        </span>
        <div className="flex items-center gap-3 text-[10px] font-mono text-industrial-ink-muted">
          <span className="flex items-center gap-1">
            <span className="inline-block w-2 h-2 bg-[#0f172a]" /> fast
          </span>
          <span className="flex items-center gap-1">
            <span className="inline-block w-2 h-2 bg-[#ea580c]" /> quality
          </span>
          <span className="flex items-center gap-1">
            <span className="inline-block w-2 h-2 bg-[#dc2626]" /> failover
          </span>
        </div>
      </div>
      <div className="flex-1 relative min-h-[170px]">
        <Line data={data} options={options} />
      </div>
    </div>
  )
}

export function RequestDistributionChart({
  backendIds,
  stats,
}: {
  backendIds: string[]
  stats: Record<string, BackendRuntimeStat>
}) {
  const byId: Record<string, BackendRuntimeStat> = {}
  for (const s of Object.values(stats)) {
    byId[s.backend_id] = s
  }

  const labels = backendIds.length > 0 ? backendIds : ['no-backends']
  const counts = labels.map((id) => byId[id]?.requests ?? 0)
  const barColors = labels.map((id) => (id.includes('fast') ? COLORS.fast : COLORS.quality))

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 0 },
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: '#0f172a',
        titleColor: '#f8fafc',
        bodyColor: '#ffffff',
        padding: 8,
        displayColors: false,
        titleFont: { family: 'monospace', size: 10 },
        bodyFont: { family: 'monospace', size: 11 },
        callbacks: {
          label: (ctx: { dataIndex: number; parsed: { y: number | null } }) => {
            const id = labels[ctx.dataIndex]
            const st = byId[id]
            const toks = st ? st.prompt_tokens + st.completion_tokens : 0
            const avg = st?.avg_latency_ms != null ? `${st.avg_latency_ms}ms avg` : 'n/a'
            return `${ctx.parsed.y ?? 0} reqs · ${toks} toks · ${avg}`
          },
        },
      },
    },
    scales: {
      x: {
        type: 'category' as const,
        grid: { display: false },
        ticks: { color: COLORS.text, font: { family: 'monospace', size: 10 } },
      },
      y: {
        beginAtZero: true,
        suggestedMax: 4,
        grid: { color: COLORS.grid },
        ticks: { stepSize: 1, color: COLORS.text, font: { family: 'monospace', size: 9 } },
      },
    },
  }

  const data = {
    labels,
    datasets: [
      {
        label: 'Requests',
        data: counts,
        backgroundColor: barColors,
        borderWidth: 0,
        barThickness: 42,
      },
    ],
  }

  return (
    <div className="orch-panel p-4 flex flex-col h-full">
      <div className="flex items-center justify-between mb-2">
        <span className="text-[11px] font-bold tracking-wider text-industrial-ink uppercase">
          REQUEST DISTRIBUTION BY NODE
        </span>
        <span className="text-[10px] font-mono text-industrial-ink-muted">
          total: {counts.reduce((a, b) => a + b, 0)}
        </span>
      </div>
      <div className="flex-1 relative min-h-[170px]">
        <Bar data={data} options={options} />
      </div>
    </div>
  )
}
