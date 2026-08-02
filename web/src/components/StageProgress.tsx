import { useEffect, useState } from 'react'

// The 6-stage pipeline. Durations are heuristics for CPU cold-start (~15-25s total).
// Backend is a blocking subprocess, so this is a time-driven simulation, not real progress.
const STAGES = [
  { id: 1, name: 'Damage classifier',   sub: 'ResNet50 · 6-way sigmoid',   secs: 3.5 },
  { id: 2, name: 'Instance segmentation', sub: 'YOLOv8n-seg',              secs: 4.5 },
  { id: 3, name: 'Severity bucketing',   sub: 'dual-percentile',           secs: 1.2 },
  { id: 4, name: 'Panel embedding',      sub: 'torchreid · CarDD',         secs: 3.8 },
  { id: 5, name: 'Cost estimator',       sub: 'FRED CPI · band',           secs: 1.6 },
  { id: 6, name: 'Fraud head',           sub: 'EXIF · pHash · ELA',        secs: 2.4 },
]

const TOTAL = STAGES.reduce((a, s) => a + s.secs, 0)

interface Props {
  active: boolean
  done: boolean
}

export function StageProgress({ active, done }: Props) {
  const [elapsed, setElapsed] = useState(0)

  useEffect(() => {
    if (!active) {
      setElapsed(0)
      return
    }
    const start = performance.now()
    let raf = 0
    const tick = () => {
      const t = (performance.now() - start) / 1000
      setElapsed(t)
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [active])

  // If done, snap to full so all LEDs show green
  const t = done ? TOTAL + 1 : elapsed
  const pct = Math.min(100, (t / TOTAL) * 100)

  // Per-stage state
  let cursor = 0
  const stageStates = STAGES.map((s) => {
    const start = cursor
    const end = cursor + s.secs
    cursor = end
    if (done || t >= end) return { ...s, state: 'done' as const, pct: 100 }
    if (t >= start) {
      const p = ((t - start) / s.secs) * 100
      return { ...s, state: 'live' as const, pct: Math.min(99, p) }
    }
    return { ...s, state: 'idle' as const, pct: 0 }
  })

  return (
    <div className="panel relative overflow-hidden p-5 md:p-6">
      <div className="scan-line" />

      {/* Header row */}
      <div className="mb-5 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <span className={`led ${done ? 'done' : 'live'}`} />
          <div className="font-mono text-[11px] uppercase tracking-[0.22em] text-ink-300">
            {done ? 'Analysis complete' : 'Analysis in progress'}
          </div>
        </div>
        <div className="font-mono text-[11px] tabular text-ink-500">
          <span className="text-sig-cyan">{t.toFixed(1).padStart(4, '0')}s</span>
          <span className="mx-1.5 text-ink-700">/</span>
          <span>~{TOTAL.toFixed(0)}s</span>
        </div>
      </div>

      {/* Segmented master bar */}
      <div className="mb-6 flex h-2 gap-1">
        {stageStates.map((s) => (
          <div
            key={s.id}
            className="relative flex-1 overflow-hidden rounded-sm bg-panel-2 border border-edge"
          >
            <div
              className="absolute inset-y-0 left-0 transition-[width] duration-100 ease-linear"
              style={{
                width: `${s.pct}%`,
                background:
                  s.state === 'done'
                    ? 'var(--color-sig-green)'
                    : s.state === 'live'
                    ? 'var(--color-sig-cyan)'
                    : 'transparent',
                boxShadow:
                  s.state === 'live' ? '0 0 8px rgba(87,215,242,0.6)' : undefined,
              }}
            />
            {s.state === 'live' && <div className="absolute inset-0 shimmer opacity-70" />}
          </div>
        ))}
      </div>

      {/* Per-stage rows */}
      <div className="grid gap-2.5">
        {stageStates.map((s) => (
          <div key={s.id} className="flex items-center gap-4">
            <span className={`led ${s.state}`} />
            <span className="w-6 shrink-0 font-mono text-[10.5px] tabular text-ink-500">
              S{s.id}
            </span>
            <div className="min-w-0 flex-1">
              <div className="flex items-baseline justify-between gap-3">
                <div
                  className={`truncate font-display text-[14.5px] font-medium ${
                    s.state === 'idle' ? 'text-ink-500' : 'text-ink-100'
                  }`}
                >
                  {s.name}
                </div>
                <div className="shrink-0 font-mono text-[10.5px] tabular text-ink-500">
                  {s.state === 'done'
                    ? 'OK'
                    : s.state === 'live'
                    ? `${s.pct.toFixed(0)}%`
                    : 'idle'}
                </div>
              </div>
              <div className="font-mono text-[10px] text-ink-700">{s.sub}</div>
            </div>
          </div>
        ))}
      </div>

      <div className="mt-6 flex items-center justify-between font-mono text-[10.5px] text-ink-500">
        <span>overall</span>
        <span className="tabular text-ink-100">{pct.toFixed(0)}%</span>
      </div>
    </div>
  )
}
