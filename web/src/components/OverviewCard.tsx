import type { PipelineResult } from '../types/pipeline'
import { usd } from '../lib/format'

export function OverviewCard({ data }: { data: PipelineResult }) {
  const isCombined = !!data.combined
  const nInstances = data.instance_count ?? 0
  const nPanels = data.unique_panel_count ?? nInstances
  const nMerges = data.panel_merges?.length ?? 0
  const nDropped = data.stage4_dedup?.dropped_count ?? 0
  const low = data.total_cost_low_usd ?? null
  const high = data.total_cost_high_usd ?? null
  const point = data.total_estimated_cost_usd ?? null
  const f = data.fraud

  let verdictLabel = 'CLEAN'
  let verdictTone: 'ok' | 'warn' | 'bad' = 'ok'
  if (f?.hard_gate === 'vehicle_consistency') {
    verdictLabel = 'REJECTED'
    verdictTone = 'bad'
  } else if (f?.flagged) {
    verdictLabel = 'FLAGGED'
    verdictTone = 'warn'
  }

  const verdictColor =
    verdictTone === 'bad' ? 'var(--color-sig-red)' :
    verdictTone === 'warn' ? 'var(--color-sig-amber)' :
    'var(--color-sig-green)'

  const stats: Array<[string, string | number]> = []
  if (isCombined) stats.push(['Photos', data.image_count ?? 1])
  stats.push(['Detections', nInstances])
  stats.push(['Unique panels', nPanels])
  stats.push([isCombined ? 'Cross merges' : 'Panel merges', nMerges])
  if (nDropped > 0) stats.push(['Dedup drops', nDropped])

  // For gauge: place point within the [low, high] band, else default 0-1
  const bandLo = low ?? point ?? 0
  const bandHi = high ?? point ?? 1
  const range = Math.max(1, bandHi - bandLo)
  const pointOffset = point !== null ? ((point - bandLo) / range) * 100 : 50

  return (
    <section className="pt-9">
      <div className="mb-6 flex items-center gap-3">
        <span className="section-marker">§ 01 · Verdict</span>
        <div className="h-px flex-1 bg-edge" />
      </div>

      <h2 className="mb-6 font-display text-[32px] font-light leading-[1.05] tracking-[-0.015em] text-ink-100 md:text-[42px]">
        <span className="text-sig-cyan tabular">{nInstances}</span> damage{' '}
        {nInstances === 1 ? 'instance' : 'instances'}
        {isCombined && nMerges > 0 && (
          <> collapsed onto <span className="text-sig-cyan tabular">{nPanels}</span> panels</>
        )}.
      </h2>

      <div className="grid gap-4 lg:grid-cols-[1.4fr_1fr]">
        {/* Left: cost gauge */}
        {point !== null && (
          <div className="panel relative overflow-hidden p-6">
            <div className="grid-bg absolute inset-0 opacity-30" />
            <div className="relative">
              <div className="mb-4 flex items-center justify-between">
                <span className="eyebrow">Estimated repair · USD</span>
                <span className="chip">
                  <span className="led done" />
                  <span>calibrated</span>
                </span>
              </div>

              <div className="font-display text-[64px] font-light leading-none tracking-[-0.02em] text-ink-100 md:text-[88px] tabular">
                {usd(point)}
              </div>

              {low !== null && high !== null && (
                <div className="mt-6">
                  {/* Gauge bar */}
                  <div className="relative h-3 rounded-sm bg-panel-2 border border-edge">
                    <div
                      className="absolute inset-y-0 rounded-sm"
                      style={{
                        left: '0%',
                        right: '0%',
                        background: 'linear-gradient(90deg, var(--color-sig-green) 0%, var(--color-sig-amber) 60%, var(--color-sig-red) 100%)',
                        opacity: 0.35,
                      }}
                    />
                    <div
                      className="absolute top-1/2 h-5 w-[3px] -translate-y-1/2 rounded-sm bg-ink-100"
                      style={{ left: `calc(${pointOffset}% - 1.5px)`, boxShadow: '0 0 8px rgba(255,255,255,0.5)' }}
                    />
                  </div>
                  <div className="mt-2 flex justify-between font-mono text-[11px] tabular text-ink-500">
                    <span>low {usd(low)}</span>
                    <span className="text-ink-100">point {usd(point)}</span>
                    <span>high {usd(high)}</span>
                  </div>
                </div>
              )}

              <p className="mt-6 max-w-md text-[12.5px] leading-[1.6] text-ink-500">
                Base rate × severity × per-class CPI × region, adjusted for compound multi-panel damage.
              </p>
            </div>
          </div>
        )}

        {/* Right: fraud verdict card */}
        {f && (
          <div className="panel relative overflow-hidden p-6">
            <div className="grid-bg absolute inset-0 opacity-30" />
            <div className="relative flex h-full flex-col">
              <div className="mb-4 flex items-center justify-between">
                <span className="eyebrow">Fraud verdict</span>
                <span className="chip">
                  <span className="led" style={{ background: verdictColor, boxShadow: `0 0 8px ${verdictColor}` }} />
                  <span>S6</span>
                </span>
              </div>

              <div
                className="mb-4 inline-flex font-display text-[42px] font-medium uppercase leading-none tracking-[0.02em] md:text-[52px]"
                style={{ color: verdictColor, textShadow: `0 0 24px ${verdictColor}55` }}
              >
                {verdictLabel}
              </div>

              {/* Score meter */}
              <div>
                <div className="meter">
                  <div
                    className="fill"
                    style={{
                      left: 0,
                      width: `${Math.min(100, f.fraud_score * 100)}%`,
                      background: verdictColor,
                      boxShadow: `0 0 8px ${verdictColor}88`,
                    }}
                  />
                  {/* threshold marker */}
                  <div
                    className="absolute top-1/2 h-4 w-px -translate-y-1/2 bg-ink-300"
                    style={{ left: `${(f.flag_threshold ?? 0.5) * 100}%` }}
                    aria-label="threshold"
                  />
                </div>
                <div className="mt-2 flex items-baseline justify-between font-mono text-[11px] tabular text-ink-500">
                  <span>score <span className="text-ink-100">{f.fraud_score.toFixed(3)}</span></span>
                  <span>threshold {f.flag_threshold}</span>
                </div>
              </div>

              <div className="mt-auto pt-4">
                {f.worst_image && (
                  <div className="font-mono text-[10.5px] text-ink-500">
                    Worst photo <span className="text-ink-300">{f.worst_image}</span>
                  </div>
                )}
                {f.hard_gate && (
                  <div className="mt-1 font-mono text-[10.5px] text-sig-red">
                    Hard gate · {f.hard_gate}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Stat strip */}
      <dl className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-3 md:grid-cols-5">
        {stats.map(([label, value]) => (
          <div key={label} className="panel-lite p-3">
            <dt className="font-mono text-[9.5px] uppercase tracking-[0.18em] text-ink-500">
              {label}
            </dt>
            <dd className="mt-1 font-display text-[26px] font-light leading-none text-ink-100 tabular">
              {String(value).padStart(2, '0')}
            </dd>
          </div>
        ))}
      </dl>
    </section>
  )
}
