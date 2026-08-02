import { clsx } from 'clsx'
import type { PipelineResult } from '../types/pipeline'
import { Section } from './ui/Section'

function heatColor(v: number, threshold: number) {
  if (v < threshold) return 'var(--color-sig-red)'
  if (v < threshold + 0.1) return 'var(--color-sig-amber)'
  return 'var(--color-sig-green)'
}

export function VehicleConsistency({ data }: { data: PipelineResult }) {
  const vc = data.vehicle_consistency
  if (!vc || (vc.image_count ?? 0) < 2) return null

  const names = vc.image_names ?? []
  const matrix = vc.pairwise_similarity ?? []
  const threshold = vc.threshold ?? 0.55
  const triggered = !!vc.triggered
  const missing: string[] = []
  ;(vc.car_detected ?? []).forEach((ok, i) => { if (!ok && names[i]) missing.push(names[i]) })

  return (
    <Section
      index={7}
      eyebrow="Multi-photo gate"
      accent={triggered ? 'red' : 'green'}
      title="Same vehicle across photos?"
      intro="Pairwise cosine similarity between whole-vehicle crops (VeRi-776 ReID). If any pair falls below threshold, the claim is rejected outright — no cost committed."
    >
      <div className="grid gap-3 sm:grid-cols-3">
        <div className="panel p-4">
          <div className="eyebrow mb-1">Threshold</div>
          <div className="font-display text-[26px] font-light text-ink-100 tabular">{threshold}</div>
        </div>
        <div className="panel p-4">
          <div className="eyebrow mb-1">Min pairwise</div>
          <div className="font-display text-[26px] font-light tabular" style={{ color: triggered ? 'var(--color-sig-red)' : 'var(--color-sig-green)' }}>
            {vc.min_similarity?.toFixed(3)}
          </div>
        </div>
        <div className="panel p-4">
          <div className="eyebrow mb-1">Verdict</div>
          <div className="mt-1 flex items-center gap-2">
            <span className={`led ${triggered ? 'bad' : 'done'}`} />
            <div className="font-display text-[15px] font-medium" style={{ color: triggered ? 'var(--color-sig-red)' : 'var(--color-sig-green)' }}>
              {vc.verdict ?? (triggered ? 'Different vehicles' : 'Consistent')}
            </div>
          </div>
        </div>
      </div>

      {vc.error ? (
        <div className="mt-4 font-mono text-[12px] text-ink-500">
          Check skipped — error: {vc.error}
        </div>
      ) : (
        <>
          {triggered && vc.offending_pair && (
            <div className="mt-4 panel border-l-4 border-l-sig-red p-4 font-mono text-[12px] tabular text-ink-100">
              offending pair — <span className="text-ink-500">{vc.offending_pair.image_a_name}</span>{' '}
              vs <span className="text-ink-500">{vc.offending_pair.image_b_name}</span> at cos{' '}
              <span className="text-sig-red font-semibold">{vc.offending_pair.cosine_similarity}</span>. fraud_score forced to 1.0.
            </div>
          )}

          {/* Heatmap matrix */}
          <div className="mt-4 panel p-4 overflow-x-auto">
            <div className="eyebrow mb-3">Pairwise similarity matrix</div>
            <table className="w-full border-collapse text-[12px]">
              <thead>
                <tr>
                  <th></th>
                  {names.map((n) => (
                    <th key={n} className="pb-2 pr-2 text-left font-mono text-[10px] uppercase tracking-[0.14em] text-ink-500">
                      {n}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {names.map((rowName, i) => (
                  <tr key={rowName}>
                    <td className="py-1 pr-3 font-mono text-[10px] uppercase tracking-[0.14em] text-ink-500">
                      {rowName}
                    </td>
                    {names.map((_, j) => {
                      const v = matrix[i]?.[j]
                      if (v == null || i === j) {
                        return (
                          <td key={j} className="py-1 pr-1">
                            <div className="flex h-11 w-11 items-center justify-center rounded-sm bg-panel-2 border border-edge text-ink-500">—</div>
                          </td>
                        )
                      }
                      const color = heatColor(v, threshold)
                      const alpha = Math.min(0.85, 0.15 + v * 0.7)
                      return (
                        <td key={j} className="py-1 pr-1">
                          <div
                            className={clsx('flex h-11 w-11 flex-col items-center justify-center rounded-sm border font-mono tabular')}
                            style={{
                              background: `color-mix(in oklab, ${color} ${alpha * 100}%, var(--color-panel-2))`,
                              borderColor: color,
                              color: 'var(--color-ink-100)',
                            }}
                          >
                            <span className="text-[12px] font-semibold">{v.toFixed(2)}</span>
                          </div>
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {missing.length > 0 && (
            <p className="mt-4 max-w-2xl text-[12.5px] text-ink-500">
              No COCO car/truck detected in{' '}
              {missing.map((n, i) => (
                <span key={n} className="font-mono text-ink-100">
                  {n}{i < missing.length - 1 ? ', ' : ''}
                </span>
              ))}
              {' '}— embedded whole-image as fallback, similarity may be less reliable.
            </p>
          )}
        </>
      )}
    </Section>
  )
}
