import type { PipelineResult } from '../types/pipeline'
import { Section } from './ui/Section'
import { usd, num } from '../lib/format'

export function CostExplainer({ data }: { data: PipelineResult }) {
  if (data.total_estimated_cost_usd == null) return null
  const meta = data.cost_meta ?? {}
  const unc = data.cost_uncertainty ?? {}
  const compound = data.compound_damage
  const instances = data.instances ?? []
  const presentClasses = new Set(instances.map((i) => i.yolo_class).filter(Boolean))
  const classInf = Object.entries(meta.class_inflation ?? {}).filter(([k]) => presentClasses.has(k))

  const terms = unc.terms ?? {}
  const kFinal = unc.k_final ?? 0

  const contribRows: Array<{ term: string; raw: number; weight: number }> = [
    { term: 'baseline', raw: terms.baseline ?? 0, weight: 1 },
    { term: 'image area fraction', raw: terms.image_area_fraction ?? 0, weight: 0.15 },
    { term: 'Stage 1 uncertainty', raw: terms.avg_stage1_uncertainty ?? 0, weight: 0.1 },
    { term: 'YOLO / S1 disagreement', raw: terms.yolo_stage1_disagreement_rate ?? 0, weight: 0.1 },
    { term: 'non-live FRED rate', raw: terms.non_fred_live_inflation_rate ?? 0, weight: 0.05 },
  ]

  const totalContribution = contribRows.reduce((s, r) => s + r.raw * r.weight, 0)
  const maxContribution = Math.max(...contribRows.map((r) => r.raw * r.weight), 0.01)

  return (
    <>
      <Section
        index={4}
        eyebrow="Cost derivation"
        accent="cyan"
        title="How the number was built."
        intro={
          <>
            <span className="font-mono text-[11.5px] text-ink-100">base × severity × class CPI × region</span>, per detection.
            Compound multiplier scales the sum when severe damage spans multiple panels.
          </>
        }
      >
        {/* Region + Inflation as-of, as two mini-panels */}
        <div className="grid gap-3 md:grid-cols-2">
          <div className="panel p-4">
            <div className="eyebrow mb-1">Region</div>
            <div className="font-display text-[22px] font-medium text-ink-100">
              {meta.region ?? 'us_average'}
            </div>
            <div className="mt-1 font-mono text-[11px] tabular text-ink-500">
              factor <span className="text-sig-cyan">×{num(meta.region_factor ?? 1, 2)}</span>
            </div>
          </div>
          <div className="panel p-4">
            <div className="eyebrow mb-1">Inflation as-of</div>
            <div className="font-mono text-[13px] text-ink-100 tabular">
              {meta.as_of_date ?? '?'} <span className="text-ink-700">→</span>{' '}
              {meta.computed_on ?? 'today'}
            </div>
            <div className="mt-1 font-mono text-[11px] tabular text-ink-500">
              {meta.years_elapsed} years elapsed
            </div>
          </div>
        </div>

        {classInf.length > 0 && (
          <div className="mt-6">
            <div className="eyebrow mb-3">Per-class CPI applied</div>
            <div className="panel p-4">
              <ul className="space-y-3">
                {classInf.map(([cls, info]) => {
                  const factor = info.inflation_factor ?? 1
                  const barWidth = `${Math.min(100, (factor - 1) * 100 * 20)}%`
                  return (
                    <li key={cls} className="grid grid-cols-[130px_1fr_auto] items-center gap-4">
                      <span className="font-display text-[13px] text-ink-100">{cls}</span>
                      <div className="meter">
                        <div className="fill" style={{ left: 0, width: barWidth, background: 'var(--color-sig-cyan)' }} />
                      </div>
                      <div className="text-right font-mono text-[11px] tabular">
                        <span className="text-sig-cyan">×{factor}</span>
                        <span className="ml-2 text-ink-500">{info.meta?.series_id}</span>
                      </div>
                    </li>
                  )
                })}
              </ul>
            </div>
          </div>
        )}

        {compound && compound.multiplier && compound.multiplier > 1 && (
          <div className="mt-6 panel border-l-4 border-l-sig-amber p-5">
            <div className="mb-2 flex items-center gap-2">
              <span className="led warn" />
              <span className="eyebrow text-sig-amber">Compound multiplier fired</span>
            </div>
            <p className="max-w-2xl text-[13.5px] leading-[1.6] text-ink-300">
              Per-instance costs sum to <span className="font-mono tabular text-ink-100">{usd(data.base_estimated_cost_usd)}</span>,
              but real body-shop repairs cost more when severe damage spans multiple panels — paint blend, alignment, ADAS recalibration.
            </p>
            <dl className="mt-4 grid gap-x-6 gap-y-1.5 font-mono text-[12px] tabular sm:grid-cols-[auto_1fr]">
              <dt className="text-ink-500">Severity-4 panels</dt>
              <dd className="text-ink-100">
                {compound.severe_panel_group_count} — groups {(compound.severe_panel_group_ids ?? []).join(', ')}
              </dd>
              <dt className="text-ink-500">Multiplier</dt>
              <dd className="text-sig-amber">×{compound.multiplier}</dd>
              <dt className="text-ink-500">Sum before</dt>
              <dd className="text-ink-100">{usd(data.base_estimated_cost_usd)}</dd>
              <dt className="text-ink-100 font-semibold">Adjusted total</dt>
              <dd className="text-sig-cyan font-semibold">{usd(data.total_estimated_cost_usd)}</dd>
            </dl>
          </div>
        )}
      </Section>

      <Section
        index={5}
        eyebrow="Uncertainty"
        accent="amber"
        title="How wide the band should be."
        intro={
          <>
            Band = <span className="font-mono text-[11.5px] text-ink-100">±k × total</span>,
            capped at 0.40. <span className="text-sig-amber">k = {num(kFinal)}</span>.
          </>
        }
      >
        <div className="panel p-4">
          <ul className="space-y-3">
            {contribRows.map((r) => {
              const contribution = r.raw * r.weight
              const barWidth = `${Math.min(100, (contribution / maxContribution) * 100)}%`
              return (
                <li key={r.term} className="grid grid-cols-[1fr_1fr_160px] items-center gap-4">
                  <span className="font-display text-[13px] text-ink-100">{r.term}</span>
                  <div className="meter">
                    <div className="fill" style={{ left: 0, width: barWidth, background: 'var(--color-sig-amber)' }} />
                  </div>
                  <div className="text-right font-mono text-[11px] tabular text-ink-500">
                    raw {num(r.raw)}
                    {r.weight !== 1 && <span className="ml-2">×{r.weight}</span>}
                    <span className="ml-2 text-sig-amber">+{num(contribution)}</span>
                  </div>
                </li>
              )
            })}
          </ul>
          <div className="mt-4 flex items-baseline justify-end gap-3 font-mono text-[12px] tabular">
            <span className="eyebrow">Σ contributions</span>
            <span className="text-ink-100">{num(totalContribution)}</span>
            <span className="text-ink-700">→</span>
            <span className="text-sig-amber font-semibold">k = {num(kFinal)}</span>
          </div>
        </div>
      </Section>
    </>
  )
}
