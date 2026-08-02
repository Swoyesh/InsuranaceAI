import type { PipelineResult } from '../types/pipeline'
import { Section } from './ui/Section'
import { num } from '../lib/format'

export function FraudAudit({ data }: { data: PipelineResult }) {
  const f = data.fraud
  if (!f) return null
  const weights = f.weights ?? { exif: 0.55, phash: 0.3, ela: 0.15 }
  const sigs = f.signals ?? {}
  const exif = sigs.exif ?? { score: 0, flags: [] }
  const phash = sigs.phash ?? { score: 0 }
  const ela = sigs.ela ?? { score: 0 }

  const threshold = f.flag_threshold ?? 0.5

  type Meter = { key: string; label: string; sub: string; raw: number; weight: number; color: string; evidence: React.ReactNode }
  const meters: Meter[] = [
    {
      key: 'exif',
      label: 'EXIF',
      sub: 'metadata',
      raw: exif.score ?? 0,
      weight: weights.exif,
      color: 'var(--color-sig-red)',
      evidence: exif.flags && exif.flags.length > 0
        ? exif.flags.join(', ')
        : 'no anomalies observed',
    },
    {
      key: 'phash',
      label: 'pHash',
      sub: 'reference DB',
      raw: phash.score ?? 0,
      weight: weights.phash,
      color: 'var(--color-sig-amber)',
      evidence: (
        <>
          {phash.closest_match ?? '—'} · Hamming {phash.hamming_distance}/64 · {phash.reference_size} refs
        </>
      ),
    },
    {
      key: 'ela',
      label: 'ELA',
      sub: 'compression',
      raw: ela.score ?? 0,
      weight: weights.ela,
      color: 'var(--color-sig-cyan)',
      evidence: <>concentration {ela.concentration}</>,
    },
  ]

  const totalContribution = meters.reduce((s, r) => s + r.raw * r.weight, 0)

  const ai = f.ai_footprint
  const showAi = ai?.triggered && !f.hard_gate
  const weightedSum =
    weights.exif * (exif.score ?? 0) +
    weights.phash * (phash.score ?? 0) +
    weights.ela * (ela.score ?? 0)

  return (
    <Section
      index={8}
      eyebrow="Adversarial audit"
      accent="red"
      title="Three orthogonal fraud signals."
      intro={
        <>
          Weighted sum. Threshold to flag <span className="font-mono text-ink-100">{threshold}</span>.
          Aggregate <span className="font-mono text-sig-red">{f.fraud_score.toFixed(3)}</span>.
        </>
      }
    >
      {/* Three vertical meters, arcade-instrument style */}
      <div className="panel p-6">
        <div className="grid grid-cols-3 gap-4">
          {meters.map((m) => {
            const contribution = m.raw * m.weight
            const rawPct = Math.min(100, m.raw * 100)
            const overThreshold = m.raw >= threshold
            return (
              <div key={m.key} className="flex flex-col items-center">
                <div className="mb-2 flex items-baseline gap-1.5">
                  <span className="font-display text-[16px] font-medium text-ink-100">{m.label}</span>
                  <span className="font-mono text-[10px] uppercase tracking-[0.16em] text-ink-500">
                    w{m.weight}
                  </span>
                </div>

                {/* Vertical meter */}
                <div className="relative h-40 w-9 rounded-sm border border-edge bg-panel-2">
                  <div
                    className="absolute inset-x-0 bottom-0 rounded-sm transition-all"
                    style={{
                      height: `${rawPct}%`,
                      background: `linear-gradient(180deg, ${m.color}, ${m.color}55)`,
                      boxShadow: overThreshold ? `0 0 12px ${m.color}` : undefined,
                    }}
                  />
                  {/* Threshold tick */}
                  <div
                    className="absolute inset-x-0 h-px bg-ink-300"
                    style={{ bottom: `${threshold * 100}%` }}
                    aria-label="threshold"
                  />
                  <div
                    className="absolute -right-6 font-mono text-[9px] tabular text-ink-500"
                    style={{ bottom: `calc(${threshold * 100}% - 5px)` }}
                  >
                    {threshold}
                  </div>
                </div>

                <div className="mt-3 text-center">
                  <div className="font-display text-[22px] font-light tabular" style={{ color: m.color }}>
                    {num(m.raw)}
                  </div>
                  <div className="font-mono text-[10px] uppercase tracking-[0.16em] text-ink-500">
                    +{num(contribution)}
                  </div>
                </div>

                <div className="mt-3 text-center font-mono text-[10.5px] leading-[1.4] text-ink-500">
                  {m.evidence}
                </div>
              </div>
            )
          })}
        </div>

        {/* Aggregate readout */}
        <div className="mt-6 border-t border-edge pt-4 flex items-center justify-end gap-3 font-mono text-[12px] tabular">
          <span className="eyebrow">Σ weighted</span>
          <span className="text-ink-100">{num(totalContribution)}</span>
          {showAi && ai?.bump !== undefined && (
            <>
              <span className="text-ink-500">+ ai_footprint</span>
              <span className="text-sig-red">{num(ai.bump)}</span>
            </>
          )}
          <span className="text-ink-500">=</span>
          <span className="text-sig-red font-semibold text-[15px]">{f.fraud_score.toFixed(3)}</span>
        </div>
      </div>

      {showAi && (
        <div className="mt-4 panel border-l-4 border-l-sig-red p-5">
          <div className="mb-2 flex items-center gap-2">
            <span className="led bad" />
            <span className="eyebrow text-sig-red">AI-footprint rule fired</span>
          </div>
          <p className="max-w-2xl text-[13.5px] leading-[1.6] text-ink-300">
            Post-sum bump for the AI-generation fingerprint. Images with no camera metadata,
            no reference-DB match, and no usable ELA signal. Each individually stays under threshold;
            together they tell.
          </p>

          <div className="mt-4 grid gap-4 md:grid-cols-2">
            <ul className="space-y-1.5">
              {[
                ['NO_EXIF flag present', !!ai?.conditions_met?.no_exif],
                ['pHash score = 0', !!ai?.conditions_met?.phash_zero],
                [`ELA = 0 or PNG (${ai?.file_extension ?? '?'})`, !!ai?.conditions_met?.ela_zero_or_png],
              ].map(([label, met]) => (
                <li key={String(label)} className="flex items-baseline justify-between panel-lite px-3 py-1.5">
                  <span className="font-display text-[13px] text-ink-100">{String(label)}</span>
                  <span
                    className="font-mono text-[10px] uppercase tracking-[0.16em]"
                    style={{ color: met ? 'var(--color-sig-green)' : 'var(--color-ink-500)' }}
                  >
                    {met ? '✓ met' : '✗ not met'}
                  </span>
                </li>
              ))}
            </ul>

            <dl className="space-y-1.5 font-mono text-[12px] tabular">
              <div className="flex items-baseline justify-between panel-lite px-3 py-1.5">
                <dt className="eyebrow">Weighted sum</dt>
                <dd className="text-ink-100">{num(weightedSum)}</dd>
              </div>
              <div className="flex items-baseline justify-between panel-lite px-3 py-1.5">
                <dt className="eyebrow">AI-footprint bump</dt>
                <dd className="text-sig-red">+{num(ai?.bump ?? 0)}</dd>
              </div>
              <div className="flex items-baseline justify-between panel-lite px-3 py-1.5 font-semibold">
                <dt className="eyebrow">Final</dt>
                <dd className="text-sig-red text-[14px]">{f.fraud_score.toFixed(3)}</dd>
              </div>
            </dl>
          </div>
        </div>
      )}
    </Section>
  )
}
