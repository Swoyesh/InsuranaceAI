import type { PipelineResult } from '../types/pipeline'
import { Section } from './ui/Section'
import { num } from '../lib/format'

interface Gate {
  label: string
  value: number
  threshold: number
  passed: boolean
  comparator: '>' | '≥'
  precision: number
}

export function SeverityOverride({ data }: { data: PipelineResult }) {
  const o = data.aggregate_severity_override
  if (!o?.applied) return null

  const gates: Gate[] = [
    { label: 'Aggregate damaged fraction', value: o.aggregate_frac ?? 0, threshold: o.area_threshold ?? 0.15, passed: !!o.gates_passed?.area, comparator: '>', precision: 3 },
    { label: 'Unique panels', value: o.unique_panels ?? 0, threshold: o.panel_threshold ?? 5, passed: !!o.gates_passed?.panels, comparator: '≥', precision: 0 },
    { label: 'Mean S1 confidence', value: o.avg_stage1_conf ?? 0, threshold: o.confidence_threshold ?? 0.6, passed: !!o.gates_passed?.confidence, comparator: '≥', precision: 3 },
  ]

  const instances = data.instances ?? []
  const promoted = (o.promoted_indices ?? [])
    .map((idx) => ({ idx, inst: instances[idx] }))
    .filter((x) => x.inst)

  return (
    <Section
      index={3}
      eyebrow="Contested"
      accent="amber"
      title="Aggregate severity override."
      intro="Per-instance severity can miss catastrophic damage spread across medium regions. The override fires only when all three gates pass."
    >
      <div className="panel p-5">
        <div className="grid gap-4">
          {gates.map((g) => {
            const pct = Math.min(1.2, g.value / (g.threshold || 1))
            const barWidth = `${Math.min(100, pct * 100)}%`
            const thresholdPos = Math.min(100, (g.threshold / (g.threshold * 1.2 || 1)) * 100)
            return (
              <div key={g.label} className="grid grid-cols-1 gap-2 md:grid-cols-[1fr_200px]">
                <div>
                  <div className="mb-1.5 flex items-baseline justify-between gap-3">
                    <div className="flex items-center gap-2">
                      <span className={`led ${g.passed ? 'done' : 'bad'}`} />
                      <span className="font-display text-[14px] text-ink-100">{g.label}</span>
                    </div>
                    <span className="font-mono text-[10.5px] uppercase tracking-[0.16em]" style={{ color: g.passed ? 'var(--color-sig-green)' : 'var(--color-sig-red)' }}>
                      {g.passed ? '✓ pass' : '✗ fail'}
                    </span>
                  </div>
                  <div className="relative h-2 rounded-sm bg-panel-2 border border-edge">
                    <div
                      className="absolute inset-y-0 left-0 rounded-sm"
                      style={{
                        width: barWidth,
                        background: g.passed ? 'var(--color-sig-green)' : 'var(--color-sig-red)',
                        boxShadow: g.passed ? '0 0 6px rgba(62,226,143,0.5)' : '0 0 6px rgba(255,77,74,0.5)',
                      }}
                    />
                    <div
                      className="absolute -inset-y-1 w-px bg-ink-300"
                      style={{ left: `${thresholdPos}%` }}
                      aria-label="threshold marker"
                    />
                  </div>
                </div>
                <div className="flex items-baseline justify-between font-mono text-[11px] tabular md:justify-end md:gap-4">
                  <span className="text-ink-100">{g.precision > 0 ? num(g.value, g.precision) : g.value.toFixed(0)}</span>
                  <span className="text-ink-500">
                    {g.comparator} {g.precision > 0 ? g.threshold.toFixed(g.precision) : g.threshold.toFixed(0)}
                  </span>
                </div>
              </div>
            )
          })}
        </div>
      </div>

      {promoted.length > 0 && (
        <div className="mt-4 panel border-l-4 border-l-sig-amber p-4">
          <div className="mb-2 flex items-center gap-2">
            <span className="led warn" />
            <span className="eyebrow text-sig-amber">Promoted to severity 4</span>
          </div>
          <ul className="space-y-1 font-mono text-[12px] text-ink-100 tabular">
            {promoted.map(({ idx, inst }) => (
              <li key={idx}>
                <span className="text-sig-amber">#{String(idx).padStart(2, '0')}</span>
                {' · '}
                {data.combined && inst.source_image ? (
                  <><span className="text-ink-500">{inst.source_image}</span>{' · '}</>
                ) : null}
                <span className="font-sans font-medium">{inst.yolo_class}</span>
                {' on panel '}
                <span className="text-ink-500">#{inst.panel_group_id}</span>
                {' — sev '}
                <span className="text-ink-500">{inst.severity_original}</span>
                <span className="mx-1 text-ink-500">→</span>
                <span className="text-sig-amber font-semibold">4</span>
              </li>
            ))}
          </ul>
          {o.rule && <div className="mt-2 font-mono text-[11px] text-ink-500">{o.rule}</div>}
        </div>
      )}
    </Section>
  )
}
