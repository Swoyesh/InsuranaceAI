import { clsx } from 'clsx'
import type { PipelineResult, Instance } from '../types/pipeline'
import { Section } from './ui/Section'
import { DataTable } from './ui/DataTable'
import { Chip } from './ui/Chip'
import { usd, severityLabel, severityTone } from '../lib/format'

const CLASS_COLOR: Record<string, string> = {
  'scratch':       'var(--color-sig-cyan)',
  'dent':          'var(--color-sig-amber)',
  'crack':         'var(--color-sig-violet)',
  'lamp broken':   'var(--color-sig-red)',
  'glass shatter': 'var(--color-sig-red-2)',
  'tire flat':     'var(--color-sig-green)',
}

function SeverityBar({ severity }: { severity: number | null | string | undefined }) {
  const v = Number(severity)
  const n = Number.isFinite(v) ? Math.min(4, Math.max(0, v)) : 0
  const color = severityTone(severity) === 'bad'
    ? 'var(--color-sig-red)'
    : severityTone(severity) === 'warn'
    ? 'var(--color-sig-amber)'
    : 'var(--color-sig-green)'
  return (
    <div className="inline-flex items-center gap-0.5" aria-label={`severity ${n}/4`}>
      {[1, 2, 3, 4].map((i) => (
        <span
          key={i}
          className="h-3 w-1.5 rounded-[1px]"
          style={{
            background: i <= n ? color : 'var(--color-panel-2)',
            border: `1px solid ${i <= n ? color : 'var(--color-edge)'}`,
          }}
        />
      ))}
    </div>
  )
}

export function DamageBreakdown({ data }: { data: PipelineResult }) {
  const instances = data.instances ?? []
  if (instances.length === 0) return null
  const isCombined = !!data.combined

  // Class counts for header chips
  const classCounts: Record<string, number> = {}
  for (const inst of instances) {
    const k = String(inst.yolo_class)
    classCounts[k] = (classCounts[k] ?? 0) + 1
  }

  const columns = [
    { header: '#', cell: (_: Instance, i: number) => i, align: 'right' as const, className: 'w-10 font-mono text-[11px] text-ink-500' },
    ...(isCombined
      ? [{ header: 'Photo', cell: (r: Instance) => <code className="text-[11px] text-ink-500">{r.source_image ?? '—'}</code> }]
      : []),
    {
      header: 'Class',
      cell: (r: Instance) => (
        <div className="flex items-center gap-2">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ background: CLASS_COLOR[String(r.yolo_class)] ?? 'var(--color-ink-300)' }}
          />
          <span className="font-medium text-ink-100">{r.yolo_class}</span>
          <span className="font-mono text-[10.5px] text-ink-500 tabular">{r.yolo_conf.toFixed(2)}</span>
        </div>
      ),
    },
    {
      header: 'S1 review',
      cell: (r: Instance) => {
        const agree = r.yolo_class === r.stage1_class
        return (
          <div className="flex items-center gap-2">
            <span className="text-ink-300">{r.stage1_class}</span>
            <span className="font-mono text-[10.5px] text-ink-500 tabular">{r.stage1_prob.toFixed(2)}</span>
            {agree ? <Chip tone="ok">✓</Chip> : <Chip tone="warn">disagree</Chip>}
          </div>
        )
      },
    },
    {
      header: 'Severity',
      cell: (r: Instance) => {
        const promoted = r.severity_original !== undefined && r.severity_original !== null && r.severity_original !== r.severity
        return (
          <div className="flex items-center gap-2">
            <SeverityBar severity={r.severity} />
            <span className="font-mono text-[11px] tabular text-ink-100">
              {r.severity ?? '—'}
            </span>
            {promoted && (
              <span className="font-mono text-[10px] text-ink-500 line-through tabular">
                {r.severity_original}
              </span>
            )}
            <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-ink-500">
              {severityLabel(r.severity)}
            </span>
          </div>
        )
      },
    },
    {
      header: 'Cost',
      align: 'right' as const,
      cell: (r: Instance) => {
        const counted = r.counted_in_total !== false
        return (
          <span className={clsx('font-mono text-[12px] tabular', counted ? 'text-ink-100' : 'text-ink-500 line-through')}>
            {usd(r.estimated_cost_usd)}
          </span>
        )
      },
    },
    {
      header: 'Panel',
      cell: (r: Instance) => <code className="font-mono text-[11px] text-ink-500">#{r.panel_group_id}</code>,
    },
  ]

  const dedup = data.stage4_dedup

  return (
    <Section
      index={2}
      eyebrow="Exhibits"
      accent="red"
      title="Every detection, laid out."
      intro="What the segmenter found, what the classifier read it as, and how it's priced. Disagreements and dedup drops are flagged."
    >
      {/* Class distribution chips */}
      <div className="mb-4 flex flex-wrap items-center gap-2">
        {Object.entries(classCounts).map(([cls, count]) => (
          <span
            key={cls}
            className="inline-flex items-center gap-1.5 rounded-sm border border-edge bg-panel-2 px-2 py-1 font-mono text-[10.5px]"
          >
            <span className="h-2 w-2 rounded-full" style={{ background: CLASS_COLOR[cls] ?? 'var(--color-ink-300)' }} />
            <span className="text-ink-100">{cls}</span>
            <span className="text-ink-500 tabular">·{String(count).padStart(2, '0')}</span>
          </span>
        ))}
      </div>

      <DataTable columns={columns} rows={instances} />

      {dedup?.dropped_count ? (
        <div className="mt-6">
          <div className="mb-2 flex items-center gap-2">
            <span className="led warn" />
            <span className="eyebrow text-sig-amber">
              Stage 4 dedup · {dedup.dropped_count} dropped
            </span>
          </div>
          <p className="mb-3 max-w-3xl text-[13px] text-ink-300">
            When Stage 4 clusters multiple detections onto the same panel with the same YOLO class, they represent the same
            physical damage seen redundantly. Highest-confidence detection is kept; the rest are struck through above.
          </p>
          <DataTable
            columns={[
              { header: 'Dropped', cell: (d: NonNullable<typeof dedup.dropped>[number]) => d.dropped_index, align: 'right' },
              { header: 'Class', cell: (d) => d.dropped_class },
              { header: 'Panel', cell: (d) => <code className="font-mono text-[11px] text-ink-500">#{d.panel_group_id}</code> },
              { header: 'Kept', cell: (d) => d.kept_index, align: 'right' },
              { header: 'Reason', cell: (d) => <span className="text-[11px] text-ink-500">{d.reason}</span> },
            ]}
            rows={dedup.dropped ?? []}
          />
        </div>
      ) : null}
    </Section>
  )
}
