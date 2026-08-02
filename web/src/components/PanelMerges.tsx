import type { PipelineResult } from '../types/pipeline'
import { Section } from './ui/Section'

export function PanelMerges({ data }: { data: PipelineResult }) {
  const merges = data.panel_merges ?? []
  if (merges.length === 0) return null
  return (
    <Section
      index={6}
      eyebrow="Panel embedding · S4"
      accent="cyan"
      title="Fused detections."
      intro="Panel-embedding collapses overlapping YOLO detections when cosine similarity exceeds 0.85. Cross-image mergers turn a panel shot from multiple angles into one line item."
    >
      <div className="grid gap-2">
        {merges.map((m, i) => {
          const cos = typeof m.cosine_sim === 'number' ? m.cosine_sim : 0
          return (
            <div key={i} className="panel p-4">
              <div className="flex items-center gap-3">
                <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-ink-500 tabular">
                  {String(i + 1).padStart(2, '0')}
                </span>

                {/* KEPT node */}
                <div className="flex items-center gap-2 rounded-sm border border-sig-cyan/50 bg-sig-cyan/10 px-3 py-1.5">
                  <span className="font-mono text-[10.5px] uppercase tracking-[0.14em] text-sig-cyan">kept</span>
                  <span className="font-mono text-[12px] tabular text-ink-100">#{m.kept_index}</span>
                  <span className="text-ink-500">·</span>
                  <span className="font-display text-[13px] text-ink-100">{m.kept_class}</span>
                </div>

                {/* Arrow with cosine on it */}
                <div className="flex flex-1 items-center gap-2">
                  <div className="relative h-px flex-1 bg-edge">
                    <div
                      className="absolute inset-y-0 left-0 bg-sig-cyan"
                      style={{ width: `${cos * 100}%`, boxShadow: '0 0 4px var(--color-sig-cyan)' }}
                    />
                  </div>
                  <span className="chip">cos θ · <span className="text-sig-cyan tabular">{cos.toFixed(3)}</span></span>
                  <div className="relative h-px flex-1 bg-edge" />
                  <span className="text-ink-500 text-lg leading-none">←</span>
                </div>

                {/* MERGED node */}
                <div className="flex items-center gap-2 rounded-sm border border-edge bg-panel-2 px-3 py-1.5">
                  <span className="font-mono text-[10.5px] uppercase tracking-[0.14em] text-ink-500">merged</span>
                  <span className="font-mono text-[12px] tabular text-ink-300">#{m.merged_index}</span>
                  <span className="text-ink-500">·</span>
                  <span className="font-display text-[13px] text-ink-300">{m.merged_class}</span>
                </div>
              </div>
            </div>
          )
        })}
      </div>
    </Section>
  )
}
