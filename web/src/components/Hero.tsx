const STAGES = [
  { id: 'S1', name: 'Classify' },
  { id: 'S2', name: 'Segment' },
  { id: 'S3', name: 'Severity' },
  { id: 'S4', name: 'Merge' },
  { id: 'S5', name: 'Cost' },
  { id: 'S6', name: 'Fraud' },
]

export function Hero() {
  return (
    <header className="relative pt-16 pb-10 md:pt-24 md:pb-16">
      <div className="mx-auto max-w-3xl text-center rise">
        <div className="mb-8 inline-flex items-center gap-2 chip">
          <span className="led live" />
          Diagnostic instrument
        </div>

        <h1 className="font-display text-[54px] font-light leading-[1] tracking-[-0.025em] text-ink-100 md:text-[92px]">
          See the damage.
          <br />
          <span className="text-sig-cyan">Cost the claim.</span>
        </h1>

        <p className="mx-auto mt-8 max-w-xl text-[15.5px] leading-[1.7] text-ink-300">
          Upload a photo of a damaged car and get a full claim in under a minute —
          segmentation, damage type, severity, deduplicated panels, repair cost with an
          uncertainty band, and a fraud audit. Every number is traceable back to the pixels.
        </p>

        <div className="mt-10">
          <a
            href="#input"
            className="group inline-flex items-center gap-2 bg-ink-100 px-6 py-3 font-mono text-[11px] uppercase tracking-[0.28em] text-panel transition hover:bg-sig-cyan"
          >
            Run diagnostic
            <span aria-hidden className="transition group-hover:translate-x-1">→</span>
          </a>
        </div>
      </div>

      {/* Pipeline ribbon — quiet, single-line schematic */}
      <div className="mt-16 md:mt-24">
        <div className="mb-4 flex items-center justify-center gap-3">
          <div className="h-px w-8 bg-edge" />
          <span className="font-mono text-[10px] uppercase tracking-[0.28em] text-ink-500">
            Pipeline · six stages
          </span>
          <div className="h-px w-8 bg-edge" />
        </div>
        <div className="flex flex-wrap items-center justify-center gap-x-2 gap-y-3">
          {STAGES.map((s, i) => (
            <span key={s.id} className="flex items-center gap-2">
              <span className="inline-flex items-baseline gap-2 font-mono text-[11px] text-ink-300">
                <span className="text-sig-cyan tabular">{s.id}</span>
                <span>{s.name}</span>
              </span>
              {i < STAGES.length - 1 && (
                <span className="text-ink-700 text-[13px]" aria-hidden>·</span>
              )}
            </span>
          ))}
        </div>
      </div>

      <div className="mt-16 rule" />
    </header>
  )
}
