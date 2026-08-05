import { useState } from 'react'
import { analyzeImages } from './api/analyze'
import type { AnalyzeResponse } from './types/pipeline'
import { Hero } from './components/Hero'
import { UploadZone } from './components/UploadZone'
import { StageProgress } from './components/StageProgress'
import { OverlayGallery } from './components/OverlayGallery'
import { OverviewCard } from './components/OverviewCard'
import { DamageBreakdown } from './components/DamageBreakdown'
import { SeverityOverride } from './components/SeverityOverride'
import { CostExplainer } from './components/CostExplainer'
import { PanelMerges } from './components/PanelMerges'
import { VehicleConsistency } from './components/VehicleConsistency'
import { FraudAudit } from './components/FraudAudit'
import { RawJsonDrawer } from './components/RawJsonDrawer'

type Status = 'idle' | 'analyzing' | 'done' | 'error'

export default function App() {
  const [status, setStatus] = useState<Status>('idle')
  const [result, setResult] = useState<AnalyzeResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function runAnalysis(files: File[]) {
    setStatus('analyzing')
    setError(null)
    try {
      const res = await analyzeImages(files)
      setResult(res)
      setStatus('done')
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setStatus('error')
    }
  }

  // Simulated ~5 sec pipeline delay so the StageProgress LED bar actually gets to shine.
  async function runDemo(slug: 'heavy' | 'minor' | 'multi') {
    setStatus('analyzing')
    setError(null)
    try {
      const [jsonRes] = await Promise.all([
        fetch(`${import.meta.env.BASE_URL}demo/${slug}.json`).then((r) => r.json()),
        new Promise((resolve) => setTimeout(resolve, 5000)),
      ])
      const base = import.meta.env.BASE_URL
      // Multi-image demo has N overlays saved as <slug>_overlay_0.jpg … _N.jpg.
      // Single-image demos still use the legacy <slug>_overlay.jpg path.
      const overlays: string[] =
        slug === 'multi'
          ? Array.from({ length: jsonRes.image_count ?? 1 }, (_, i) => `${base}demo/${slug}_overlay_${i}.jpg`)
          : [`${base}demo/${slug}_overlay.jpg`]
      setResult({ data: jsonRes, overlays })
      setStatus('done')
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setStatus('error')
    }
  }

  return (
    <div className="relative mx-auto max-w-[1280px] px-6 md:px-10">
      <Hero />

      {/* INTAKE */}
      <section id="input" className="pt-6 pb-2">
        <div className="grid gap-6 lg:grid-cols-[1fr_1fr]">
          {/* Left column: upload */}
          <div>
            <div className="mb-3 flex items-center gap-3">
              <span className="section-marker">§ 00 · Intake</span>
              <div className="h-px flex-1 bg-edge" />
            </div>
            <h2 className="mb-4 font-display text-[26px] font-light leading-[1.1] tracking-[-0.01em] text-ink-100 md:text-[30px]">
              Upload the car photo.
            </h2>
            <p className="mb-6 max-w-md text-[14px] leading-[1.65] text-ink-300">
              One photo is enough. If you upload multiple angles of the same car, they're
              merged into one claim — the same panel photographed twice is counted once.
            </p>
            <UploadZone onSubmit={runAnalysis} disabled={status === 'analyzing'} />

            {/* Demo buttons — hosted mode fallback */}
            <div className="mt-5 rounded border border-sig-cyan/30 bg-sig-cyan/[0.04] p-4">
              <div className="mb-2 flex items-center gap-2">
                <span className="led live" />
                <span className="font-mono text-[11px] uppercase tracking-[0.22em] text-sig-cyan">
                  or try a live demo
                </span>
              </div>
              <p className="mb-3 text-[12.5px] leading-[1.55] text-ink-300">
                No backend required — real pipeline output on three sample cases.
              </p>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => runDemo('heavy')}
                  disabled={status === 'analyzing'}
                  className="rounded border border-edge bg-panel px-3 py-1.5 font-mono text-[10.5px] uppercase tracking-[0.14em] text-ink-300 transition hover:border-sig-cyan hover:text-sig-cyan disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Heavy damage
                </button>
                <button
                  type="button"
                  onClick={() => runDemo('minor')}
                  disabled={status === 'analyzing'}
                  className="rounded border border-edge bg-panel px-3 py-1.5 font-mono text-[10.5px] uppercase tracking-[0.14em] text-ink-300 transition hover:border-sig-cyan hover:text-sig-cyan disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Minor damage
                </button>
                <button
                  type="button"
                  onClick={() => runDemo('multi')}
                  disabled={status === 'analyzing'}
                  className="rounded border border-edge bg-panel px-3 py-1.5 font-mono text-[10.5px] uppercase tracking-[0.14em] text-ink-300 transition hover:border-sig-cyan hover:text-sig-cyan disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Multi-angle claim
                </button>
              </div>

              <div className="mt-4 flex items-center gap-3">
                <div className="h-px flex-1 bg-sig-cyan/20" />
                <span className="font-mono text-[10px] uppercase tracking-[0.22em] text-sig-cyan/80">
                  or watch it run
                </span>
                <div className="h-px flex-1 bg-sig-cyan/20" />
              </div>

              <div className="mt-3 grid gap-3 sm:grid-cols-2">
                <figure>
                  <video
                    controls
                    preload="none"
                    poster={`${import.meta.env.BASE_URL}videos/poster_single.jpg`}
                    className="w-full rounded border border-edge bg-chassis-2"
                  >
                    <source src={`${import.meta.env.BASE_URL}videos/full_single_car.mp4`} type="video/mp4" />
                  </video>
                  <figcaption className="mt-1.5 font-mono text-[10px] uppercase tracking-[0.14em] text-ink-500">
                    Single-photo · full pipeline
                  </figcaption>
                </figure>
                <figure>
                  <video
                    controls
                    preload="none"
                    poster={`${import.meta.env.BASE_URL}videos/poster_multi.png`}
                    className="w-full rounded border border-edge bg-chassis-2"
                  >
                    <source src={`${import.meta.env.BASE_URL}videos/different_cars.mp4`} type="video/mp4" />
                  </video>
                  <figcaption className="mt-1.5 font-mono text-[10px] uppercase tracking-[0.14em] text-ink-500">
                    Two different cars · fraud rejection
                  </figcaption>
                </figure>
              </div>
            </div>
          </div>

          {/* Right column: live status */}
          <div className="min-h-[280px]">
            {status === 'idle' && !result && <StatePlaceholder />}
            {(status === 'analyzing' || (status === 'done' && !result)) && (
              <StageProgress active={status === 'analyzing'} done={false} />
            )}
            {status === 'error' && <StateError message={error ?? 'unknown error'} onDemo={runDemo} />}
            {status === 'done' && result && (
              <div className="grid gap-4">
                <StageProgress active={false} done={true} />
                {result.overlays && result.overlays.length > 0 && (
                  <div>
                    <div className="eyebrow mb-2">Evidence · {result.overlays.length} overlay{result.overlays.length > 1 ? 's' : ''}</div>
                    <OverlayGallery overlays={result.overlays} />
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </section>

      {/* RESULTS */}
      {status === 'done' && result && (
        <div className="rise mt-6">
          <OverviewCard data={result.data} />
          <DamageBreakdown data={result.data} />
          <SeverityOverride data={result.data} />
          <CostExplainer data={result.data} />
          <PanelMerges data={result.data} />
          <VehicleConsistency data={result.data} />
          <FraudAudit data={result.data} />
          <section className="pt-9 pb-16">
            <div className="mb-4 flex items-center gap-3">
              <span className="section-marker">§ 08 · Appendix</span>
              <div className="h-px flex-1 bg-edge" />
            </div>
            <h2 className="mb-3 font-display text-[26px] font-light leading-[1.1] tracking-[-0.01em] text-ink-100">
              Raw transcript
            </h2>
            <p className="mb-6 max-w-2xl text-[14px] leading-[1.65] text-ink-300">
              The complete pipeline JSON. Every panel above is a projection of this document.
            </p>
            <RawJsonDrawer data={result.data} />
          </section>
        </div>
      )}

      <footer className="mt-4 border-t border-edge pt-6 pb-10">
        <div className="flex flex-col justify-between gap-2 font-mono text-[10px] uppercase tracking-[0.22em] text-ink-500 sm:flex-row">
          <span>Six-stage pipeline · CarDD-trained</span>
          <span>Fraud head: EXIF · pHash · ELA</span>
          <span>© Swoyesh Shrestha · Portfolio instrument</span>
        </div>
      </footer>
    </div>
  )
}

function StatePlaceholder() {
  return (
    <div className="panel relative overflow-hidden p-6">
      <div className="grid-bg absolute inset-0 opacity-40" />
      <div className="relative">
        <div className="mb-2 flex items-center gap-2">
          <span className="led idle" />
          <span className="font-mono text-[10.5px] uppercase tracking-[0.22em] text-ink-500">
            Waiting for photo
          </span>
        </div>
        <div className="mt-6 font-display text-[20px] font-light leading-tight text-ink-100">
          Drop a car photo on the left to begin.
        </div>
        <div className="mt-3 text-[13.5px] leading-relaxed text-ink-300">
          Cold start reloads models S1 · S2 · S4 · S6. Expect 15–30 seconds on CPU. You'll
          see stage-by-stage progress here.
        </div>

        <div className="mt-6 grid grid-cols-3 gap-2 text-[10px] font-mono">
          {['S1 Classify', 'S2 Segment', 'S3 Severity', 'S4 Merge', 'S5 Cost', 'S6 Fraud'].map((s) => (
            <div key={s} className="flex items-center gap-2 rounded-sm border border-edge bg-panel-2 px-2 py-1.5 text-ink-500">
              <span className="led idle" />
              <span className="truncate">{s}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

function StateError({ message, onDemo }: { message: string; onDemo: (slug: 'heavy' | 'minor' | 'multi') => void }) {
  // Backend unreachable in the hosted build → nudge users toward the demo cases.
  const looksNetwork =
    /404|failed to fetch|networkerror|network error|econnrefused|load failed/i.test(message)

  return (
    <div className="panel border-sig-red/60 p-5">
      <div className="mb-2 flex items-center gap-2">
        <span className="led bad" />
        <span className="font-mono text-[10.5px] uppercase tracking-[0.22em] text-sig-red">
          Analysis failed
        </span>
      </div>
      <pre className="mb-4 overflow-auto whitespace-pre-wrap font-mono text-[11.5px] leading-relaxed text-ink-100">
        {message}
      </pre>

      {looksNetwork && (
        <div className="rounded border border-sig-cyan/40 bg-sig-cyan/[0.06] p-4">
          <div className="mb-2 flex items-center gap-2">
            <span className="led live" />
            <span className="font-mono text-[11px] uppercase tracking-[0.22em] text-sig-cyan">
              Backend unavailable — try a demo case
            </span>
          </div>
          <p className="mb-3 text-[12.5px] leading-[1.55] text-ink-300">
            The live pipeline isn't running on this environment. These three sample runs use real model output.
          </p>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => onDemo('heavy')}
              className="rounded border border-edge bg-panel px-3 py-1.5 font-mono text-[10.5px] uppercase tracking-[0.14em] text-ink-300 transition hover:border-sig-cyan hover:text-sig-cyan"
            >
              Heavy damage
            </button>
            <button
              type="button"
              onClick={() => onDemo('minor')}
              className="rounded border border-edge bg-panel px-3 py-1.5 font-mono text-[10.5px] uppercase tracking-[0.14em] text-ink-300 transition hover:border-sig-cyan hover:text-sig-cyan"
            >
              Minor damage
            </button>
            <button
              type="button"
              onClick={() => onDemo('multi')}
              className="rounded border border-edge bg-panel px-3 py-1.5 font-mono text-[10.5px] uppercase tracking-[0.14em] text-ink-300 transition hover:border-sig-cyan hover:text-sig-cyan"
            >
              Multi-angle claim
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
