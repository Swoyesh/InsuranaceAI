import { clsx } from 'clsx'
import type { ReactNode } from 'react'

interface SectionProps {
  index?: number
  title: string
  eyebrow?: string
  intro?: ReactNode
  children: ReactNode
  className?: string
  accent?: 'cyan' | 'red' | 'amber' | 'green'
}

const accentColor: Record<NonNullable<SectionProps['accent']>, string> = {
  cyan:  'var(--color-sig-cyan)',
  red:   'var(--color-sig-red)',
  amber: 'var(--color-sig-amber)',
  green: 'var(--color-sig-green)',
}

export function Section({ index, title, eyebrow, intro, children, className, accent = 'red' }: SectionProps) {
  return (
    <section className={clsx('relative pt-9 pb-2', className)}>
      <div className="mb-6 flex items-center gap-3">
        {index !== undefined && (
          <span
            className="font-mono text-[10.5px] uppercase tracking-[0.2em]"
            style={{ color: accentColor[accent] }}
          >
            § {String(index).padStart(2, '0')}
          </span>
        )}
        {eyebrow && <span className="eyebrow">· {eyebrow}</span>}
        <div className="h-px flex-1 bg-edge" />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[220px_1fr]">
        <aside className="lg:sticky lg:top-6 lg:self-start">
          <h2 className="font-display text-[22px] font-light leading-[1.15] tracking-[-0.01em] text-ink-100 md:text-[26px]">
            {title}
          </h2>
          {intro && (
            <p className="mt-3 text-[13px] leading-[1.6] text-ink-300">
              {intro}
            </p>
          )}
        </aside>

        <div>{children}</div>
      </div>
    </section>
  )
}
