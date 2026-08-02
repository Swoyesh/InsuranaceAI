import { clsx } from 'clsx'
import type { ReactNode } from 'react'

type Tone = 'ok' | 'warn' | 'bad' | 'neutral' | 'brand' | 'info'

const toneClass: Record<Tone, string> = {
  ok:      'text-sig-green ring-sig-green/40 bg-sig-green/10',
  warn:    'text-sig-amber ring-sig-amber/45 bg-sig-amber/10',
  bad:     'text-sig-red ring-sig-red/50 bg-sig-red/10',
  neutral: 'text-ink-300 ring-edge bg-panel-2',
  brand:   'text-sig-cyan ring-sig-cyan/40 bg-sig-cyan/10',
  info:    'text-sig-cyan ring-sig-cyan/40 bg-sig-cyan/10',
}

export function Chip({ tone = 'neutral', children }: { tone?: Tone; children: ReactNode }) {
  return (
    <span
      className={clsx(
        'inline-flex items-center gap-1 rounded-sm px-2 py-0.5 font-mono text-[10px] uppercase tracking-[0.12em] ring-1 ring-inset',
        toneClass[tone],
      )}
    >
      {children}
    </span>
  )
}
