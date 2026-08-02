import { useState } from 'react'
import { clsx } from 'clsx'

export function RawJsonDrawer({ data }: { data: unknown }) {
  const [open, setOpen] = useState(false)
  const [copied, setCopied] = useState(false)
  const json = JSON.stringify(data, null, 2)

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(json)
      setCopied(true)
      setTimeout(() => setCopied(false), 1200)
    } catch {}
  }

  return (
    <div className="panel">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between px-5 py-3 text-left transition hover:bg-panel-2/60"
      >
        <div className="flex items-center gap-3">
          <span className={`led ${open ? 'live' : 'done'}`} />
          <span className="font-display text-[14px] font-medium text-ink-100">
            pipeline_output.json
          </span>
        </div>
        <span className="font-mono text-[10.5px] uppercase tracking-[0.22em] text-ink-500">
          {open ? '— close' : '+ open'}
        </span>
      </button>
      <div
        className={clsx(
          'grid transition-[grid-template-rows,opacity] duration-300 ease-out',
          open ? 'grid-rows-[1fr] opacity-100' : 'grid-rows-[0fr] opacity-0',
        )}
      >
        <div className="overflow-hidden">
          <div className="border-t border-edge px-5 py-4">
            <div className="mb-3 flex items-center justify-between">
              <div className="eyebrow">complete JSON</div>
              <button
                type="button"
                onClick={copy}
                className="rounded-sm border border-edge px-2.5 py-1 font-mono text-[10px] uppercase tracking-[0.18em] text-ink-300 transition hover:border-sig-cyan hover:text-sig-cyan"
              >
                {copied ? 'copied' : 'copy'}
              </button>
            </div>
            <pre className="max-h-[55vh] overflow-auto rounded-sm bg-chassis-2 border border-edge p-4 font-mono text-[11px] leading-relaxed text-ink-100">
              {json}
            </pre>
          </div>
        </div>
      </div>
    </div>
  )
}
