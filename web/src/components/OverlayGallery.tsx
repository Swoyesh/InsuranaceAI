import { useState } from 'react'
import { clsx } from 'clsx'

export function OverlayGallery({ overlays }: { overlays: string[] }) {
  const [selected, setSelected] = useState(0)
  if (!overlays || overlays.length === 0) return null
  const current = overlays[Math.min(selected, overlays.length - 1)]
  const plateNo = String(selected + 1).padStart(2, '0')
  return (
    <div className="flex flex-col gap-2">
      <figure className="panel relative overflow-hidden">
        {/* corner brackets */}
        <span className="pointer-events-none absolute left-2 top-2 h-3 w-3 border-l border-t border-sig-cyan/60 z-10" />
        <span className="pointer-events-none absolute right-2 top-2 h-3 w-3 border-r border-t border-sig-cyan/60 z-10" />
        <span className="pointer-events-none absolute bottom-2 left-2 h-3 w-3 border-b border-l border-sig-cyan/60 z-10" />
        <span className="pointer-events-none absolute bottom-2 right-2 h-3 w-3 border-b border-r border-sig-cyan/60 z-10" />

        <img
          src={current}
          alt={`evidence plate ${plateNo}`}
          className="block max-h-[480px] w-full object-contain bg-chassis-2"
        />

        {/* overlay label */}
        <div className="absolute left-3 top-3 z-10 flex items-center gap-2 rounded-sm bg-chassis/85 px-2 py-1 backdrop-blur">
          <span className="led live" />
          <span className="font-mono text-[10px] uppercase tracking-[0.22em] text-ink-100">
            Plate {plateNo} · {selected + 1}/{overlays.length}
          </span>
        </div>
      </figure>

      {overlays.length > 1 && (
        <div className="flex gap-2 overflow-x-auto pb-1">
          {overlays.map((src, i) => (
            <button
              key={src + i}
              type="button"
              onClick={() => setSelected(i)}
              className={clsx(
                'group relative shrink-0 overflow-hidden rounded-sm border transition',
                i === selected
                  ? 'border-sig-cyan ring-1 ring-sig-cyan/40'
                  : 'border-edge hover:border-edge-2',
              )}
            >
              <img src={src} alt="" className="block h-16 w-24 object-cover" />
              <span className="absolute inset-x-0 bottom-0 bg-chassis/85 py-0.5 text-center font-mono text-[9px] uppercase tracking-[0.14em] text-ink-100">
                {String(i + 1).padStart(2, '0')}
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
