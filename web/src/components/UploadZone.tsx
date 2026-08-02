import { useCallback, useRef, useState } from 'react'
import { clsx } from 'clsx'

interface UploadZoneProps {
  onSubmit: (files: File[]) => void
  disabled?: boolean
}

export function UploadZone({ onSubmit, disabled }: UploadZoneProps) {
  const [files, setFiles] = useState<File[]>([])
  const [dragActive, setDragActive] = useState(false)
  const [previews, setPreviews] = useState<Record<string, string>>({})
  const inputRef = useRef<HTMLInputElement>(null)

  const addFiles = useCallback((fl: FileList | null) => {
    if (!fl) return
    const incoming = Array.from(fl).filter((f) => f.type.startsWith('image/'))
    setFiles((prev) => {
      const byKey = new Map(prev.map((f) => [f.name + f.size, f]))
      for (const f of incoming) byKey.set(f.name + f.size, f)
      return Array.from(byKey.values())
    })
    setPreviews((prev) => {
      const next = { ...prev }
      for (const f of incoming) {
        const key = f.name + f.size
        if (!next[key]) next[key] = URL.createObjectURL(f)
      }
      return next
    })
  }, [])

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault()
      setDragActive(false)
      if (disabled) return
      addFiles(e.dataTransfer.files)
    },
    [addFiles, disabled],
  )

  const removeAt = (i: number) => setFiles((prev) => prev.filter((_, j) => j !== i))

  const submit = () => {
    if (files.length === 0 || disabled) return
    onSubmit(files)
  }

  return (
    <div className="flex flex-col gap-4">
      <div
        onDragOver={(e) => {
          e.preventDefault()
          if (!disabled) setDragActive(true)
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={onDrop}
        onClick={() => inputRef.current?.click()}
        className={clsx(
          'group relative cursor-pointer overflow-hidden panel px-6 py-10 transition',
          dragActive
            ? 'border-sig-cyan ring-2 ring-sig-cyan/40'
            : 'hover:border-edge-2',
          disabled && 'pointer-events-none opacity-60',
        )}
      >
        <div className="grid-bg absolute inset-0 opacity-30" />

        {/* corner brackets */}
        <span className="pointer-events-none absolute left-2 top-2 h-3 w-3 border-l border-t border-sig-cyan/60" />
        <span className="pointer-events-none absolute right-2 top-2 h-3 w-3 border-r border-t border-sig-cyan/60" />
        <span className="pointer-events-none absolute bottom-2 left-2 h-3 w-3 border-b border-l border-sig-cyan/60" />
        <span className="pointer-events-none absolute bottom-2 right-2 h-3 w-3 border-b border-r border-sig-cyan/60" />

        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          multiple
          className="hidden"
          onChange={(e) => addFiles(e.target.files)}
        />

        <div className="relative flex flex-col items-center text-center">
          {/* Upload icon glyph */}
          <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-full border border-edge bg-panel-2">
            <svg
              width="26"
              height="26"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              className="text-sig-cyan"
            >
              <path d="M12 16V4M12 4l-4 4M12 4l4 4" strokeLinecap="round" strokeLinejoin="round" />
              <path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" strokeLinecap="round" />
            </svg>
          </div>
          <div className="font-display text-[20px] font-medium text-ink-100">
            Drop photographs
          </div>
          <div className="mt-1 font-mono text-[10.5px] uppercase tracking-[0.2em] text-ink-500">
            or click to select · jpg · png · heic
          </div>
        </div>
      </div>

      {files.length > 0 && (
        <div className="panel-lite p-3">
          <div className="mb-2 flex items-baseline justify-between px-1">
            <div className="eyebrow">Queue · {String(files.length).padStart(2, '0')}</div>
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation()
                setFiles([])
                setPreviews({})
              }}
              className="font-mono text-[10px] uppercase tracking-[0.18em] text-ink-500 hover:text-sig-red"
            >
              clear
            </button>
          </div>
          <ul className="grid grid-cols-4 gap-2 sm:grid-cols-5">
            {files.map((f, i) => {
              const key = f.name + f.size
              const src = previews[key]
              return (
                <li key={key} className="group/thumb relative aspect-square overflow-hidden rounded border border-edge bg-panel">
                  {src && (
                    <img src={src} alt="" className="h-full w-full object-cover" />
                  )}
                  <span className="absolute left-1 top-1 rounded bg-chassis/80 px-1 py-0.5 font-mono text-[9px] tabular text-ink-300">
                    {String(i + 1).padStart(2, '0')}
                  </span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation()
                      removeAt(i)
                    }}
                    className="absolute right-1 top-1 flex h-5 w-5 items-center justify-center rounded bg-chassis/80 font-mono text-[10px] text-ink-300 opacity-0 transition hover:bg-sig-red hover:text-chassis group-hover/thumb:opacity-100"
                    aria-label="Remove"
                  >
                    ×
                  </button>
                </li>
              )
            })}
          </ul>
        </div>
      )}

      <button
        type="button"
        onClick={submit}
        disabled={disabled || files.length === 0}
        className={clsx(
          'group inline-flex items-center justify-between gap-3 px-6 py-3 transition',
          'bg-ink-100 text-panel hover:bg-sig-cyan',
          'disabled:cursor-not-allowed disabled:bg-panel-2 disabled:text-ink-700 disabled:hover:bg-panel-2',
        )}
      >
        <span className="font-mono text-[11px] uppercase tracking-[0.28em]">
          {disabled ? 'Running diagnostic…' : `Analyze ${files.length || ''} ${files.length === 1 ? 'photo' : 'photos'}`.trim()}
        </span>
        <span
          aria-hidden
          className="font-mono text-[13px] transition group-hover:translate-x-1"
        >
          →
        </span>
      </button>
    </div>
  )
}
