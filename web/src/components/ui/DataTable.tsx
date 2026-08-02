import { clsx } from 'clsx'
import type { ReactNode } from 'react'

interface Column<T> {
  header: string
  cell: (row: T, i: number) => ReactNode
  align?: 'left' | 'right' | 'center'
  className?: string
}

interface DataTableProps<T> {
  columns: Column<T>[]
  rows: T[]
  emptyLabel?: string
  rowKey?: (row: T, i: number) => string | number
}

export function DataTable<T>({ columns, rows, emptyLabel = 'no rows', rowKey }: DataTableProps<T>) {
  if (rows.length === 0) {
    return <div className="font-mono text-[11px] text-ink-500">{emptyLabel}</div>
  }
  return (
    <div className="panel-lite overflow-x-auto">
      <table className="w-full border-collapse text-[13px]">
        <thead>
          <tr className="border-b border-edge text-left">
            {columns.map((c, i) => (
              <th
                key={i}
                className={clsx(
                  'px-3 py-2 font-mono text-[10px] font-medium uppercase tracking-[0.16em] text-ink-500',
                  c.align === 'right' && 'text-right',
                  c.align === 'center' && 'text-center',
                  c.className,
                )}
              >
                {c.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr
              key={rowKey ? rowKey(row, i) : i}
              className="border-b border-edge/50 text-ink-100 transition-colors last:border-b-0 hover:bg-panel-2/60"
            >
              {columns.map((c, j) => (
                <td
                  key={j}
                  className={clsx(
                    'px-3 py-2.5 align-middle',
                    c.align === 'right' && 'text-right tabular',
                    c.align === 'center' && 'text-center',
                    c.className,
                  )}
                >
                  {c.cell(row, i)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
