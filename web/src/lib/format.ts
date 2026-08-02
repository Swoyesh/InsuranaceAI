export function usd(n: number | null | undefined, digits = 0): string {
  if (n === null || n === undefined || Number.isNaN(n)) return '—'
  return '$' + n.toLocaleString('en-US', {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  })
}

export function pct(n: number | null | undefined, digits = 1): string {
  if (n === null || n === undefined || Number.isNaN(n)) return '—'
  return (n * 100).toFixed(digits) + '%'
}

export function num(n: number | null | undefined, digits = 3): string {
  if (n === null || n === undefined || Number.isNaN(n)) return '—'
  return n.toFixed(digits)
}

export function severityLabel(s: number | null | string | undefined): string {
  if (s === null || s === undefined) return 'n/a'
  const map: Record<string, string> = { '1': 'minor', '2': 'moderate', '3': 'heavy', '4': 'severe' }
  return map[String(s)] ?? String(s)
}

export function severityTone(s: number | null | string | undefined): 'ok' | 'warn' | 'bad' | 'neutral' {
  const v = Number(s)
  if (!Number.isFinite(v)) return 'neutral'
  if (v <= 1) return 'ok'
  if (v <= 2) return 'warn'
  return 'bad'
}
