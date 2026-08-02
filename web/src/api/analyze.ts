import type { AnalyzeResponse } from '../types/pipeline'

export async function analyzeImages(files: File[]): Promise<AnalyzeResponse> {
  if (files.length === 0) throw new Error('no files provided')

  const form = new FormData()
  for (const f of files) form.append('images', f, f.name)

  const res = await fetch('/api/analyze', { method: 'POST', body: form })
  if (!res.ok) {
    let detail = res.statusText
    try {
      const j = await res.json()
      detail = j?.detail || detail
    } catch {}
    throw new Error(`analyze failed (${res.status}): ${detail}`)
  }
  return (await res.json()) as AnalyzeResponse
}
