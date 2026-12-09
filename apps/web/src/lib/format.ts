/** 12.384 or 1:02.384 */
export function formatTime(ms: number | null | undefined, digits = 3): string {
  if (ms == null) return 'DNF'
  if (!Number.isFinite(ms)) return '—'
  const total = Math.max(0, ms) / 1000
  const m = Math.floor(total / 60)
  const s = total - m * 60
  const sec = s.toFixed(digits)
  return m > 0 ? `${m}:${sec.padStart(digits + 3, '0')}` : sec
}

export const formatTps = (tps: number | null | undefined) => (tps == null ? '—' : tps.toFixed(2))

export function formatDate(iso: string) {
  const d = new Date(iso)
  return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
}
