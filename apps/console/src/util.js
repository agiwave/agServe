export function fmtInt(n) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return '0'
  return Number(n).toLocaleString('zh-CN')
}

export function fmtNum(n, digits = 1) {
  const v = Number(n || 0)
  if (!Number.isFinite(v)) return '0'
  if (Math.abs(v) >= 1000) return `${(v / 1000).toFixed(1)}k`
  return v.toFixed(digits)
}

export function fmtMs(ms) {
  const v = Number(ms || 0)
  if (!Number.isFinite(v) || v <= 0) return '0 ms'
  if (v < 1000) return `${v.toFixed(v < 10 ? 1 : 0)} ms`
  return `${(v / 1000).toFixed(2)} s`
}

export function fmtDuration(seconds) {
  let s = Math.max(0, Math.floor(Number(seconds || 0)))
  const d = Math.floor(s / 86400)
  s -= d * 86400
  const h = Math.floor(s / 3600)
  s -= h * 3600
  const m = Math.floor(s / 60)
  s -= m * 60
  if (d > 0) return `${d}d ${h}h ${m}m`
  if (h > 0) return `${h}h ${m}m ${s}s`
  if (m > 0) return `${m}m ${s}s`
  return `${s}s`
}

export function fmtBytes(n) {
  const v = Number(n || 0)
  if (v < 1024) return `${v} B`
  if (v < 1024 ** 2) return `${(v / 1024).toFixed(1)} KB`
  if (v < 1024 ** 3) return `${(v / 1024 ** 2).toFixed(1)} MB`
  return `${(v / 1024 ** 3).toFixed(2)} GB`
}

export function fmtClock(ms) {
  if (!ms) return '—'
  const d = new Date(Number(ms))
  if (Number.isNaN(d.getTime())) return '—'
  return d.toLocaleTimeString('zh-CN', { hour12: false })
}

export function fmtDateTime(input) {
  if (!input) return '—'
  const d = typeof input === 'number' ? new Date(input) : new Date(input)
  if (Number.isNaN(d.getTime())) return '—'
  return d.toLocaleString('zh-CN', { hour12: false })
}

export function pct(n, digits = 1) {
  const v = Number(n || 0)
  if (!Number.isFinite(v)) return '0%'
  return `${(v * 100).toFixed(digits)}%`
}
