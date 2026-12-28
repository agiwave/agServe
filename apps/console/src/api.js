const KEY_STORAGE = 'agserve.apiKey'

export function getApiKey() {
  try {
    return localStorage.getItem(KEY_STORAGE) || ''
  } catch {
    return ''
  }
}

export function setApiKey(value) {
  try {
    if (value) localStorage.setItem(KEY_STORAGE, value)
    else localStorage.removeItem(KEY_STORAGE)
  } catch {
    /* ignore */
  }
}

function authHeaders(extra = {}) {
  const headers = { ...extra }
  const key = getApiKey()
  if (key && !headers.Authorization) headers.Authorization = `Bearer ${key}`
  return headers
}

function errorMessage(payload, status) {
  if (payload && typeof payload === 'object') {
    const e = payload.error
    if (e && typeof e === 'object' && e.message) return e.message
    if (typeof e === 'string') return e
    if (payload.message) return payload.message
  }
  if (typeof payload === 'string' && payload.trim()) return payload.trim().slice(0, 240)
  return `HTTP ${status}`
}

export async function api(path, options = {}) {
  const headers = authHeaders({ ...(options.headers || {}) })
  let body = options.body
  if (body !== undefined && body !== null && typeof body !== 'string') {
    headers['Content-Type'] = headers['Content-Type'] || 'application/json'
    body = JSON.stringify(body)
  }
  const res = await fetch(path, { ...options, headers, body })
  const text = await res.text()
  let data = null
  if (text) {
    try {
      data = JSON.parse(text)
    } catch {
      data = text
    }
  }
  if (!res.ok) throw new Error(errorMessage(data, res.status))
  return data
}

export function health() {
  return api('/health')
}

export function adminOverview() {
  return api('/api/admin/overview')
}

export function adminModels() {
  return api('/api/admin/models')
}

export function loadModel(payload) {
  return api('/api/admin/models/load', { method: 'POST', body: payload })
}

export function unloadModel(id) {
  return api('/api/admin/models/unload', { method: 'POST', body: { id } })
}

export function setDefaultModel(id) {
  return api('/api/admin/models/default', { method: 'POST', body: { id } })
}

export function adminRequests(limit = 100) {
  return api(`/api/admin/requests?limit=${encodeURIComponent(limit)}`)
}

export function adminMetrics() {
  return api('/api/admin/metrics')
}

export function adminDevices() {
  return api('/api/admin/devices')
}

export function adminModules() {
  return api('/api/admin/modules')
}

export function adminConfig() {
  return api('/api/admin/config')
}

export function adminKv() {
  return api('/api/admin/kv')
}

// Streams an OpenAI-compatible chat completion. Returns an abort function.
export function streamChat(payload, handlers = {}) {
  const { onDelta, onUsage, onDone, onError } = handlers
  const controller = new AbortController()
  let closed = false

  const run = async () => {
    try {
      const res = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: authHeaders({
          'Content-Type': 'application/json',
          Accept: 'text/event-stream',
        }),
        body: JSON.stringify({ ...payload, stream: true, stream_options: { include_usage: true } }),
        signal: controller.signal,
      })
      if (!res.ok || !res.body) {
        const text = await res.text()
        let data = text
        try {
          data = JSON.parse(text)
        } catch {
          /* keep raw */
        }
        throw new Error(errorMessage(data, res.status))
      }
      const reader = res.body.getReader()
      const decoder = new TextDecoder('utf-8')
      let buffer = ''
      let finishReason = null
      let usage = null
      const processEvent = (raw) => {
        const lines = raw.split(/\r?\n/)
        for (const line of lines) {
          const trimmed = line.trim()
          if (!trimmed.startsWith('data:')) continue
          const data = trimmed.slice(5).trim()
          if (!data || data === '[DONE]') continue
          let obj
          try {
            obj = JSON.parse(data)
          } catch {
            continue
          }
          if (obj.error) throw new Error(obj.error.message || 'generation failed')
          if (obj.usage) usage = obj.usage
          const choice = obj.choices && obj.choices[0]
          if (!choice) continue
          if (choice.delta && typeof choice.delta.content === 'string' && choice.delta.content) {
            onDelta && onDelta(choice.delta.content)
          }
          if (choice.finish_reason) finishReason = choice.finish_reason
        }
      }
      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        let idx
        while ((idx = buffer.indexOf('\n\n')) >= 0) {
          const event = buffer.slice(0, idx)
          buffer = buffer.slice(idx + 2)
          processEvent(event)
        }
      }
      if (buffer.trim()) processEvent(buffer)
      if (closed) return
      closed = true
      onUsage && onUsage(usage)
      onDone && onDone({ finishReason, usage })
    } catch (err) {
      if (closed || err.name === 'AbortError') return
      closed = true
      onError && onError(err)
    }
  }

  run()
  return () => {
    if (closed) return
    closed = true
    controller.abort()
  }
}
