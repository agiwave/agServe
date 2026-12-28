<template>
  <div class="api-view">
    <div class="card card-pad intro">
      <div>
        <h2>行业兼容接口</h2>
        <p>
          服务端在同一个端口同时提供 OpenAI、Anthropic、Ollama 三种行业接口，以及管理监控面和 Prometheus 指标。
          所有推理请求共享同一套连续批处理调度器与分页 KV 缓存。
        </p>
      </div>
      <div class="auth-box">
        <div class="field">
          <label>接口鉴权</label>
          <div class="auth-rows">
            <code>Authorization: Bearer &lt;API_KEY&gt;</code>
            <code>x-api-key: &lt;API_KEY&gt;</code>
            <code>?api_key=&lt;API_KEY&gt;</code>
          </div>
          <span class="hint-line">服务启动时传入 <code>--api-key KEY</code> 即可开启；不传则匿名可访问。</span>
        </div>
      </div>
    </div>

    <div class="tabs">
      <button v-for="t in tabs" :key="t.id" class="tab" :class="{ active: tab === t.id }" @click="tab = t.id">
        {{ t.label }}
        <span class="count">{{ t.count }}</span>
      </button>
    </div>

    <template v-if="tab === 'openai'">
      <div class="card card-pad">
        <div class="head-row">
          <h3>OpenAI 兼容接口</h3>
          <span class="pill indigo">/v1</span>
        </div>
        <div class="table-wrap">
          <table class="table">
            <thead><tr><th>方法</th><th>路径</th><th>说明</th></tr></thead>
            <tbody>
              <tr v-for="e in openaiEndpoints" :key="e.method + e.path">
                <td><span class="pill gray">{{ e.method }}</span></td>
                <td class="mono">{{ e.path }}</td>
                <td>{{ e.desc }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <CodeBlock :code="openaiChatCurl" />
      </div>
      <div class="card card-pad">
        <h3>流式响应（SSE）</h3>
        <p class="desc">传入 <code>"stream": true</code> 返回 <code>text/event-stream</code>，每个 token 为一条 <code>data: {...}</code> 事件，以 <code>data: [DONE]</code> 结束。可附加 <code>"stream_options": {"include_usage": true}</code> 获取 token 用量。</p>
        <CodeBlock :code="openaiStreamCurl" />
      </div>
    </template>

    <template v-if="tab === 'anthropic'">
      <div class="card card-pad">
        <div class="head-row">
          <h3>Anthropic 兼容接口</h3>
          <span class="pill teal">/v1/messages</span>
        </div>
        <div class="table-wrap">
          <table class="table">
            <thead><tr><th>方法</th><th>路径</th><th>说明</th></tr></thead>
            <tbody>
              <tr v-for="e in anthropicEndpoints" :key="e.method + e.path">
                <td><span class="pill gray">{{ e.method }}</span></td>
                <td class="mono">{{ e.path }}</td>
                <td>{{ e.desc }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <CodeBlock :code="anthropicCurl" />
      </div>
    </template>

    <template v-if="tab === 'ollama'">
      <div class="card card-pad">
        <div class="head-row">
          <h3>Ollama 兼容接口</h3>
          <span class="pill amber">/api</span>
        </div>
        <div class="table-wrap">
          <table class="table">
            <thead><tr><th>方法</th><th>路径</th><th>说明</th></tr></thead>
            <tbody>
              <tr v-for="e in ollamaEndpoints" :key="e.method + e.path">
                <td><span class="pill gray">{{ e.method }}</span></td>
                <td class="mono">{{ e.path }}</td>
                <td>{{ e.desc }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <CodeBlock :code="ollamaCurl" />
      </div>
    </template>

    <template v-if="tab === 'admin'">
      <div class="card card-pad">
        <div class="head-row">
          <h3>管理与监控接口</h3>
          <span class="pill green">/api/admin</span>
        </div>
        <div class="table-wrap">
          <table class="table">
            <thead><tr><th>方法</th><th>路径</th><th>说明</th></tr></thead>
            <tbody>
              <tr v-for="e in adminEndpoints" :key="e.method + e.path">
                <td><span class="pill gray">{{ e.method }}</span></td>
                <td class="mono">{{ e.path }}</td>
                <td>{{ e.desc }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
      <div class="card card-pad">
        <h3>监控与指标</h3>
        <div class="table-wrap">
          <table class="table">
            <thead><tr><th>方法</th><th>路径</th><th>说明</th></tr></thead>
            <tbody>
              <tr v-for="e in observabilityEndpoints" :key="e.method + e.path">
                <td><span class="pill gray">{{ e.method }}</span></td>
                <td class="mono">{{ e.path }}</td>
                <td>{{ e.desc }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <CodeBlock :code="adminCurl" />
      </div>
    </template>

    <div class="card card-pad">
      <h3>通用约定</h3>
      <ul class="notes">
        <li>请求体与响应体均为 JSON（UTF-8）；流式接口为 SSE 或 NDJSON（Ollama）。</li>
        <li><code>model</code> 可留空则使用默认模型；也可以传入已加载模型的 id。</li>
        <li>OpenAI 的 <code>max_tokens</code> / Anthropic 的 <code>max_tokens</code> / Ollama 的 <code>options.num_predict</code> 均对应引擎的最大生成长度。</li>
        <li>支持 <code>stop</code> 停止序列、<code>temperature</code>、<code>top_p</code>、<code>top_k</code>、<code>seed</code>。温度为 0 时为确定性贪心解码。</li>
        <li>客户端断开连接或调用取消时，服务端会取消对应推理任务并释放 KV block。</li>
        <li>管理面不会返回 API Key 原文；返回的配置均为非敏感项。</li>
      </ul>
      <div class="links">
        <a class="btn small" href="/metrics" target="_blank" rel="noreferrer">打开 /metrics</a>
        <a class="btn small" href="/api/admin/overview" target="_blank" rel="noreferrer">打开 /api/admin/overview</a>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import CodeBlock from '../components/CodeBlock.vue'

const tab = ref('openai')

const openaiEndpoints = [
  { method: 'GET', path: '/v1/models', desc: '列出已加载模型（OpenAI model 对象格式）' },
  { method: 'GET', path: '/v1/models/{id}', desc: '查询单个模型详情' },
  { method: 'POST', path: '/v1/chat/completions', desc: '对话补全，支持流式、停止序列、temperature/top_p/top_k/seed' },
  { method: 'POST', path: '/v1/completions', desc: '文本补全，支持流式' },
  { method: 'POST', path: '/v1/embeddings', desc: '返回明确的不支持错误（当前引擎聚焦文本生成）' },
]
const anthropicEndpoints = [
  { method: 'POST', path: '/v1/messages', desc: '消息接口，支持 system、流式 SSE、stop_sequences' },
  { method: 'POST', path: '/v1/messages/count_tokens', desc: '使用模型分词器统计提示词 token 数' },
]
const ollamaEndpoints = [
  { method: 'GET', path: '/api/tags', desc: '模型列表（Ollama 标签格式）' },
  { method: 'GET', path: '/api/version', desc: '服务版本' },
  { method: 'GET', path: '/api/ps', desc: '已加载模型与运行信息' },
  { method: 'POST', path: '/api/show', desc: '模型详情（包含模板、参数与结构信息）' },
  { method: 'POST', path: '/api/chat', desc: '对话接口，支持流式 NDJSON' },
  { method: 'POST', path: '/api/generate', desc: '文本生成接口，支持流式 NDJSON' },
]
const adminEndpoints = [
  { method: 'GET', path: '/api/admin/overview', desc: '概览聚合：服务、请求、模型、KV、设备、模块、历史采样' },
  { method: 'GET', path: '/api/admin/models', desc: '已加载模型 + 扫描发现的模型文件 + 目录' },
  { method: 'POST', path: '/api/admin/models/load', desc: '加载模型：{path, id?, devices?, placement?, context?, kv_blocks?, max_sequences?}' },
  { method: 'POST', path: '/api/admin/models/unload', desc: '卸载非默认模型：{id}' },
  { method: 'POST', path: '/api/admin/models/default', desc: '设置默认模型：{id}' },
  { method: 'GET', path: '/api/admin/metrics', desc: '请求统计、按模型统计、HTTP 计数、历史采样' },
  { method: 'GET', path: '/api/admin/requests?limit=N', desc: '活跃请求与最近请求记录' },
  { method: 'GET', path: '/api/admin/devices', desc: '参与推理的设备列表' },
  { method: 'GET', path: '/api/admin/modules', desc: '自注册计算模块与支持的算子' },
  { method: 'GET', path: '/api/admin/config', desc: '非敏感服务配置' },
  { method: 'GET', path: '/api/admin/kv', desc: '各模型分页 KV 缓存使用情况' },
]
const observabilityEndpoints = [
  { method: 'GET', path: '/health', desc: '健康检查：状态、版本、运行时长、已加载模型' },
  { method: 'GET', path: '/metrics', desc: 'Prometheus 文本指标：HTTP、请求、Token、延迟、KV' },
  { method: 'GET', path: '/', desc: 'Vue 管理监控控制台（静态站点）' },
]

const tabs = [
  { id: 'openai', label: 'OpenAI', count: openaiEndpoints.length },
  { id: 'anthropic', label: 'Anthropic', count: anthropicEndpoints.length },
  { id: 'ollama', label: 'Ollama', count: ollamaEndpoints.length },
  { id: 'admin', label: '管理与监控', count: adminEndpoints.length + observabilityEndpoints.length },
]

const base = typeof location !== 'undefined' ? location.origin : 'http://127.0.0.1:8080'
const model = 'qwen2.5-0.5b-instruct-q4_k_m'

const openaiChatCurl = `curl ${base}/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer $AGSERVE_API_KEY" \\
  -d '{
    "model": "${model}",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "你好，请用一句话介绍你自己。"}
    ],
    "temperature": 0,
    "max_tokens": 64
  }'`

const openaiStreamCurl = `curl -N ${base}/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${model}",
    "stream": true,
    "stream_options": {"include_usage": true},
    "messages": [{"role": "user", "content": "用一句话解释 KV 缓存"}],
    "max_tokens": 64
  }'

# data: {"choices":[{"delta":{"content":"分页"}}]}
# ...
# data: {"choices":[],"usage":{"prompt_tokens":14,"completion_tokens":18,"total_tokens":32}}
# data: [DONE]`

const anthropicCurl = `curl ${base}/v1/messages \\
  -H "Content-Type: application/json" \\
  -H "x-api-key: $AGSERVE_API_KEY" \\
  -H "anthropic-version: 2023-06-01" \\
  -d '{
    "model": "${model}",
    "max_tokens": 64,
    "system": "You are a concise assistant.",
    "messages": [{"role": "user", "content": "Name one planet."}]
  }'`

const ollamaCurl = `curl ${base}/api/chat -d '{
  "model": "${model}",
  "stream": false,
  "messages": [{"role": "user", "content": "你好"}],
  "options": {"temperature": 0, "num_predict": 32}
}'`

const adminCurl = `# 查看全部已加载模型
curl ${base}/api/admin/models

# 在运行中加载一个模型
curl ${base}/api/admin/models/load \\
  -H "Content-Type: application/json" \\
  -d '{"path": "models/qwen2.5-0.5b-instruct-q4_k_m.gguf", "placement": "single"}'

# Prometheus 指标
curl ${base}/metrics`
</script>

<style scoped>
.api-view {
  display: flex;
  flex-direction: column;
  gap: 16px;
}
h2 {
  margin: 0 0 4px;
  font-size: 16px;
}
h3 {
  margin: 0 0 10px;
  font-size: 14px;
  font-weight: 650;
}
p {
  margin: 0;
  color: var(--muted);
  font-size: 12.5px;
  line-height: 1.7;
}
p code,
li code,
.hint-line code {
  background: var(--bg-soft);
  padding: 1px 5px;
  border-radius: 5px;
  font-size: 11.5px;
  color: var(--ink-2);
}
.intro {
  display: grid;
  grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr);
  gap: 24px;
  align-items: center;
}
.auth-rows {
  display: flex;
  flex-direction: column;
  gap: 5px;
  margin: 2px 0 4px;
}
.auth-rows code {
  background: var(--panel-2);
  border: 1px solid var(--line);
  border-radius: 7px;
  padding: 5px 8px;
  font-size: 11.5px;
}
.hint-line {
  font-size: 11.5px;
  color: var(--muted);
}
.tabs {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.tab {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 8px 14px;
  border-radius: 10px;
  border: 1px solid var(--line);
  background: var(--panel);
  color: var(--ink-2);
  font-size: 13px;
  font-weight: 550;
}
.tab:hover {
  border-color: var(--line-strong);
}
.tab.active {
  background: var(--ink);
  border-color: var(--ink);
  color: #f8fafc;
}
.tab .count {
  font-size: 11px;
  font-family: var(--mono);
  padding: 0 5px;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.2);
}
.tab.active .count {
  background: rgba(255, 255, 255, 0.16);
}
.head-row {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}
.head-row h3 {
  margin: 0;
}
.desc {
  margin-bottom: 10px;
}
.notes {
  margin: 0;
  padding-left: 18px;
  color: var(--ink-2);
  font-size: 12.5px;
  line-height: 1.9;
}
.links {
  display: flex;
  gap: 8px;
  margin-top: 14px;
  flex-wrap: wrap;
}
@media (max-width: 900px) {
  .intro {
    grid-template-columns: 1fr;
  }
}
</style>
