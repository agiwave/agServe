<template>
  <div class="playground">
    <aside class="card card-pad settings">
      <div class="panel-title">推理参数</div>
      <div class="field">
        <label>模型</label>
        <select class="select" v-model="modelId" :disabled="streaming">
          <option v-if="!models.length" value="">（暂无已加载模型）</option>
          <option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option>
        </select>
        <span v-if="modelInfo" class="hint-line">
          {{ modelInfo.arch }} · {{ modelInfo.n_layers }} 层 · {{ modelInfo.n_heads }}/{{ modelInfo.n_kv_heads }} 头 · 上下文 {{ fmtInt(modelInfo.context_length) }}
        </span>
      </div>
      <div class="field">
        <label>系统提示词</label>
        <textarea
          class="textarea"
          rows="3"
          v-model="systemPrompt"
          :disabled="streaming"
          placeholder="You are a helpful assistant."
        ></textarea>
      </div>
      <div class="field">
        <label>Temperature <span class="hint">{{ temperature.toFixed(2) }}</span></label>
        <input type="range" min="0" max="1.5" step="0.05" v-model.number="temperature" :disabled="streaming" />
        <span class="hint-line">0 为贪心解码，输出可复现。</span>
      </div>
      <div class="field">
        <label>Top P <span class="hint">{{ topP.toFixed(2) }}</span></label>
        <input type="range" min="0.05" max="1" step="0.05" v-model.number="topP" :disabled="streaming" />
      </div>
      <div class="form-grid">
        <div class="field">
          <label>Top K</label>
          <input class="input" type="number" min="0" v-model.number="topK" :disabled="streaming" />
        </div>
        <div class="field">
          <label>最大生成长度</label>
          <input class="input" type="number" min="1" max="4096" v-model.number="maxTokens" :disabled="streaming" />
        </div>
      </div>
      <div class="field">
        <label>随机种子 <span class="hint">seed</span></label>
        <input class="input" type="number" v-model.number="seed" :disabled="streaming" />
      </div>
      <button class="btn" :disabled="streaming || !messages.length" @click="clearChat">清空对话</button>
      <div class="settings-foot muted">
        通过 <code>/v1/chat/completions</code> 流式接口生成，与外部客户端使用同一套推理链路。
      </div>
    </aside>

    <section class="card chat">
      <div class="chat-head">
        <div>
          <h2>在线体验</h2>
          <p>与已加载模型对话，实时查看流式输出与耗时统计</p>
        </div>
        <span v-if="modelId" class="tag">{{ modelId }}</span>
      </div>

      <div class="messages" ref="scrollEl">
        <div v-if="!messages.length" class="chat-empty">
          <div class="chat-empty-mark">
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
              <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
            </svg>
          </div>
          <strong>开始一段对话</strong>
          <p>消息会连同系统提示词按模型的对话模板拼接后送入推理引擎。</p>
          <div class="suggestions">
            <button
              v-for="s in suggestions"
              :key="s"
              class="suggestion"
              :disabled="!models.length || streaming"
              @click="useSuggestion(s)"
            >
              {{ s }}
            </button>
          </div>
        </div>

        <div v-for="(m, i) in messages" :key="i" class="msg" :class="m.role">
          <div class="msg-role">{{ m.role === 'user' ? '你' : '助手' }}</div>
          <div class="bubble" :class="{ error: m.error }">
            <span class="msg-text">{{ m.content }}</span><span v-if="m.streaming" class="caret"></span>
            <div v-if="m.error" class="msg-error">{{ m.error }}</div>
          </div>
          <div v-if="m.role === 'assistant' && m.stats" class="msg-stats">
            <span>首字 {{ fmtMs(m.stats.ttft) }}</span>
            <span>总耗时 {{ fmtMs(m.stats.total) }}</span>
            <span v-if="m.stats.completionTokens">输出 {{ m.stats.completionTokens }} tokens</span>
            <span v-if="m.stats.tps">{{ fmtNum(m.stats.tps) }} tok/s</span>
            <span v-if="m.stats.finishReason" class="muted">finish: {{ m.stats.finishReason }}</span>
          </div>
        </div>
      </div>

      <div v-if="!models.length" class="banner" style="margin: 0 18px 12px">
        <span>还没有已加载的模型，请先前往「模型」页面加载模型。</span>
        <button class="btn small accent" style="margin-left: auto" @click="$emit('navigate', 'models')">去加载</button>
      </div>

      <div class="composer">
        <textarea
          class="textarea composer-input"
          ref="inputEl"
          rows="2"
          v-model="input"
          :placeholder="streaming ? '正在生成…' : '输入消息，Enter 发送，Shift+Enter 换行'"
          @keydown="onKeydown"
        ></textarea>
        <button v-if="streaming" class="btn danger send-btn" @click="stop">停止</button>
        <button v-else class="btn accent send-btn" :disabled="!canSend" @click="send">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M22 2 11 13" />
            <path d="M22 2 15 22l-4-9-9-4z" />
          </svg>
          发送
        </button>
      </div>
    </section>
  </div>
</template>

<script setup>
import { computed, nextTick, ref, watch } from 'vue'
import { streamChat } from '../api.js'
import { fmtInt, fmtMs, fmtNum } from '../util.js'

const props = defineProps({
  models: { type: Array, default: () => [] },
})
defineEmits(['navigate'])

const modelId = ref('')
const systemPrompt = ref('You are a helpful assistant.')
const temperature = ref(0)
const topP = ref(0.9)
const topK = ref(40)
const maxTokens = ref(128)
const seed = ref(0)

const messages = ref([])
const input = ref('')
const streaming = ref(false)
const scrollEl = ref(null)
const inputEl = ref(null)
let abortStream = null

const suggestions = [
  '你好，请用一句话介绍你自己。',
  '用三句话解释什么是分页 KV 缓存。',
  'Write a haiku about the ocean.',
  'What is 17 * 23? Answer with the number only.',
]

const currentModel = computed(() => props.models.find((m) => m.id === modelId.value) || null)
const modelInfo = computed(() => currentModel.value?.info || null)
const canSend = computed(() => !streaming.value && input.value.trim().length > 0 && !!modelId.value && !!currentModel.value)

watch(
  () => props.models,
  (list) => {
    if (!list.length) {
      modelId.value = ''
      return
    }
    if (!list.some((m) => m.id === modelId.value)) {
      const def = list.find((m) => m.default) || list[0]
      modelId.value = def.id
    }
  },
  { immediate: true },
)

watch(
  () => [messages.value.length, messages.value[messages.value.length - 1]?.content],
  () => {
    nextTick(() => {
      if (scrollEl.value) scrollEl.value.scrollTop = scrollEl.value.scrollHeight
    })
  },
)

function useSuggestion(text) {
  input.value = text
  send()
}

function clearChat() {
  if (streaming.value) stop()
  messages.value = []
}

function onKeydown(e) {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault()
    if (canSend.value) send()
  }
}

function send() {
  if (!canSend.value) return
  const text = input.value.trim()
  input.value = ''

  const history = messages.value.map((m) => ({ role: m.role, content: m.content }))
  messages.value.push({ role: 'user', content: text })
  messages.value.push({ role: 'assistant', content: '', streaming: true, error: '', stats: null })
  const assistant = messages.value[messages.value.length - 1]
  const list = []
  if (systemPrompt.value.trim()) list.push({ role: 'system', content: systemPrompt.value.trim() })
  list.push(...history, { role: 'user', content: text })

  streaming.value = true
  const started = performance.now()
  let firstDelta = 0
  const finish = (extra = {}) => {
    const total = performance.now() - started
    assistant.streaming = false
    assistant.stats = {
      ttft: firstDelta ? firstDelta - started : total,
      total,
      completionTokens: extra.usage?.completion_tokens || 0,
      tps: extra.usage?.completion_tokens ? extra.usage.completion_tokens / (total / 1000) : 0,
      finishReason: extra.finishReason || '',
    }
    streaming.value = false
    abortStream = null
  }

  abortStream = streamChat(
    {
      model: modelId.value,
      messages: list,
      temperature: Number(temperature.value),
      top_p: Number(topP.value),
      top_k: Number(topK.value),
      max_tokens: Number(maxTokens.value) || 128,
      seed: Number(seed.value) || 0,
    },
    {
      onDelta: (delta) => {
        if (!firstDelta) firstDelta = performance.now()
        assistant.content += delta
      },
      onDone: (info) => finish(info || {}),
      onError: (err) => {
        assistant.error = err.message || String(err)
        finish({})
      },
    },
  )
}

function stop() {
  if (abortStream) {
    abortStream()
    abortStream = null
  }
  streaming.value = false
  const last = messages.value[messages.value.length - 1]
  if (last && last.streaming) {
    last.streaming = false
    if (!last.content) last.content = '（已停止生成）'
  }
}
</script>

<style scoped>
.playground {
  display: grid;
  grid-template-columns: 292px minmax(0, 1fr);
  gap: 16px;
  align-items: start;
}
.settings {
  display: flex;
  flex-direction: column;
  gap: 13px;
  position: sticky;
  top: 86px;
}
.panel-title {
  font-size: 14px;
  font-weight: 650;
}
.hint-line {
  font-size: 11px;
  color: var(--muted);
  line-height: 1.5;
}
.settings-foot {
  font-size: 11px;
  line-height: 1.6;
  border-top: 1px dashed var(--line);
  padding-top: 11px;
}
.settings-foot code {
  background: var(--bg-soft);
  padding: 1px 4px;
  border-radius: 4px;
  font-size: 10.5px;
}

.chat {
  display: flex;
  flex-direction: column;
  min-height: 640px;
  max-height: calc(100vh - 118px);
  overflow: hidden;
}
.chat-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 15px 20px 12px;
  border-bottom: 1px solid var(--line);
}
.chat-head h2 {
  margin: 0;
  font-size: 14px;
  font-weight: 650;
}
.chat-head p {
  margin: 1px 0 0;
  font-size: 12px;
  color: var(--muted);
}
.messages {
  flex: 1;
  overflow-y: auto;
  padding: 18px 20px;
  display: flex;
  flex-direction: column;
  gap: 15px;
  background: linear-gradient(180deg, #fbfcfe, #ffffff 180px);
}
.chat-empty {
  margin: auto;
  text-align: center;
  max-width: 520px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  padding: 30px 0;
}
.chat-empty-mark {
  width: 54px;
  height: 54px;
  border-radius: 16px;
  display: grid;
  place-items: center;
  background: var(--brand-soft);
  color: var(--brand);
  margin-bottom: 4px;
}
.chat-empty strong {
  font-size: 15px;
}
.chat-empty p {
  margin: 0;
  color: var(--muted);
  font-size: 12.5px;
}
.suggestions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  justify-content: center;
  margin-top: 10px;
}
.suggestion {
  border: 1px solid var(--line);
  background: var(--panel);
  border-radius: 999px;
  padding: 6px 12px;
  font-size: 12px;
  color: var(--ink-2);
  transition: border-color 0.15s ease, background 0.15s ease;
}
.suggestion:hover:not(:disabled) {
  border-color: #5eead4;
  background: #f0fdfa;
}
.suggestion:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.msg {
  display: flex;
  flex-direction: column;
  gap: 4px;
  max-width: 86%;
}
.msg.user {
  align-self: flex-end;
  align-items: flex-end;
}
.msg.assistant {
  align-self: flex-start;
}
.msg-role {
  font-size: 11px;
  color: var(--faint);
  padding: 0 4px;
}
.bubble {
  padding: 10px 13px;
  border-radius: 13px;
  font-size: 13.5px;
  line-height: 1.65;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.msg.user .bubble {
  background: var(--ink);
  color: #f8fafc;
  border-bottom-right-radius: 4px;
}
.msg.assistant .bubble {
  background: var(--panel-2);
  border: 1px solid var(--line);
  color: var(--ink);
  border-bottom-left-radius: 4px;
  min-height: 42px;
  min-width: 56px;
}
.msg.assistant .bubble.error {
  border-color: #fecdd3;
  background: #fff7f8;
}
.msg-error {
  margin-top: 6px;
  color: var(--rose);
  font-size: 12px;
}
.msg-stats {
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
  font-size: 11px;
  color: var(--muted);
  font-family: var(--mono);
  padding: 0 4px;
}

.composer {
  display: flex;
  align-items: flex-end;
  gap: 10px;
  padding: 12px 16px 14px;
  border-top: 1px solid var(--line);
  background: var(--panel);
}
.composer-input {
  min-height: 54px;
  max-height: 160px;
  resize: none;
}
.send-btn {
  height: 42px;
  padding: 0 18px;
  flex: none;
}

@media (max-width: 1040px) {
  .playground {
    grid-template-columns: 1fr;
  }
  .settings {
    position: static;
  }
  .chat {
    max-height: none;
    min-height: 520px;
  }
}
</style>
