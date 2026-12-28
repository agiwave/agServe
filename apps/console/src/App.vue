<template>
  <div class="shell">
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-mark">
          <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
            <path d="M3 17l4.5-9 3.5 5.5L13.5 10 21 17" />
            <path d="M3 20.5h18" opacity="0.45" />
          </svg>
        </div>
        <div>
          <div class="brand-name">agServe</div>
          <div class="brand-sub">Inference Console</div>
        </div>
      </div>

      <div class="nav-label">工作台</div>
      <nav class="nav">
        <button
          v-for="item in navItems"
          :key="item.id"
          class="nav-item"
          :class="{ active: page === item.id }"
          @click="page = item.id"
        >
          <span class="nav-icon" v-html="item.icon"></span>
          {{ item.label }}
        </button>
      </nav>

      <div class="sidebar-foot">
        <div class="side-card">
          <div class="row">
            <span class="row" style="gap: 7px">
              <span class="dot" :class="connected ? 'ok' : 'bad'"></span>
              <strong>{{ connected ? '服务在线' : '连接中断' }}</strong>
            </span>
            <span class="mono">v{{ overview?.service?.version || '—' }}</span>
          </div>
          <div class="row" style="margin-top: 8px">
            <span>运行时长</span>
            <strong>{{ overview ? fmtDuration(overview.service.uptime_seconds) : '—' }}</strong>
          </div>
          <div class="row" style="margin-top: 4px">
            <span>模型 / 请求</span>
            <strong>{{ overview?.models?.length || 0 }} / {{ overview?.requests?.active || 0 }} 活跃</strong>
          </div>
        </div>
        <button class="side-btn" @click="openKeyModal">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <circle cx="7.5" cy="15.5" r="4.5" />
            <path d="M10.7 12.3 21 2m-4 4 3 3m-6-1 2 2" />
          </svg>
          {{ hasKey ? 'API Key 已配置' : '设置 API Key' }}
        </button>
      </div>
    </aside>

    <div class="main">
      <header class="topbar">
        <div>
          <h1>{{ currentPage.title }}</h1>
          <p>{{ currentPage.subtitle }}</p>
        </div>
        <div class="topbar-right">
          <span class="updated muted" v-if="lastUpdated">更新于 {{ fmtClock(lastUpdated) }}</span>
          <label class="switch" title="每 3 秒自动刷新">
            <input type="checkbox" v-model="autoRefresh" />
            <span class="slider"></span>
            <span class="switch-text">自动刷新</span>
          </label>
          <button class="btn small" :disabled="loading" @click="refresh">
            <span v-if="loading" class="spinner"></span>
            <svg v-else width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M21 12a9 9 0 1 1-2.6-6.4" />
              <path d="M21 3v6h-6" />
            </svg>
            刷新
          </button>
        </div>
      </header>

      <main class="content">
        <div v-if="error && !overview" class="banner">
          <span>无法连接服务端：{{ error }}</span>
          <button class="btn small" style="margin-left: auto" @click="refresh">重试</button>
        </div>
        <div v-else-if="error" class="banner">
          <span>刷新失败，正在显示上次数据：{{ error }}</span>
          <button class="btn small" style="margin-left: auto" @click="refresh">重试</button>
        </div>

        <OverviewView v-if="page === 'overview'" :overview="overview" @navigate="page = $event" />
        <ModelsView v-else-if="page === 'models'" :tick="tick" @changed="refresh" />
        <RequestsView v-else-if="page === 'requests'" :tick="tick" />
        <PlaygroundView v-else-if="page === 'playground'" :models="overview?.models || []" @navigate="page = $event" />
        <ApiView v-else-if="page === 'api'" />
        <SystemView v-else-if="page === 'system'" :tick="tick" />
      </main>
    </div>

    <transition name="fade">
      <div v-if="showKeyModal" class="modal-mask" @click.self="showKeyModal = false">
        <div class="modal card">
          <h3>接口鉴权</h3>
          <p class="muted">
            当服务端以 <code>--api-key</code> 启动时，控制台与管理接口需要使用相同的 Key。
            Key 仅保存在本机浏览器 localStorage 中。
          </p>
          <div class="field">
            <label>API Key</label>
            <input
              class="input"
              type="password"
              v-model.trim="keyDraft"
              placeholder="未配置（匿名访问）"
              @keydown.enter="saveKey"
            />
          </div>
          <div class="modal-actions">
            <button class="btn ghost" @click="showKeyModal = false">取消</button>
            <button class="btn danger" v-if="hasKey" @click="clearKey">清除</button>
            <button class="btn accent" @click="saveKey">保存</button>
          </div>
        </div>
      </div>
    </transition>
  </div>
</template>

<script setup>
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { adminOverview, getApiKey, setApiKey } from './api.js'
import { fmtClock, fmtDuration } from './util.js'
import ApiView from './views/ApiView.vue'
import ModelsView from './views/ModelsView.vue'
import OverviewView from './views/OverviewView.vue'
import PlaygroundView from './views/PlaygroundView.vue'
import RequestsView from './views/RequestsView.vue'
import SystemView from './views/SystemView.vue'

const icon = (paths) =>
  `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">${paths}</svg>`

const navItems = [
  {
    id: 'overview',
    label: '概览',
    title: '服务概览',
    subtitle: '推理引擎运行状态、吞吐趋势与已加载模型',
    icon: icon('<rect x="3" y="3" width="7" height="7" rx="1.5" /><rect x="14" y="3" width="7" height="7" rx="1.5" /><rect x="3" y="14" width="7" height="7" rx="1.5" /><rect x="14" y="14" width="7" height="7" rx="1.5" />'),
  },
  {
    id: 'models',
    label: '模型',
    title: '模型管理',
    subtitle: '加载、卸载模型并管理默认模型与多设备放置',
    icon: icon('<path d="M12 2 3 7l9 5 9-5-9-5Z" /><path d="m3 12 9 5 9-5" /><path d="m3 17 9 5 9-5" />'),
  },
  {
    id: 'requests',
    label: '请求',
    title: '请求监控',
    subtitle: '实时查看活跃请求与历史推理延迟、吞吐记录',
    icon: icon('<path d="M3 12h4l2-7 4 14 2-7h6" />'),
  },
  {
    id: 'playground',
    label: '在线体验',
    title: '在线体验',
    subtitle: '通过兼容接口与模型对话，观察流式输出和耗时',
    icon: icon('<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />'),
  },
  {
    id: 'api',
    label: '接口文档',
    title: '接口文档',
    subtitle: 'OpenAI / Anthropic / Ollama 兼容接口与管理监控 API',
    icon: icon('<path d="m8 6-6 6 6 6" /><path d="m16 6 6 6-6 6" />'),
  },
  {
    id: 'system',
    label: '系统',
    title: '系统信息',
    subtitle: '服务配置、KV 缓存分页池、计算设备与自注册模块',
    icon: icon('<rect x="3" y="4" width="18" height="6" rx="2" /><rect x="3" y="14" width="18" height="6" rx="2" /><path d="M7 7h.01M7 17h.01" />'),
  },
]

const page = ref('overview')
const overview = ref(null)
const loading = ref(false)
const error = ref('')
const connected = ref(false)
const lastUpdated = ref(0)
const tick = ref(0)
const autoRefresh = ref(true)

const showKeyModal = ref(false)
const keyDraft = ref('')
const hasKey = ref(!!getApiKey())

let timer = null
let inFlight = false

const currentPage = computed(() => navItems.find((n) => n.id === page.value) || navItems[0])

async function refresh() {
  if (inFlight) return
  inFlight = true
  loading.value = true
  try {
    const data = await adminOverview()
    overview.value = data
    connected.value = true
    error.value = ''
    lastUpdated.value = Date.now()
    tick.value += 1
  } catch (e) {
    connected.value = false
    error.value = e.message || String(e)
  } finally {
    inFlight = false
    loading.value = false
  }
}

function openKeyModal() {
  keyDraft.value = getApiKey()
  showKeyModal.value = true
}

function saveKey() {
  setApiKey(keyDraft.value)
  hasKey.value = !!keyDraft.value
  showKeyModal.value = false
  refresh()
}

function clearKey() {
  keyDraft.value = ''
  setApiKey('')
  hasKey.value = false
  showKeyModal.value = false
  refresh()
}

onMounted(() => {
  refresh()
  timer = setInterval(() => {
    if (autoRefresh.value) refresh()
  }, 3000)
})

onUnmounted(() => {
  if (timer) clearInterval(timer)
})
</script>

<style scoped>
.nav-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 18px;
  height: 18px;
  flex: none;
}
.updated {
  font-size: 11.5px;
  font-family: var(--mono);
}
.switch {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 12px;
  color: var(--muted);
  cursor: pointer;
  user-select: none;
}
.switch input {
  display: none;
}
.switch .slider {
  width: 30px;
  height: 17px;
  border-radius: 999px;
  background: #cbd5e1;
  position: relative;
  transition: background 0.18s ease;
}
.switch .slider::after {
  content: '';
  position: absolute;
  top: 2px;
  left: 2px;
  width: 13px;
  height: 13px;
  border-radius: 50%;
  background: #fff;
  transition: transform 0.18s ease;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.25);
}
.switch input:checked + .slider {
  background: var(--brand);
}
.switch input:checked + .slider::after {
  transform: translateX(13px);
}
.switch-text {
  white-space: nowrap;
}

.modal-mask {
  position: fixed;
  inset: 0;
  z-index: 60;
  background: rgba(15, 23, 42, 0.42);
  backdrop-filter: blur(3px);
  display: grid;
  place-items: center;
  padding: 20px;
}
.modal {
  width: min(420px, 100%);
  padding: 22px 22px 18px;
  display: flex;
  flex-direction: column;
  gap: 12px;
  box-shadow: 0 24px 60px -20px rgba(15, 23, 42, 0.45);
}
.modal h3 {
  margin: 0;
  font-size: 16px;
}
.modal p {
  margin: 0;
  font-size: 12.5px;
  line-height: 1.65;
}
.modal p code {
  background: var(--bg-soft);
  padding: 1px 5px;
  border-radius: 5px;
}
.modal-actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 4px;
}
@media (max-width: 640px) {
  .updated,
  .switch-text {
    display: none;
  }
}
</style>
