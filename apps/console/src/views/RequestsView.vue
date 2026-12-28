<template>
  <div class="requests-view">
    <div class="card">
      <div class="card-head">
        <h2>正在处理</h2>
        <span class="pill" :class="active.length ? 'teal' : 'gray'">{{ active.length }} 个活跃请求</span>
        <span class="spacer"></span>
        <button class="btn small" @click="reload">刷新</button>
      </div>
      <div v-if="!active.length" class="empty" style="padding: 22px">
        <strong>当前没有正在处理的请求</strong>
        请求在流式输出或批处理期间会实时显示在这里。
      </div>
      <div v-else class="active-list">
        <div class="active-item" v-for="a in active" :key="a.id">
          <div class="active-top">
            <span class="pill indigo">{{ a.api }}</span>
            <span class="tag">{{ a.model }}</span>
            <span v-if="a.stream" class="pill gray">stream</span>
            <span class="spacer"></span>
            <span class="mono muted">#{{ a.id }} · {{ fmtMs(a.elapsed_ms) }}</span>
          </div>
          <div class="active-preview">{{ a.prompt_preview || '（空提示）' }}</div>
          <div class="active-meta">
            <span>已生成约 <b>{{ a.tokens_so_far }}</b> tokens</span>
            <span class="live-dot dot ok" style="width: 6px; height: 6px"></span>
            <span>推理中</span>
          </div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>请求记录</h2>
        <span class="sub">最近 {{ filtered.length }} 条</span>
        <span class="spacer"></span>
        <div class="btn-group">
          <button v-for="opt in filters" :key="opt.value" :class="{ active: filter === opt.value }" @click="filter = opt.value">
            {{ opt.label }}
          </button>
        </div>
        <input class="input sm search" v-model.trim="keyword" placeholder="搜索模型 / 预览 / API" />
      </div>
      <div v-if="!filtered.length" class="empty">
        <strong>暂无请求记录</strong>
        通过接口或「在线体验」发起一次推理后即可在这里查看耗时与吞吐。
      </div>
      <div class="table-wrap" v-else>
        <table class="table">
          <thead>
            <tr>
              <th>#</th>
              <th>接口</th>
              <th>模型</th>
              <th>状态</th>
              <th>提示预览</th>
              <th class="num">输入</th>
              <th class="num">输出</th>
              <th class="num">TTFT</th>
              <th class="num">总耗时</th>
              <th class="num">吞吐</th>
              <th>开始时间</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in filtered" :key="r.id">
              <td class="mono muted">{{ r.id }}</td>
              <td><span class="pill indigo">{{ r.api }}</span></td>
              <td class="mono small">{{ r.model }}</td>
              <td>
                <span class="pill" :class="statusClass(r.status)">{{ statusLabel(r.status) }}</span>
                <div class="sub mono">{{ r.finish_reason || '' }}</div>
              </td>
              <td class="preview" :title="r.prompt_preview">{{ r.prompt_preview || '—' }}</td>
              <td class="num">{{ r.prompt_tokens }}</td>
              <td class="num">{{ r.completion_tokens }}</td>
              <td class="num">{{ fmtMs(r.ttft_ms) }}</td>
              <td class="num">{{ fmtMs(r.total_ms) }}</td>
              <td class="num">{{ fmtNum(r.tokens_per_second) }}</td>
              <td class="mono muted small">{{ fmtClock(r.started_ms) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import { adminRequests } from '../api.js'
import { fmtClock, fmtMs, fmtNum } from '../util.js'

const props = defineProps({ tick: { type: Number, default: 0 } })
const active = ref([])
const recent = ref([])
const filter = ref('all')
const keyword = ref('')

const filters = [
  { value: 'all', label: '全部' },
  { value: 'ok', label: '成功' },
  { value: 'error', label: '失败' },
  { value: 'cancelled', label: '取消' },
]

const filtered = computed(() => {
  const kw = keyword.value.toLowerCase()
  return recent.value.filter((r) => {
    if (filter.value !== 'all' && r.status !== filter.value) return false
    if (!kw) return true
    return [r.model, r.api, r.prompt_preview, r.finish_reason].some((v) => String(v || '').toLowerCase().includes(kw))
  })
})

async function reload() {
  try {
    const res = await adminRequests(120)
    active.value = res.active || []
    recent.value = res.recent || []
  } catch {
    /* keep previous data on transient error */
  }
}

function statusClass(s) {
  if (s === 'ok') return 'green'
  if (s === 'error') return 'rose'
  if (s === 'cancelled') return 'amber'
  return 'gray'
}
function statusLabel(s) {
  if (s === 'ok') return '成功'
  if (s === 'error') return '失败'
  if (s === 'cancelled') return '已取消'
  return s || '未知'
}

onMounted(reload)
watch(() => props.tick, reload)
</script>

<style scoped>
.requests-view {
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.active-list {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
  gap: 10px;
  padding: 14px 18px 18px;
}
.active-item {
  border: 1px solid var(--line);
  border-radius: 11px;
  padding: 11px 12px;
  background: var(--panel-2);
  display: flex;
  flex-direction: column;
  gap: 7px;
  min-width: 0;
}
.active-top {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.active-top .spacer {
  flex: 1;
}
.active-preview {
  font-size: 12.5px;
  color: var(--ink-2);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.active-meta {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
  color: var(--muted);
}
.search {
  width: 200px;
}
.small {
  font-size: 11.5px;
}
.sub {
  font-size: 11px;
  color: var(--muted);
}
@media (max-width: 760px) {
  .search {
    width: 100%;
  }
  .card-head {
    flex-wrap: wrap;
  }
}
</style>
