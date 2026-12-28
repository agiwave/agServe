<template>
  <div class="overview" v-if="ov">
    <div v-if="!models.length" class="banner">
      <span>尚未加载任何模型，请前往「模型」页面加载一个 GGUF 模型后再发起推理请求。</span>
      <button class="btn small accent" style="margin-left: auto" @click="$emit('navigate', 'models')">去加载模型</button>
    </div>

    <div class="grid stats">
      <StatCard label="服务运行时长" :value="fmtDuration(svc.uptime_seconds)">
        <span>启动于 {{ fmtDateTime(svc.started_at) }}</span>
      </StatCard>
      <StatCard label="请求总量" :value="fmtInt(req.total_started)">
        <span>完成 {{ fmtInt(req.completed) }}</span>
        <span v-if="req.failed" style="color: var(--rose)">失败 {{ fmtInt(req.failed) }}</span>
        <span v-if="req.cancelled">取消 {{ fmtInt(req.cancelled) }}</span>
      </StatCard>
      <StatCard label="活跃请求" :value="fmtInt(req.active)">
        <span class="live-dot dot" :class="{ ok: req.active > 0 }" style="width: 6px; height: 6px"></span>
        <span>连续批处理调度中</span>
      </StatCard>
      <StatCard label="生成吞吐" :value="fmtNum(req.tokens_per_second)" unit="tok/s">
        <span>TTFT {{ fmtMs(req.avg_ttft_ms) }}</span>
        <span>平均延迟 {{ fmtMs(req.avg_latency_ms) }}</span>
      </StatCard>
      <StatCard label="KV 缓存利用率" :value="pct(kv.utilization)">
        <span>{{ fmtInt(kv.used) }} / {{ fmtInt(kv.blocks) }} blocks</span>
        <span>block = {{ kv.block_size }} tokens</span>
      </StatCard>
    </div>

    <div class="grid two">
      <LineChart
        title="生成吞吐趋势"
        subtitle="每个采样周期内完成请求的输出吞吐（tokens/s）"
        :series="[throughputSeries]"
        :labels="labels"
        :format="(v) => fmtNum(v, 0)"
      />
      <LineChart
        title="并发与完成请求"
        subtitle="活跃请求数与周期内完成请求数"
        :series="concurrencySeries"
        :labels="labels"
        :format="(v) => fmtNum(v, 0)"
      />
    </div>

    <div class="section-title">
      <h2>已加载模型</h2>
      <span class="muted">{{ models.length }} 个模型在线</span>
    </div>
    <div class="grid two" v-if="models.length">
      <div class="card model-card" v-for="m in models" :key="m.id">
        <div class="model-top">
          <div class="model-title">
            <span class="model-name mono">{{ m.id }}</span>
            <span v-if="m.default" class="pill teal">默认模型</span>
            <span class="pill green">{{ m.status === 'ready' ? '运行中' : m.status }}</span>
          </div>
          <div class="model-tags">
            <span class="tag">{{ m.info.arch }}</span>
            <span class="tag">{{ placementLabel(m.info.placement) }}</span>
          </div>
        </div>
        <div class="model-metrics">
          <div>
            <span class="k">请求</span>
            <b>{{ fmtInt(m.stats.requests) }}</b>
          </div>
          <div>
            <span class="k">活跃</span>
            <b>{{ fmtInt(m.stats.active_requests) }}</b>
          </div>
          <div>
            <span class="k">最近吞吐</span>
            <b>{{ fmtNum(m.stats.last_tokens_per_second) }} <i>tok/s</i></b>
          </div>
          <div>
            <span class="k">最近延迟</span>
            <b>{{ fmtMs(m.stats.last_latency_ms) }}</b>
          </div>
        </div>
        <div class="kv-row">
          <div class="kv-label">
            <span>KV 缓存</span>
            <b>{{ m.info.kv_blocks_used }} / {{ m.info.kv_blocks }} blocks ({{ pct(m.info.kv_utilization) }})</b>
          </div>
          <div class="progress" :class="barClass(m.info.kv_utilization)">
            <span :style="{ width: Math.min(100, m.info.kv_utilization * 100) + '%' }"></span>
          </div>
        </div>
        <div class="model-facts">
          <span>层数 <b>{{ m.info.n_layers }}</b></span>
          <span>隐藏维 <b>{{ m.info.hidden_size }}</b></span>
          <span>FFN <b>{{ m.info.intermediate_size }}</b></span>
          <span>头 <b>{{ m.info.n_heads }}/{{ m.info.n_kv_heads }}</b></span>
          <span>上下文 <b>{{ fmtInt(m.info.context_length) }}</b></span>
          <span>词表 <b>{{ fmtInt(m.info.vocab_size) }}</b></span>
        </div>
        <div class="model-devices">
          <span class="k">设备</span>
          <span class="tag" v-for="d in m.info.devices" :key="d.kind + d.index">{{ d.kind }}:{{ d.index }} · {{ d.name }}</span>
        </div>
      </div>
    </div>

    <div class="grid two">
      <div class="card card-pad">
        <div class="card-head" style="padding: 0 0 12px">
          <h2>计算设备</h2>
          <span class="sub">{{ devices.length }} 个设备参与推理</span>
        </div>
        <div v-if="!devices.length" class="empty">尚未分配设备</div>
        <div class="device-list" v-else>
          <div class="device" v-for="d in devices" :key="d.id">
            <div class="device-mark" :class="d.kind">{{ kindShort(d.kind) }}</div>
            <div class="device-body">
              <div class="device-name">{{ d.name }} <span class="tag">{{ d.id }}</span></div>
              <div class="device-meta">
                显存 {{ fmtBytes(d.total_memory) }}
                <template v-if="d.models && d.models.length"> · 模型 {{ d.models.join(', ') }}</template>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div class="card card-pad">
        <div class="card-head" style="padding: 0 0 12px">
          <h2>计算模块</h2>
          <span class="sub">自注册 · {{ modules.length }} 个</span>
        </div>
        <div class="module-list">
          <div class="module-chip" v-for="mod in modules" :key="mod.name">
            <div class="module-name mono">{{ mod.name }}</div>
            <div class="module-ops">
              <span class="tag" v-for="op in mod.ops" :key="op">{{ op }}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
  <div v-else class="empty card card-pad">正在加载概览数据…</div>
</template>

<script setup>
import { computed } from 'vue'
import LineChart from '../components/LineChart.vue'
import StatCard from '../components/StatCard.vue'
import { fmtBytes, fmtDateTime, fmtDuration, fmtInt, fmtMs, fmtNum, pct } from '../util.js'

const props = defineProps({
  overview: { type: Object, default: null },
})
defineEmits(['navigate'])

const ov = computed(() => props.overview)
const svc = computed(() => ov.value?.service || {})
const req = computed(() => ov.value?.requests || {})
const kv = computed(() => ov.value?.kv_cache || {})
const models = computed(() => ov.value?.models || [])
const devices = computed(() => ov.value?.devices || [])
const modules = computed(() => ov.value?.modules || [])
const history = computed(() => ov.value?.history || [])

const labels = computed(() =>
  history.value.map((p) => {
    const d = new Date(p.t)
    return Number.isNaN(d.getTime()) ? '' : d.toLocaleTimeString('zh-CN', { hour12: false })
  }),
)

const throughputSeries = computed(() => ({
  name: 'tokens/s',
  color: '#0f766e',
  area: true,
  values: history.value.map((p) => Number(p.tokens_per_second || 0)),
}))

const concurrencySeries = computed(() => [
  {
    name: '活跃请求',
    color: '#4f46e5',
    area: true,
    values: history.value.map((p) => Number(p.active || 0)),
  },
  {
    name: '完成请求',
    color: '#14b8a6',
    values: history.value.map((p) => Number(p.requests_completed || 0)),
  },
])

function barClass(u) {
  if (u >= 0.85) return 'danger'
  if (u >= 0.6) return 'warn'
  return ''
}
function kindShort(kind) {
  const map = { cpu: 'CPU', cuda: 'GPU', vulkan: 'VK', opencl: 'CL', hip: 'HIP' }
  return map[String(kind || '').toLowerCase()] || String(kind || '?').slice(0, 3).toUpperCase()
}
function placementLabel(p) {
  const map = { single: '单设备', layer_pipeline: '分层流水线', tensor_shard: '张量分片' }
  return map[p] || p
}
</script>

<style scoped>
.overview {
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.section-title {
  display: flex;
  align-items: baseline;
  gap: 10px;
  margin-top: 4px;
}
.section-title h2 {
  margin: 0;
  font-size: 15px;
  font-weight: 700;
}
.section-title span {
  font-size: 12px;
}

.model-card {
  padding: 16px 18px;
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-width: 0;
}
.model-top {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  justify-content: space-between;
}
.model-title {
  display: flex;
  align-items: center;
  gap: 7px;
  flex-wrap: wrap;
  min-width: 0;
}
.model-name {
  font-size: 13px;
  font-weight: 650;
  overflow-wrap: anywhere;
}
.model-tags {
  display: flex;
  gap: 6px;
}
.model-metrics {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  padding: 11px 12px;
  background: var(--panel-2);
  border: 1px solid var(--line);
  border-radius: 10px;
}
.model-metrics > div {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}
.model-metrics .k,
.model-devices .k {
  font-size: 11px;
  color: var(--muted);
}
.model-metrics b {
  font-size: 14px;
  font-variant-numeric: tabular-nums;
  font-weight: 650;
}
.model-metrics b i {
  font-style: normal;
  font-size: 10.5px;
  font-weight: 500;
  color: var(--muted);
}
.kv-row {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.kv-label {
  display: flex;
  justify-content: space-between;
  font-size: 11.5px;
  color: var(--muted);
}
.kv-label b {
  color: var(--ink-2);
  font-weight: 550;
  font-family: var(--mono);
  font-size: 11px;
}
.model-facts {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 14px;
  font-size: 11.5px;
  color: var(--muted);
}
.model-facts b {
  color: var(--ink-2);
  font-weight: 600;
  font-family: var(--mono);
  font-size: 11px;
}
.model-devices {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.device-list {
  display: flex;
  flex-direction: column;
  gap: 9px;
}
.device {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 10px 12px;
  border: 1px solid var(--line);
  border-radius: 11px;
  background: var(--panel-2);
}
.device-mark {
  width: 38px;
  height: 38px;
  border-radius: 9px;
  display: grid;
  place-items: center;
  font-size: 11px;
  font-weight: 700;
  color: #0f172a;
  background: linear-gradient(135deg, #ccfbf1, #99f6e4);
  flex: none;
}
.device-mark.cuda {
  background: linear-gradient(135deg, #dcfce7, #86efac);
  color: #14532d;
}
.device-mark.vulkan {
  background: linear-gradient(135deg, #e0e7ff, #c7d2fe);
  color: #312e81;
}
.device-body {
  min-width: 0;
}
.device-name {
  font-size: 13px;
  font-weight: 600;
  display: flex;
  gap: 6px;
  align-items: center;
  flex-wrap: wrap;
}
.device-meta {
  font-size: 11.5px;
  color: var(--muted);
  overflow-wrap: anywhere;
}

.module-list {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}
.module-chip {
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 9px 11px;
  background: var(--panel-2);
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
}
.module-name {
  font-size: 12px;
  font-weight: 650;
}
.module-ops {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.module-ops .tag {
  font-size: 10px;
  padding: 1px 5px;
}
@media (max-width: 640px) {
  .model-metrics {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .module-list {
    grid-template-columns: 1fr;
  }
}
</style>
