<template>
  <div class="system-view">
    <div class="grid two">
      <div class="card card-pad">
        <div class="card-head" style="padding: 0 0 12px">
          <h2>服务配置</h2>
        </div>
        <dl class="kv" v-if="config">
          <dt>版本</dt><dd>{{ config.version }}</dd>
          <dt>监听地址</dt><dd>{{ config.host }}:{{ config.port }}</dd>
          <dt>鉴权</dt><dd>{{ config.api_key_required ? '已启用 API Key' : '未启用（公开访问）' }}</dd>
          <dt>对话模板</dt><dd>{{ config.chat_template }}</dd>
          <dt>模型扫描目录</dt><dd>{{ (config.model_dirs || []).join('、') || '—' }}</dd>
          <dt>控制台静态资源</dt><dd>{{ config.console_available ? config.console_root : '未找到（使用占位页面）' }}</dd>
          <dt>请求体上限</dt><dd>{{ fmtBytes(config.max_body_bytes) }}</dd>
          <dt>启动时间</dt><dd>{{ fmtDateTime(config.started_at) }}</dd>
          <dt>运行时长</dt><dd>{{ fmtDuration(config.uptime_seconds) }}</dd>
        </dl>
      </div>

      <div class="card card-pad">
        <div class="card-head" style="padding: 0 0 12px">
          <h2>KV 缓存分页池</h2>
          <span class="sub">PagedKVCache · runtime 层</span>
        </div>
        <div class="kv-hero">
          <div class="kv-num">{{ kv.used }} <span>/ {{ kv.blocks }}</span></div>
          <div class="kv-cap">已分配 / 总 block 数 · 利用率 {{ pct(kv.utilization) }}</div>
          <div class="progress" :class="kv.utilization >= 0.85 ? 'danger' : kv.utilization >= 0.6 ? 'warn' : ''" style="height: 8px; margin-top: 10px">
            <span :style="{ width: Math.min(100, (kv.utilization || 0) * 100) + '%' }"></span>
          </div>
        </div>
        <div class="table-wrap" style="margin-top: 14px" v-if="kv.models && kv.models.length">
          <table class="table">
            <thead>
              <tr><th>模型</th><th class="num">已用</th><th class="num">总量</th><th class="num">block 大小</th><th class="num">利用率</th></tr>
            </thead>
            <tbody>
              <tr v-for="m in kv.models" :key="m.id">
                <td class="mono">{{ m.id }}</td>
                <td class="num">{{ m.used }}</td>
                <td class="num">{{ m.blocks }}</td>
                <td class="num">{{ m.block_size }} tokens</td>
                <td class="num">{{ pct(m.utilization) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="grid two">
      <div class="card">
        <div class="card-head">
          <h2>计算设备</h2>
          <span class="sub">来自已加载模型的设备放置</span>
        </div>
        <div v-if="!devices.length" class="empty">暂无设备信息</div>
        <div class="table-wrap" v-else>
          <table class="table">
            <thead>
              <tr><th>设备</th><th>类型</th><th class="num">显存</th><th>承载模型</th></tr>
            </thead>
            <tbody>
              <tr v-for="d in devices" :key="d.id">
                <td><span class="tag">{{ d.id }}</span></td>
                <td>{{ d.name }}</td>
                <td class="num">{{ fmtBytes(d.total_memory) }}</td>
                <td class="mono small">{{ (d.models || []).join(', ') || '—' }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>HTTP 接口计数</h2>
          <span class="sub">累计 {{ fmtInt(httpTotal) }} 次</span>
        </div>
        <div class="table-wrap">
          <table class="table">
            <thead>
              <tr><th>方法</th><th>路径</th><th class="num">次数</th></tr>
            </thead>
            <tbody>
              <tr v-for="e in endpoints" :key="e.method + e.path">
                <td><span class="pill gray">{{ e.method }}</span></td>
                <td class="mono">{{ e.path }}</td>
                <td class="num">{{ fmtInt(e.count) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>自注册计算模块</h2>
        <span class="sub">{{ modules.length }} 个模块 · 通过 core 纯接口与运行时解耦</span>
      </div>
      <div class="table-wrap">
        <table class="table">
          <thead>
            <tr><th>模块名</th><th>类型</th><th>算子</th></tr>
          </thead>
          <tbody>
            <tr v-for="m in modules" :key="m.name">
              <td class="mono strong">{{ m.name }}</td>
              <td><span class="tag">{{ m.kind }}</span></td>
              <td><span class="tag" v-for="op in m.ops" :key="op" style="margin-right: 5px">{{ op }}</span></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="grid two">
      <div class="card card-pad">
        <div class="card-head" style="padding: 0 0 10px">
          <h2>指标与健康检查</h2>
        </div>
        <div class="link-list">
          <a href="/health" target="_blank" rel="noreferrer"><code>/health</code><span>服务健康与已加载模型</span></a>
          <a href="/metrics" target="_blank" rel="noreferrer"><code>/metrics</code><span>Prometheus 文本格式指标</span></a>
          <a href="/api/admin/overview" target="_blank" rel="noreferrer"><code>/api/admin/overview</code><span>监控概览聚合 JSON</span></a>
          <a href="/api/admin/config" target="_blank" rel="noreferrer"><code>/api/admin/config</code><span>非敏感运行配置</span></a>
        </div>
      </div>
      <div class="card card-pad">
        <div class="card-head" style="padding: 0 0 10px">
          <h2>按模型统计</h2>
        </div>
        <div class="table-wrap" v-if="perModel.length">
          <table class="table">
            <thead><tr><th>模型</th><th class="num">请求</th><th class="num">失败</th><th class="num">输出 tokens</th><th class="num">最近吞吐</th></tr></thead>
            <tbody>
              <tr v-for="m in perModel" :key="m.id">
                <td class="mono">{{ m.id }}</td>
                <td class="num">{{ m.requests }}</td>
                <td class="num">{{ m.failures }}</td>
                <td class="num">{{ m.completion_tokens }}</td>
                <td class="num">{{ fmtNum(m.last_tokens_per_second) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div v-else class="empty">暂无模型推理统计</div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import { adminConfig, adminDevices, adminKv, adminMetrics, adminModules } from '../api.js'
import { fmtBytes, fmtDateTime, fmtDuration, fmtInt, fmtNum, pct } from '../util.js'

const props = defineProps({ tick: { type: Number, default: 0 } })

const config = ref(null)
const kv = ref({})
const devices = ref([])
const modules = ref([])
const metrics = ref(null)

const endpoints = computed(() => metrics.value?.http?.endpoints || [])
const httpTotal = computed(() => metrics.value?.http?.requests_total || 0)
const perModel = computed(() => metrics.value?.per_model || [])

async function reload() {
  const results = await Promise.allSettled([adminConfig(), adminKv(), adminDevices(), adminModules(), adminMetrics()])
  if (results[0].status === 'fulfilled') config.value = results[0].value
  if (results[1].status === 'fulfilled') kv.value = results[1].value || {}
  if (results[2].status === 'fulfilled') devices.value = results[2].value?.devices || []
  if (results[3].status === 'fulfilled') modules.value = results[3].value?.modules || []
  if (results[4].status === 'fulfilled') metrics.value = results[4].value
}

onMounted(reload)
watch(() => props.tick, reload)
</script>

<style scoped>
.system-view {
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.kv-hero {
  padding: 4px 0 0;
}
.kv-num {
  font-size: 28px;
  font-weight: 700;
  letter-spacing: -0.5px;
  font-variant-numeric: tabular-nums;
}
.kv-num span {
  font-size: 14px;
  color: var(--muted);
  font-weight: 500;
}
.kv-cap {
  font-size: 12px;
  color: var(--muted);
  margin-top: 2px;
}
.strong {
  font-weight: 650;
}
.small {
  font-size: 11.5px;
}
.link-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.link-list a {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 10px;
  border-radius: 9px;
  border: 1px solid var(--line);
  background: var(--panel-2);
  color: var(--ink-2);
  font-size: 12px;
}
.link-list a:hover {
  border-color: #5eead4;
  background: #f0fdfa;
}
.link-list code {
  color: var(--brand);
  font-size: 11.5px;
}
.link-list span {
  color: var(--muted);
  margin-left: auto;
}
</style>
