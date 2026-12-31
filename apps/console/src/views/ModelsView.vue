<template>
  <div class="models-view">
    <div v-if="notice" class="banner" :class="{ ok: notice.ok }">
      <span>{{ notice.text }}</span>
      <button class="btn ghost small" style="margin-left: auto" @click="notice = null">关闭</button>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>已加载模型</h2>
        <span class="sub">{{ data.models.length }} 个模型在线</span>
        <span class="spacer"></span>
        <button class="btn small" @click="reload">刷新</button>
      </div>
      <div v-if="!data.models.length" class="empty">
        <strong>暂无已加载模型</strong>
        从下方发现列表或手动填写路径加载一个 GGUF 模型。
      </div>
      <div class="table-wrap" v-else>
        <table class="table">
          <thead>
            <tr>
              <th>模型</th>
              <th>架构 / 放置</th>
              <th>结构</th>
              <th>设备</th>
              <th>KV 缓存</th>
              <th>活跃 / 请求</th>
              <th style="text-align: right">操作</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="m in data.models" :key="m.id">
              <td>
                <div class="model-id">
                  <span class="mono">{{ m.id }}</span>
                  <span v-if="m.default" class="pill teal">默认</span>
                </div>
                <div class="sub mono">{{ m.path }}</div>
              </td>
              <td>
                <div><span class="tag">{{ m.info.arch }}</span></div>
                <div class="sub">{{ placementLabel(m.info.placement) }} · rope {{ m.info.rope_mode }}</div>
                <div class="sub">{{ runtimeLabel(m.info) }}</div>
                <div v-if="m.info.vision_mmproj" class="sub mono" :title="m.info.vision_mmproj">mmproj: {{ baseName(m.info.vision_mmproj) }}</div>
              </td>
              <td class="small-text">
                <div>{{ m.info.n_layers }} 层 · h{{ m.info.hidden_size }} · ffn{{ m.info.intermediate_size }}</div>
                <div class="sub">{{ m.info.n_heads }}/{{ m.info.n_kv_heads }} 头 · ctx {{ fmtInt(m.info.context_length) }} · vocab {{ fmtInt(m.info.vocab_size) }}</div>
              </td>
              <td class="small-text">
                <span class="tag" v-for="d in m.info.devices" :key="d.kind + d.index" style="margin: 2px 4px 2px 0">{{ d.kind }}:{{ d.index }}</span>
              </td>
              <td>
                <div class="mono small-text">{{ m.info.kv_blocks_used }} / {{ m.info.kv_blocks }} · {{ pct(m.info.kv_utilization) }}</div>
                <div class="progress" style="margin-top: 5px; min-width: 110px">
                  <span :style="{ width: Math.min(100, m.info.kv_utilization * 100) + '%' }"></span>
                </div>
              </td>
              <td class="small-text">
                <div><b>{{ fmtInt(m.stats.active_requests) }}</b> 活跃</div>
                <div class="sub">{{ fmtInt(m.stats.requests) }} 请求 · {{ fmtNum(m.stats.last_tokens_per_second) }} tok/s</div>
              </td>
              <td style="text-align: right">
                <div class="actions">
                  <button class="btn small" :disabled="m.default || busy === m.id" @click="makeDefault(m.id)">设为默认</button>
                  <button class="btn small danger" :disabled="m.default || busy === m.id" @click="unload(m.id)">卸载</button>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="grid two">
      <div class="card">
        <div class="card-head">
          <h2>发现模型</h2>
          <span class="sub">扫描目录：{{ (data.model_dirs || []).join('、') || '—' }}</span>
        </div>
        <div v-if="!data.discovered.length" class="empty">
          <strong>扫描目录中没有 GGUF 文件</strong>
          可在服务启动参数 --models-dir 指定模型目录，或使用右侧手动加载。
        </div>
        <div class="table-wrap" v-else>
          <table class="table">
            <thead>
              <tr>
                <th>文件</th>
                <th>大小</th>
                <th>状态</th>
                <th style="text-align: right">操作</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="d in data.discovered" :key="d.path">
                <td>
                  <div class="mono">{{ d.id }}</div>
                  <div class="sub mono">{{ d.path }}</div>
                </td>
                <td class="num">{{ fmtBytes(d.size) }}</td>
                <td>
                  <span v-if="d.loaded" class="pill green">已加载</span>
                  <span v-else class="pill gray">未加载</span>
                </td>
                <td style="text-align: right">
                  <button class="btn small accent" :disabled="d.loaded || busy === d.id" @click="loadDiscovered(d)">
                    {{ busy === d.id ? '加载中…' : '加载' }}
                  </button>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="card card-pad">
        <div class="card-head" style="padding: 0 0 12px">
          <h2>手动加载模型</h2>
        </div>
        <div class="load-form">
          <div class="field">
            <label>模型文件路径 <span class="hint">GGUF</span></label>
            <input class="input" v-model.trim="form.path" placeholder="models/qwen2.5-0.5b-instruct-q4_k_m.gguf" list="disc-list" />
            <datalist id="disc-list">
              <option v-for="d in data.discovered" :key="d.path" :value="d.path"></option>
            </datalist>
          </div>
          <div class="form-grid">
            <div class="field">
              <label>模型 ID <span class="hint">可选</span></label>
              <input class="input" v-model.trim="form.id" placeholder="默认取文件名" />
            </div>
            <div class="field">
              <label>放置模式</label>
              <select class="select" v-model="form.placement">
                <option value="">沿用默认</option>
                <option value="single">single 单设备</option>
                <option value="layer">layer 分层流水线</option>
                <option value="tensor">tensor 张量分片</option>
              </select>
            </div>
            <div class="field">
              <label>设备 <span class="hint">如 cpu,cuda:0</span></label>
              <input class="input" v-model.trim="form.devices" placeholder="沿用默认" />
            </div>
            <div class="field">
              <label>上下文长度</label>
              <input class="input" v-model.number="form.context" type="number" min="0" placeholder="模型默认" />
            </div>
            <div class="field">
              <label>KV blocks</label>
              <input class="input" v-model.number="form.kv_blocks" type="number" min="0" placeholder="自动" />
            </div>
            <div class="field">
              <label>最大并发序列</label>
              <input class="input" v-model.number="form.max_sequences" type="number" min="1" placeholder="默认 8" />
            </div>
          </div>
          <div class="form-grid">
            <div class="field">
              <label>草稿模式 <span class="hint">Qwen4 投机解码</span></label>
              <select class="select" v-model="form.draft">
                <option value="">沿用默认</option>
                <option value="mtp">mtp MTP 草稿层</option>
                <option value="dflash2">dflash2 DFlash2 草稿</option>
              </select>
            </div>
            <div class="field">
              <label>草稿 token 数 <span class="hint">--spec</span></label>
              <input class="input" v-model.number="form.spec" type="number" min="0" max="31" placeholder="默认 0；dflash2 默认 6" />
            </div>
            <div class="field">
              <label>dflash2 pack 路径 <span class="hint">draft=dflash2 时必填</span></label>
              <input class="input" v-model.trim="form.dflash2_pack" placeholder="沿用启动参数 / 必填" />
            </div>
            <div class="field">
              <label>dflash2 置信度阈值 <span class="hint">--draft-conf</span></label>
              <input class="input" v-model.number="form.draft_conf" type="number" min="0" max="1" step="0.05" placeholder="默认 0.35" />
            </div>
            <div class="field">
              <label>视觉投影器 mmproj <span class="hint">Qwen4 多模态</span></label>
              <input class="input" v-model.trim="form.vision_mmproj" placeholder="沿用启动参数；填写后启用图像输入" />
            </div>
          </div>
          <div class="form-actions">
            <button class="btn accent" :disabled="!form.path || loading" @click="loadManual">
              <span v-if="loading" class="spinner"></span>{{ loading ? '加载中…' : '加载模型' }}
            </button>
            <span class="muted small-text">加载时会按模型结构分配权重与 KV 缓存，需要数秒。</span>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { onMounted, reactive, ref, watch } from 'vue'
import { adminModels, loadModel, setDefaultModel, unloadModel as apiUnload } from '../api.js'
import { fmtBytes, fmtInt, fmtNum, pct } from '../util.js'

const props = defineProps({ tick: { type: Number, default: 0 } })
const emit = defineEmits(['changed'])

const data = reactive({ models: [], discovered: [], model_dirs: [], default_model: null })
const notice = ref(null)
const busy = ref('')
const loading = ref(false)
const form = reactive({
  path: '',
  id: '',
  placement: '',
  devices: '',
  context: '',
  kv_blocks: '',
  max_sequences: '',
  draft: '',
  spec: '',
  dflash2_pack: '',
  draft_conf: '',
  vision_mmproj: '',
})

async function reload() {
  try {
    const res = await adminModels()
    data.models = res.models || []
    data.discovered = res.discovered || []
    data.model_dirs = res.model_dirs || []
    data.default_model = res.default_model
  } catch (e) {
    notice.value = { ok: false, text: `加载模型列表失败：${e.message}` }
  }
}

function notify(ok, text) {
  notice.value = { ok, text }
  emit('changed')
}

async function loadDiscovered(d) {
  busy.value = d.id
  try {
    await loadModel({ path: d.path, id: d.id })
    notify(true, `模型 ${d.id} 加载成功`)
    await reload()
  } catch (e) {
    notify(false, `加载 ${d.id} 失败：${e.message}`)
  } finally {
    busy.value = ''
  }
}

async function loadManual() {
  if (!form.path) return
  loading.value = true
  const payload = { path: form.path }
  if (form.id) payload.id = form.id
  if (form.placement) payload.placement = form.placement
  if (form.devices) payload.devices = form.devices
  for (const key of ['context', 'kv_blocks', 'max_sequences']) {
    if (form[key] !== '' && Number(form[key]) > 0) payload[key] = Number(form[key])
  }
  if (form.draft) payload.draft = form.draft
  if (form.spec !== '' && Number(form.spec) >= 0) payload.spec = Number(form.spec)
  if (form.dflash2_pack) payload.dflash2_pack = form.dflash2_pack
  if (form.draft_conf !== '' && Number(form.draft_conf) >= 0) payload.draft_conf = Number(form.draft_conf)
  if (form.vision_mmproj) payload.vision_mmproj = form.vision_mmproj
  try {
    const res = await loadModel(payload)
    notify(true, `模型 ${res.model?.id || form.path} 加载成功`)
    form.path = ''
    form.id = ''
    form.dflash2_pack = ''
    form.vision_mmproj = ''
    form.draft = ''
    form.spec = ''
    form.draft_conf = ''
    await reload()
  } catch (e) {
    notify(false, `加载失败：${e.message}`)
  } finally {
    loading.value = false
  }
}

async function makeDefault(id) {
  busy.value = id
  try {
    await setDefaultModel(id)
    notify(true, `已将 ${id} 设为默认模型`)
    await reload()
  } catch (e) {
    notify(false, `设置默认模型失败：${e.message}`)
  } finally {
    busy.value = ''
  }
}

async function unload(id) {
  busy.value = id
  try {
    await apiUnload(id)
    notify(true, `模型 ${id} 已卸载`)
    await reload()
  } catch (e) {
    notify(false, `卸载失败：${e.message}`)
  } finally {
    busy.value = ''
  }
}

function placementLabel(p) {
  const map = { single: '单设备', layer_pipeline: '分层流水线', tensor_shard: '张量分片' }
  return map[p] || p
}

function runtimeLabel(info) {
  if (!info) return ''
  const mode = info.draft || 'mtp'
  if (mode === 'dflash2') return `dflash2 spec ${info.spec_tokens ?? 0} · conf ${info.draft_conf ?? 0}`
  if (info.spec_tokens > 0) return `mtp spec ${info.spec_tokens}`
  return '投机解码关闭'
}

function baseName(path) {
  if (!path) return ''
  const parts = String(path).split(/[\\/]/)
  return parts[parts.length - 1] || path
}

onMounted(reload)
watch(() => props.tick, reload)
</script>

<style scoped>
.models-view {
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.model-id {
  display: flex;
  align-items: center;
  gap: 6px;
  font-weight: 600;
  flex-wrap: wrap;
}
.sub {
  font-size: 11.5px;
  color: var(--muted);
  margin-top: 2px;
}
.small-text {
  font-size: 12px;
}
.actions {
  display: inline-flex;
  gap: 6px;
}
.load-form {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.form-actions {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
</style>
