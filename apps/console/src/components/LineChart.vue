<template>
  <div class="chart-card card card-pad">
    <div class="chart-head">
      <div>
        <h2>{{ title }}</h2>
        <p v-if="subtitle">{{ subtitle }}</p>
      </div>
      <div class="chart-legend">
        <span v-for="s in series" :key="s.name" class="legend-item">
          <i :style="{ background: s.color }"></i>{{ s.name }}
          <b v-if="s.values.length">{{ fmt(s.values[s.values.length - 1]) }}</b>
        </span>
      </div>
    </div>
    <div v-if="!hasData" class="empty chart-empty">
      <strong>暂无采样数据</strong>
      服务开始处理请求后，此处会显示最近一段时间的趋势。
    </div>
    <svg v-else class="chart" :viewBox="`0 0 ${W} ${H}`" preserveAspectRatio="xMidYMid meet">
      <defs>
        <linearGradient v-for="(s, i) in series" :key="s.name" :id="`grad-${uid}-${i}`" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" :stop-color="s.color" stop-opacity="0.24" />
          <stop offset="100%" :stop-color="s.color" stop-opacity="0.01" />
        </linearGradient>
      </defs>
      <g>
        <line
          v-for="tick in yTicks"
          :key="tick.value"
          :x1="PAD_L"
          :x2="W - PAD_R"
          :y1="tick.y"
          :y2="tick.y"
          stroke="#e8edf5"
          stroke-width="1"
        />
        <text
          v-for="tick in yTicks"
          :key="`t-${tick.value}`"
          :x="PAD_L - 8"
          :y="tick.y + 4"
          text-anchor="end"
          class="axis-text"
        >
          {{ fmt(tick.value) }}
        </text>
      </g>
      <g v-for="(s, i) in plotted" :key="s.name">
        <path v-if="s.area" :d="s.area" :fill="`url(#grad-${uid}-${i})`" />
        <path :d="s.line" fill="none" :stroke="s.color" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" />
        <circle
          v-if="s.last"
          :cx="s.last.x"
          :cy="s.last.y"
          r="3.4"
          :fill="s.color"
          stroke="#fff"
          stroke-width="1.6"
        />
      </g>
      <g v-if="xLabels.length">
        <text :x="PAD_L" :y="H - 6" text-anchor="start" class="axis-text">{{ xLabels[0] }}</text>
        <text v-if="xLabels.length > 2" :x="W / 2" :y="H - 6" text-anchor="middle" class="axis-text">
          {{ xLabels[Math.floor(xLabels.length / 2)] }}
        </text>
        <text :x="W - PAD_R" :y="H - 6" text-anchor="end" class="axis-text">
          {{ xLabels[xLabels.length - 1] }}
        </text>
      </g>
    </svg>
  </div>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  title: { type: String, default: '' },
  subtitle: { type: String, default: '' },
  // [{ name, color, values: number[], area?: boolean }]
  series: { type: Array, default: () => [] },
  labels: { type: Array, default: () => [] },
  format: { type: Function, default: null },
})

const uid = Math.random().toString(36).slice(2, 9)
const W = 720
const H = 212
const PAD_L = 48
const PAD_R = 16
const PAD_T = 14
const PAD_B = 28

const fmt = (v) => {
  if (props.format) return props.format(v)
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k`
  if (Number.isInteger(v)) return String(v)
  return v.toFixed(1)
}

const maxLen = computed(() => Math.max(0, ...props.series.map((s) => s.values.length)))
const hasData = computed(() => maxLen.value > 1)

const bounds = computed(() => {
  let max = 0
  for (const s of props.series) for (const v of s.values) if (v > max) max = v
  if (max <= 0) max = 1
  const padded = max * 1.15
  const step = niceStep(padded / 4)
  const top = Math.ceil(padded / step) * step
  return { max: top, step }
})

const yTicks = computed(() => {
  const { max, step } = bounds.value
  const ticks = []
  for (let v = 0; v <= max + step * 0.001; v += step) {
    const y = PAD_T + (1 - v / max) * (H - PAD_T - PAD_B)
    ticks.push({ value: Math.round(v * 1000) / 1000, y })
  }
  return ticks
})

const xPos = (i, n) => {
  if (n <= 1) return PAD_L
  return PAD_L + (i / (n - 1)) * (W - PAD_L - PAD_R)
}
const yPos = (v) => {
  const { max } = bounds.value
  return PAD_T + (1 - Math.max(0, v) / max) * (H - PAD_T - PAD_B)
}

const plotted = computed(() => {
  const n = maxLen.value
  if (n === 0) return []
  return props.series
    .filter((s) => s.values.length > 0)
    .map((s) => {
      const pts = s.values.map((v, i) => ({ x: xPos(i, n), y: yPos(v), v }))
      const line = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')
      const base = H - PAD_B
      const area = s.area
        ? `${line} L${pts[pts.length - 1].x.toFixed(1)},${base} L${pts[0].x.toFixed(1)},${base} Z`
        : ''
      return {
        name: s.name,
        color: s.color,
        area,
        line,
        last: pts[pts.length - 1],
      }
    })
})

const xLabels = computed(() => {
  if (!props.labels.length) return []
  const stride = Math.max(1, Math.ceil(props.labels.length / 4))
  return props.labels.filter((_, i) => i % stride === 0 || i === props.labels.length - 1)
})

function niceStep(raw) {
  if (raw <= 0) return 1
  const exp = Math.floor(Math.log10(raw))
  const f = raw / 10 ** exp
  let nf
  if (f <= 1) nf = 1
  else if (f <= 2) nf = 2
  else if (f <= 5) nf = 5
  else nf = 10
  return nf * 10 ** exp
}
</script>

<style scoped>
.chart-card {
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-width: 0;
}
.chart-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.chart-head h2 {
  margin: 0;
  font-size: 14px;
  font-weight: 650;
}
.chart-head p {
  margin: 2px 0 0;
  font-size: 12px;
  color: var(--muted);
}
.chart-legend {
  display: flex;
  gap: 14px;
  flex-wrap: wrap;
  font-size: 12px;
  color: var(--muted);
}
.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.legend-item i {
  width: 8px;
  height: 8px;
  border-radius: 2px;
  display: inline-block;
}
.legend-item b {
  color: var(--ink);
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}
.chart {
  width: 100%;
  height: auto;
  display: block;
}
.axis-text {
  font-size: 10.5px;
  fill: #94a3b8;
  font-family: var(--mono);
}
.chart-empty {
  padding: 28px 10px 20px;
}
</style>
