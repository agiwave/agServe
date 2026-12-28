<template>
  <div class="code-block">
    <div class="code-bar">
      <span class="code-lang">shell</span>
      <button class="copy-btn" @click="copy">{{ copied ? '已复制' : '复制' }}</button>
    </div>
    <pre><code>{{ code }}</code></pre>
  </div>
</template>

<script setup>
import { ref } from 'vue'

const props = defineProps({ code: { type: String, default: '' } })
const copied = ref(false)
let timer = null

async function copy() {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(props.code)
    } else {
      const ta = document.createElement('textarea')
      ta.value = props.code
      ta.style.position = 'fixed'
      ta.style.opacity = '0'
      document.body.appendChild(ta)
      ta.select()
      document.execCommand('copy')
      document.body.removeChild(ta)
    }
    copied.value = true
    clearTimeout(timer)
    timer = setTimeout(() => (copied.value = false), 1600)
  } catch {
    copied.value = false
  }
}
</script>

<style scoped>
.code-block {
  margin-top: 12px;
  border: 1px solid #1e293b;
  border-radius: 11px;
  overflow: hidden;
  background: #0b1220;
}
.code-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 6px 10px 6px 14px;
  background: #111c31;
  border-bottom: 1px solid rgba(148, 163, 184, 0.14);
}
.code-lang {
  font-family: var(--mono);
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.8px;
  color: #7c8ea8;
}
.copy-btn {
  border: 1px solid rgba(148, 163, 184, 0.2);
  background: rgba(148, 163, 184, 0.1);
  color: #cbd5e1;
  border-radius: 6px;
  padding: 2px 9px;
  font-size: 11px;
}
.copy-btn:hover {
  background: rgba(148, 163, 184, 0.2);
  color: #f1f5f9;
}
pre {
  margin: 0;
  padding: 13px 15px;
  overflow-x: auto;
  color: #dbe7ff;
  font-size: 12px;
  line-height: 1.7;
  tab-size: 2;
}
code {
  font-family: var(--mono);
  white-space: pre;
}
</style>
