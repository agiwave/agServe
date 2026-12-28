<template>
  <div class="stat card">
    <div class="stat-label">
      <span v-if="icon" class="stat-icon" v-html="icon"></span>
      {{ label }}
    </div>
    <div class="stat-value">
      {{ value }}<small v-if="unit">{{ unit }}</small>
    </div>
    <div class="stat-sub"><slot /></div>
  </div>
</template>

<script setup>
defineProps({
  label: { type: String, default: '' },
  value: { type: [String, Number], default: '—' },
  unit: { type: String, default: '' },
  icon: { type: String, default: '' },
})
</script>
