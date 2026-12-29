<script lang="ts" setup>
import SiteThemeToggle from "./SiteThemeToggle.vue";
</script>

<template>
<header class="site-header">
  <span class="site-header-brand">Impedance Lab</span>
  <SiteThemeToggle/>
</header>
</template>

<style scoped>
.site-header {
  display: flex;
  flex-shrink: 0;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  height: var(--site-nav-height);
  padding: 0 0.75rem;
  border-bottom: 1px solid var(--site-border);
  background: var(--site-bg-elevated);
  color: var(--site-text);
  font-family: var(--site-font-sans);
  box-sizing: border-box;
}

.site-header-brand {
  font-size: 15px;
  font-weight: 650;
  letter-spacing: -0.01em;
  white-space: nowrap;
}
</style>
