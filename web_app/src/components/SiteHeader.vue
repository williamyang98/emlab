<script lang="ts" setup>
import { BookOpen, ExternalLink, CogIcon } from "@lucide/vue";
import { RouterLink } from "vue-router";
import { WORKBENCH_PAGES, type WorkbenchPageSlug } from "../workbenchPages";
import SiteThemeToggle from "./SiteThemeToggle.vue";

export type SiteSection = "home" | "docs" | WorkbenchPageSlug;

const _props = defineProps<{
  activeSection: SiteSection,
  siteBase: string,
  fixed?: boolean,
}>();

</script>

<template>
<header class="site-header" :class="{ 'fixed': fixed }">
  <div class="site-header-left">
    <RouterLink class="site-header-brand" :to="'/'">Impedance Lab</RouterLink>
    <span class="site-header-divider" aria-hidden="true"></span>
    <nav class="site-header-nav" aria-label="Workbench pages">
      <RouterLink
        v-for="page of WORKBENCH_PAGES"
        :key="page.slug"
        :to="`/app/${page.slug}`"
        class="site-header-link"
        :class="{ 'is-active': activeSection == page.slug }"
      >
        {{ page.label }}
      </RouterLink>
    </nav>
  </div>
  <div class="site-header-right">
    <a :href="`${siteBase}rustdocs/ec_fdtd_3d/`" title="Rust Docs" class="site-header-docs-button" target="_blank" rel="noopener noreferrer">
      <CogIcon class="site-header-docs-icon"/>
      <span class="site-header-docs-label">Rust Docs</span>
      <ExternalLink class="site-header-external-icon"/>
    </a>
    <a :href="`${siteBase}docs/`" title="Extra Docs" class="site-header-docs-button" target="_blank" rel="noopener noreferrer">
      <BookOpen class="site-header-docs-icon"/>
      <span class="site-header-docs-label">Extra Docs</span>
      <ExternalLink class="site-header-external-icon"/>
    </a>
    <span class="site-header-divider" aria-hidden="true"></span>
    <SiteThemeToggle/>
  </div>
</header>
</template>

<style scoped>
.site-header {
  position: sticky;
  top: 0;
  z-index: 40;
  display: flex;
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

.site-header.fixed {
  position: fixed;
  left: 0;
  right: 0;
}

.site-header-left {
  display: flex;
  align-items: center;
  gap: 14px;
  min-width: 0;
}

.site-header-brand {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  color: var(--site-text);
  font-size: 15px;
  font-weight: 650;
  letter-spacing: -0.01em;
  text-decoration: none;
  white-space: nowrap;
}

.site-header-brand:hover {
  color: var(--site-accent);
}

.site-header-right {
  display: flex;
  flex-shrink: 0;
  align-items: center;
  gap: 14px;
}

.site-header-nav {
  display: flex;
  align-items: center;
  gap: 4px;
  min-width: 0;
  overflow-x: auto;
  scrollbar-width: none;
}

.site-header-link {
  display: inline-flex;
  flex-shrink: 0;
  align-items: center;
  height: 32px;
  padding: 0 11px;
  border-radius: 7px;
  color: var(--site-text-muted);
  font-size: 13.5px;
  font-weight: 500;
  text-decoration: none;
  white-space: nowrap;
  transition: background-color 0.15s, color 0.15s;
}

.site-header-link:hover {
  background: var(--site-bg-subtle);
  color: var(--site-text);
}

.site-header-link.is-active {
  background: var(--site-accent-soft);
  color: var(--site-accent);
  font-weight: 600;
}

.site-header-docs-button {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  height: 30px;
  padding: 0 10px;
  border-radius: 7px;
  border: 1px solid var(--site-border);
  background: var(--site-bg-subtle);
  color: var(--site-text-muted);
  font-size: 13px;
  font-weight: 500;
  text-decoration: none;
  white-space: nowrap;
  transition: border-color 0.15s, color 0.15s, background-color 0.15s;
}

.site-header-docs-button:hover {
  border-color: var(--site-accent);
  color: var(--site-text);
}

.site-header-docs-button.is-active {
  border-color: var(--site-accent);
  background: var(--site-accent-soft);
  color: var(--site-accent);
  font-weight: 600;
}


.site-header-docs-icon {
  width: 14px;
  height: 14px;
  flex-shrink: 0;
}

.site-header-external-icon {
  width: 11px;
  height: 11px;
  opacity: 0.7;
  flex-shrink: 0;
}

.site-header-divider {
  flex-shrink: 0;
  width: 1px;
  height: 20px;
  background: var(--site-border);
}

/* The page links need the room, so what is at the right becomes icons. */
@media (max-width: 1520px) {
  .site-header-docs-label {
    display: none;
  }

  .site-header-right :deep(.toggle-label) {
    display: none;
  }
}

@media (max-width: 640px) {
  .site-header {
    padding: 0 12px;
    gap: 8px;
  }
}
</style>