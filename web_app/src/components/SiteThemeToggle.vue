<script lang="ts" setup>
import { useTheme, type ThemePreference } from "../composables/useTheme";
import { Monitor, Moon, Sun, type LucideIcon } from "@lucide/vue";
import { watch } from "vue";

const props = defineProps<{
  onResolvedThemeChange?: (isDark: boolean) => void,
}>();
const { preference, resolvedTheme, setThemePreference } = useTheme();

interface ThemeOption {
  value: ThemePreference;
  label: string;
}

const THEME_OPTIONS: ThemeOption[] = [
  { value: "system", label: "System" },
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
];

function getThemeIcon(theme: ThemePreference): LucideIcon {
  switch (theme) {
  case "system": return Monitor;
  case "light": return Sun;
  case "dark": return Moon;
  }
}

watch(resolvedTheme, (theme) => {
  props.onResolvedThemeChange?.(theme === "dark");
}, { immediate: true });
</script>

<template>
<div class="toggle-group" role="group" aria-label="Color theme">
<button
  v-for="option in THEME_OPTIONS"
  :key="option.value"
  type="button"
  class="toggle-button"
  :class="{ 'is-active': preference === option.value }"
  :title="`Theme: ${option.label}`"
  :aria-pressed="preference === option.value"
  @click="() => setThemePreference(option.value)"
>
  <component class="toggle-icon" :is="getThemeIcon(option.value)"/>
  <span class="toggle-label">{{ option.label }}</span>
</button>
</div>
</template>

<style scoped>
.toggle-group {
  display: inline-flex;
  align-items: center;
  gap: 2px;
  padding: 2px;
  border-radius: 8px;
  border: 1px solid var(--site-border);
  background: var(--site-bg-subtle);
}

.toggle-button {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  height: 26px;
  padding: 0 8px;
  border: 0;
  border-radius: 6px;
  background: transparent;
  color: var(--site-text-muted);
  font-family: inherit;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: background-color 0.15s, color 0.15s;
}

.toggle-button:hover {
  color: var(--site-text);
}

.toggle-button.is-active {
  background: var(--site-bg);
  color: var(--site-accent);
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.14);
}

.toggle-icon {
  width: 14px;
  height: 14px;
  flex-shrink: 0;
}

@media (max-width: 640px) {
  .toggle-label {
    display: none;
  }

  .toggle-button {
    padding: 0 6px;
  }
}
</style>