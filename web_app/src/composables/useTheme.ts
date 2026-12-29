import { computed, onMounted, onUnmounted, ref, watchEffect } from "vue";

export type ThemePreference = "system" | "light" | "dark";

/** Where VitePress keeps the choice, which the workbench (`engine/workbench_app/src/web.rs`) uses too. */
const THEME_STORAGE_KEY = "vitepress-theme-appearance";

function storageToPreference(raw: string | null): ThemePreference {
  return raw === "dark" || raw === "light" ? raw : "system";
}

/** The choice of theme, which the page follows while the component that calls this is mounted. */
export function useTheme() {
  const mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");
  const systemPrefersDark = ref(mediaQuery.matches);
  const preference = ref(storageToPreference(localStorage.getItem(THEME_STORAGE_KEY)));
  const isDark = computed(() =>
    preference.value === "system" ? systemPrefersDark.value : preference.value === "dark",
  );

  watchEffect(() => {
    document.documentElement.dataset.theme = isDark.value ? "dark" : "light";
    document.documentElement.classList.toggle("dark", isDark.value);
  });

  function setThemePreference(next: ThemePreference): void {
    preference.value = next;
    localStorage.setItem(THEME_STORAGE_KEY, next === "system" ? "auto" : next);
  }

  function onMediaChange(event: MediaQueryListEvent): void {
    systemPrefersDark.value = event.matches;
  }

  // Only sent when another tab changes it, such as the docs or the workbench
  function onStorageChange(event: StorageEvent): void {
    if (event.key === THEME_STORAGE_KEY) {
      preference.value = storageToPreference(event.newValue);
    }
  }

  onMounted(() => {
    mediaQuery.addEventListener("change", onMediaChange);
    window.addEventListener("storage", onStorageChange);
  });
  onUnmounted(() => {
    mediaQuery.removeEventListener("change", onMediaChange);
    window.removeEventListener("storage", onStorageChange);
  });

  return { preference, setThemePreference };
}
