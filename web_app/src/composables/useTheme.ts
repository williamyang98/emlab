import { computed, onMounted, onUnmounted, ref } from "vue";

export type ThemePreference = "system" | "light" | "dark";

/** Where VitePress keeps the choice, which the workbench (`engine/workbench_app/src/web.rs`) uses too. */
const THEME_STORAGE_KEY = "vitepress-theme-appearance";

function storageToPreference(raw: string | null): ThemePreference {
  if (raw === "dark" || raw === "light") {
    return raw;
  }
  return "system";
}

function preferenceToStorage(pref: ThemePreference): string {
  return pref === "system" ? "auto" : pref;
}

const preference = ref<ThemePreference>(
  typeof window !== "undefined"
    ? storageToPreference(window.localStorage.getItem(THEME_STORAGE_KEY))
    : "system",
);

const systemPrefersDark = ref<boolean>(
  typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia("(prefers-color-scheme: dark)").matches
    : true,
);

const resolvedTheme = computed<"dark" | "light">(() => {
  if (preference.value === "system") {
    return systemPrefersDark.value ? "dark" : "light";
  }
  return preference.value;
});

function applyToDocument(): void {
  if (typeof document === "undefined") {
    return;
  }
  const theme = resolvedTheme.value;
  document.documentElement.dataset.theme = theme;
  document.documentElement.classList.toggle("dark", theme === "dark");
}

function setThemePreference(next: ThemePreference): void {
  preference.value = next;
  if (typeof window !== "undefined") {
    window.localStorage.setItem(THEME_STORAGE_KEY, preferenceToStorage(next));
  }
  applyToDocument();
}

let listenerCount = 0;
let mediaQuery: MediaQueryList | null = null;

function onMediaChange(ev: MediaQueryListEvent): void {
  systemPrefersDark.value = ev.matches;
  applyToDocument();
}

function onStorageChange(ev: StorageEvent): void {
  if (ev.key === THEME_STORAGE_KEY) {
    preference.value = storageToPreference(ev.newValue);
    applyToDocument();
  }
}

export function useTheme() {
  onMounted(() => {
    applyToDocument();
    if (listenerCount === 0 && typeof window !== "undefined") {
      if (typeof window.matchMedia === "function") {
        mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");
        systemPrefersDark.value = mediaQuery.matches;
        mediaQuery.addEventListener("change", onMediaChange);
      }
      window.addEventListener("storage", onStorageChange);
      applyToDocument();
    }
    listenerCount += 1;
  });

  onUnmounted(() => {
    listenerCount = Math.max(0, listenerCount - 1);
    if (listenerCount === 0 && typeof window !== "undefined") {
      mediaQuery?.removeEventListener("change", onMediaChange);
      mediaQuery = null;
      window.removeEventListener("storage", onStorageChange);
    }
  });

  return {
    preference,
    setThemePreference,
  };
}
