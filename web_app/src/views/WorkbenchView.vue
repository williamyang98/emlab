<script setup lang="ts">
import { computed, onMounted, ref, watch } from "vue";
import { useRoute } from "vue-router";
import { THEME_MESSAGE_TYPE, useTheme } from "../composables/useTheme";

const ROUTE_MESSAGE_TYPE = "impedance-lab:route";

type AppPageSlug = "tests" | "phased-array-2d";

function resolvePageSlug(param: unknown): AppPageSlug {
  return param === "phased-array-2d" ? "phased-array-2d" : "tests";
}

const route = useRoute();
const currentPage = computed<AppPageSlug>(() => resolvePageSlug(route.params.page));

// Freeze the initial iframe src so switching between #/app/tests and #/app/demo
// reuses the mounted WASM/WebGPU instance via postMessage instead of reloading.
const initialPage = resolvePageSlug(route.params.page);
const appFrameUrl = `${import.meta.env.BASE_URL}app/index.html?page=${initialPage}`;

const hasWebGpu = ref(true);
const iframeRef = ref<HTMLIFrameElement | null>(null);
const { preference, resolvedTheme } = useTheme();

function postThemeToIframe(): void {
  const target = iframeRef.value?.contentWindow;
  if (!target) {
    return;
  }
  target.postMessage(
    {
      type: THEME_MESSAGE_TYPE,
      preference: preference.value,
      resolved: resolvedTheme.value,
    },
    window.location.origin,
  );
}

function postRouteToIframe(): void {
  const target = iframeRef.value?.contentWindow;
  if (!target) {
    return;
  }
  target.postMessage(
    {
      type: ROUTE_MESSAGE_TYPE,
      page: currentPage.value,
    },
    window.location.origin,
  );
}

function onIframeLoad(): void {
  postThemeToIframe();
  postRouteToIframe();
}

watch([preference, resolvedTheme], () => {
  postThemeToIframe();
});

watch(currentPage, () => {
  postRouteToIframe();
});

onMounted(() => {
  hasWebGpu.value = "gpu" in navigator;
});
</script>

<template>
  <div class="relative flex h-full w-full flex-col bg-base-100">
    <div
      v-if="!hasWebGpu"
      class="alert alert-warning rounded-none border-b border-warning/30 py-2 text-sm"
    >
      <span>
        WebGPU was not detected in this browser. The workbench requires a WebGPU-enabled browser
        (Chrome/Edge 113+, Firefox Nightly, or Safari 18+) on localhost or HTTPS.
      </span>
    </div>

    <iframe
      ref="iframeRef"
      :src="appFrameUrl"
      title="Impedance Lab WebGPU Workbench"
      class="h-full w-full flex-1 border-0"
      allow="clipboard-read; clipboard-write"
      @load="onIframeLoad"
    />
  </div>
</template>
