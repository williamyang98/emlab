<script setup lang="ts">
import { computed, onMounted, ref, watch } from "vue";
import { useRoute } from "vue-router";
import { THEME_MESSAGE_TYPE, useTheme } from "../composables/useTheme";
import { resolvePageSlug, type WorkbenchPageSlug } from "../workbenchPages";

const ROUTE_MESSAGE_TYPE = "impedance-lab:route";

const route = useRoute();
const currentPage = computed<WorkbenchPageSlug>(() => resolvePageSlug(route.params.page));

// Freeze the initial iframe src so switching between #/app/tests and #/app/demo
// reuses the mounted WASM/WebGPU instance via postMessage instead of reloading.
// Make sure npm run build:wasm has occurred so iframe points to the index.html with the wasm workbench app in it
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
