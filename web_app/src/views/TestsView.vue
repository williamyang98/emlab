<script setup lang="ts">
import { computed, onMounted, ref, watch } from "vue";
import { THEME_MESSAGE_TYPE, useTheme } from "../composables/useTheme";

const testsFrameUrl = computed(() => `${import.meta.env.BASE_URL}tests/index.html`);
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

watch([preference, resolvedTheme], () => {
  postThemeToIframe();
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
      :src="testsFrameUrl"
      title="EC-FDTD 3D Validation Tests Workbench"
      class="h-full w-full flex-1 border-0"
      allow="clipboard-read; clipboard-write"
      @load="postThemeToIframe"
    />
  </div>
</template>
