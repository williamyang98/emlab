<script setup lang="ts">
import { computed, onMounted, ref } from "vue";

const testsFrameUrl = computed(() => `${import.meta.env.BASE_URL}tests/index.html`);
const hasWebGpu = ref(true);

onMounted(() => {
  hasWebGpu.value = "gpu" in navigator;
});
</script>

<template>
  <div class="relative flex h-full w-full flex-col bg-[#0b1020]">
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
      :src="testsFrameUrl"
      title="EC-FDTD 3D Validation Tests Workbench"
      class="h-full w-full flex-1 border-0"
      allow="clipboard-read; clipboard-write"
    />
  </div>
</template>
