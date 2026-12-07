<script setup lang="ts">
import { computed } from "vue";
import { useRoute } from "vue-router";
import SiteHeader, { type SiteSection } from "./components/SiteHeader";

const route = useRoute();
const siteBase = import.meta.env.BASE_URL;
const isTestsRoute = computed(() => route.name === "tests");
const activeSection = computed<SiteSection>(() => (route.name === "tests" ? "tests" : "home"));
</script>

<template>
  <div class="flex h-screen flex-col overflow-hidden bg-base-100 text-base-content">
    <SiteHeader mode="spa" :active-section="activeSection" :site-base="siteBase" />

    <main :class="isTestsRoute ? 'flex-1 overflow-hidden' : 'flex-1 overflow-y-auto'">
      <RouterView />
    </main>
  </div>
</template>
