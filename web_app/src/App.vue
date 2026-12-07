<script setup lang="ts">
import { computed } from "vue";
import { useRoute } from "vue-router";
import SiteHeader, { type SiteSection } from "./components/SiteHeader";
import { resolvePageSlug } from "./workbenchPages";

const route = useRoute();
const siteBase = import.meta.env.BASE_URL;
const isWorkbenchRoute = computed(() => route.name === "workbench");
const activeSection = computed<SiteSection>(() => {
  if (route.name === "workbench") {
    return resolvePageSlug(route.params.page);
  }
  return "home";
});
</script>

<template>
  <div class="flex h-screen flex-col overflow-hidden bg-base-100 text-base-content">
    <SiteHeader mode="spa" :active-section="activeSection" :site-base="siteBase" />

    <main :class="isWorkbenchRoute ? 'flex-1 overflow-hidden' : 'flex-1 overflow-y-auto'">
      <RouterView />
    </main>
  </div>
</template>
