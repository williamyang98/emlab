<script setup lang="ts">
import SiteHeader from "./components/SiteHeader.vue";
import HomeView from "./views/HomeView.vue";
</script>

<template>
  <div class="flex h-screen flex-col overflow-hidden bg-base-100 text-base-content">
    <SiteHeader />
    <main class="flex-1 overflow-y-auto">
      <HomeView />
    </main>
  </div>
</template>
