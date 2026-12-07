<script setup lang="ts">
import { computed } from "vue";
import { useRoute } from "vue-router";

const route = useRoute();
const docsUrl = computed(() => `${import.meta.env.BASE_URL}docs/`);
const isTestsRoute = computed(() => route.name === "tests");
</script>

<template>
  <div class="flex h-screen flex-col overflow-hidden bg-base-100 text-base-content">
    <header class="navbar min-h-12 border-b border-base-300 bg-base-200 px-4">
      <div class="flex-1">
        <RouterLink to="/" class="btn btn-ghost btn-sm text-base font-semibold">
          Impedance Lab
        </RouterLink>
      </div>
      <nav class="flex-none">
        <ul class="menu menu-horizontal gap-1 px-1 py-0">
          <li>
            <RouterLink to="/" active-class="active">Home</RouterLink>
          </li>
          <li>
            <RouterLink to="/tests" active-class="active">Tests Workbench</RouterLink>
          </li>
          <li>
            <a :href="docsUrl">Docs</a>
          </li>
        </ul>
      </nav>
    </header>

    <main :class="isTestsRoute ? 'flex-1 overflow-hidden' : 'flex-1 overflow-y-auto'">
      <RouterView />
    </main>
  </div>
</template>
