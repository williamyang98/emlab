<script setup lang="ts">
import { computed } from "vue";

const docsUrl = computed(() => `${import.meta.env.BASE_URL}docs/`);
</script>

<template>
  <section class="mx-auto flex max-w-4xl flex-col gap-8 px-6 py-16">
    <div class="space-y-3">
      <h1 class="text-4xl font-bold tracking-tight">Impedance Lab — EC-FDTD 3D</h1>
      <p class="max-w-2xl text-base-content/75">
        GPU-accelerated 3D Equivalent-Circuit Finite-Difference Time-Domain electromagnetic solver
        built in Rust and WebGPU.
      </p>
    </div>

    <div class="grid gap-6 md:grid-cols-2">
      <RouterLink
        to="/app/tests"
        class="card border border-base-300 bg-base-200 transition hover:border-primary"
      >
        <div class="card-body">
          <h2 class="card-title">Validation Tests Workbench</h2>
          <p class="text-sm text-base-content/75">
            Run all 32 built-in RF &amp; physics validation scenarios directly in your browser using
            WebGPU and WASM, with live 3D volume, 2D slice, polar, and 3D radiation lobe views.
          </p>
          <div class="card-actions justify-end pt-2">
            <span class="btn btn-primary btn-sm">Launch Workbench</span>
          </div>
        </div>
      </RouterLink>

      <RouterLink
        to="/app/phased-array-2d"
        class="card border border-base-300 bg-base-200 transition hover:border-primary"
      >
        <div class="card-body">
          <h2 class="card-title">2D Phased Array Simulator</h2>
          <p class="text-sm text-base-content/75">
            Steer a 2D planar microstrip patch array in real time without rebaking the grid, with
            live leaky-NTFF 3D radiation lobes and theoretical Balanis pattern error tracking.
          </p>
          <div class="card-actions justify-end pt-2">
            <span class="btn btn-outline btn-sm">Open Phased Array</span>
          </div>
        </div>
      </RouterLink>

      <RouterLink
        to="/app/geometry"
        class="card border border-base-300 bg-base-200 transition hover:border-primary"
      >
        <div class="card-body">
          <h2 class="card-title">3D Geometry &amp; Yee Mesher</h2>
          <p class="text-sm text-base-content/75">
            Inspect analytical CSG raymarched geometry side-by-side with the smoothly graded
            non-uniform Yee grid (DDA), 2D metal Thirds Rule, and Painter's List controls.
          </p>
          <div class="card-actions justify-end pt-2">
            <span class="btn btn-outline btn-sm">Open Geometry Mesher</span>
          </div>
        </div>
      </RouterLink>

      <a
        :href="docsUrl"
        class="card border border-base-300 bg-base-200 transition hover:border-primary"
      >
        <div class="card-body">
          <h2 class="card-title">Mathematical Documentation</h2>
          <p class="text-sm text-base-content/75">
            Step-by-step derivations for 3D FDTD, 3D EC-FDTD, and CFS-CPML cross-referenced against
            symbolically verified SymPy equations.
          </p>
          <div class="card-actions justify-end pt-2">
            <span class="btn btn-outline btn-sm">Open Docs</span>
          </div>
        </div>
      </a>
    </div>
  </section>
</template>
