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
        to="/app/tests-3d"
        class="card border border-base-300 bg-base-200 transition hover:border-primary"
      >
        <div class="card-body">
          <h2 class="card-title">Validation Tests 3D Workbench</h2>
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
        to="/app/tests-2d"
        class="card border border-base-300 bg-base-200 transition hover:border-primary"
      >
        <div class="card-body">
          <h2 class="card-title">Validation Tests 2D Workbench</h2>
          <p class="text-sm text-base-content/75">
            Run the 2D electrostatic validation and scaling scenarios (parallel plate, coax,
            transmission lines, via cross-sections, and coupled buses) with live potential &amp;
            E-field inspection.
          </p>
          <div class="card-actions justify-end pt-2">
            <span class="btn btn-outline btn-sm">Open Tests 2D</span>
          </div>
        </div>
      </RouterLink>

      <RouterLink
        to="/app/pcb-import"
        class="card border border-base-300 bg-base-200 transition hover:border-primary"
      >
        <div class="card-body">
          <h2 class="card-title">PCB Import</h2>
          <p class="text-sm text-base-content/75">
            Open a board's Gerber files to inspect its layers, nets and stackup, then check trace
            impedance and 2D cross-sections, and mesh a crop of the board for 3D FDTD.
          </p>
          <div class="card-actions justify-end pt-2">
            <span class="btn btn-outline btn-sm">Open PCB Import</span>
          </div>
        </div>
      </RouterLink>

      <RouterLink
        to="/app/phased-array-3d"
        class="card border border-base-300 bg-base-200 transition hover:border-primary"
      >
        <div class="card-body">
          <h2 class="card-title">3D Phased Array Simulator</h2>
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
        to="/app/via-25d"
        class="card border border-base-300 bg-base-200 transition hover:border-primary"
      >
        <div class="card-body">
          <h2 class="card-title">2.5D Via Designer</h2>
          <p class="text-sm text-base-content/75">
            Fast hybrid 2D electrostatic + cascaded ABCD via solver sharing Via 3D's presets and 3D
            pre-visualiser, extracting TDR, S-parameters, core Z0(f), and multi-slice 2D fields in
            milliseconds with one-click handoff to Via 3D.
          </p>
          <div class="card-actions justify-end pt-2">
            <span class="btn btn-outline btn-sm">Open Via 2.5D</span>
          </div>
        </div>
      </RouterLink>

      <RouterLink
        to="/app/via-3d"
        class="card border border-base-300 bg-base-200 transition hover:border-primary"
      >
        <div class="card-body">
          <h2 class="card-title">3D Via Designer</h2>
          <p class="text-sm text-base-content/75">
            Design and simulate 3D PCB via transitions with port-1 TDR impedance profiling along the
            full signal path, two-plane core Z0(f), and 2-port S-parameters.
          </p>
          <div class="card-actions justify-end pt-2">
            <span class="btn btn-outline btn-sm">Open Via Designer</span>
          </div>
        </div>
      </RouterLink>

      <RouterLink
        to="/app/transmission-line-2d"
        class="card border border-base-300 bg-base-200 transition hover:border-primary"
      >
        <div class="card-body">
          <h2 class="card-title">2D Transmission Line Designer</h2>
          <p class="text-sm text-base-content/75">
            Fast 2D quasi-TEM electrostatic cross-section solver for microstrip, stripline,
            trapezoidal etched traces, differential pairs, and GCPW with live V and |E| field maps.
          </p>
          <div class="card-actions justify-end pt-2">
            <span class="btn btn-outline btn-sm">Open 2D Line Designer</span>
          </div>
        </div>
      </RouterLink>

      <RouterLink
        to="/app/transmission-line-3d"
        class="card border border-base-300 bg-base-200 transition hover:border-primary"
      >
        <div class="card-body">
          <h2 class="card-title">3D Transmission Line Designer</h2>
          <p class="text-sm text-base-content/75">
            Design microstrip, stripline, differential pairs, and coplanar ground/guard traces with
            stitching vias, extracting broadband Z0(f), Z_diff/Z_comm, ε_eff(f), and S-parameters.
          </p>
          <div class="card-actions justify-end pt-2">
            <span class="btn btn-outline btn-sm">Open Line Designer</span>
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
