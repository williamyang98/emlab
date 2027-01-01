<script setup lang="ts">
interface Card {
  /** Relative to the home page. */
  href: string;
  title: string;
  text: string;
  action: string;
}

// The workbench draws its own tabs from `PageId` in engine/workbench_app/src/app.rs. A test there checks that there is
// a card for each, in the same order.
const WORKBENCH_CARDS: Card[] = [
  {
    href: "app/#/tests",
    title: "Validation Tests",
    text: "Run every validation test of the 3D FDTD and 2D electrostatic solvers in your browser, see which pass and "
      + "how long they take, then open one to look at its fields, mesh and plots.",
    action: "Open Tests",
  },
  {
    href: "app/#/pcb-import",
    title: "PCB Import",
    text: "Open a KiCad board or Gerber files to inspect its layers, nets and stackup, then check trace impedance and 2D "
      + "cross-sections, see how a current heats it, and mesh a crop of the board for 3D FDTD.",
    action: "Open PCB Import",
  },
  {
    href: "app/#/phased-array-3d",
    title: "3D Phased Array Simulator",
    text: "Steer a 2D planar microstrip patch array in real time without rebaking the grid, with live leaky-NTFF 3D "
      + "radiation lobes and theoretical Balanis pattern error tracking.",
    action: "Open Phased Array",
  },
  {
    href: "app/#/via",
    title: "Via Designer",
    text: "Design a via and compare two solvers on it: 2.5D follows your edits, and 3D FDTD checks the result. TDR, "
      + "S-parameters and fields of both are beside each other.",
    action: "Open Via",
  },
  {
    href: "app/#/transmission-line",
    title: "Transmission Line Designer",
    text: "Design a microstrip, stripline, pair or coplanar line over solid or hatched planes once, and compare two "
      + "solvers on it: 2D follows your edits, and 3D FDTD simulates it over frequency.",
    action: "Open Transmission Line",
  },
];

const DOCS_CARDS: Card[] = [
  {
    href: "docs/",
    title: "Documentation",
    text: "The Python library, derivations checked against SymPy equations, validation results, and guides for "
      + "contributors.",
    action: "Open Docs",
  },
  {
    href: "rustdocs/ec_fdtd_3d/",
    title: "Rust Docs",
    text: "The API reference of every crate, starting at the 3D EC-FDTD solver.",
    action: "Open Rust Docs",
  },
];

const SECTIONS = [
  { title: "Workbench", cards: WORKBENCH_CARDS },
  { title: "Docs", cards: DOCS_CARDS },
];

const siteBase = import.meta.env.BASE_URL;
</script>

<template>
  <div class="mx-auto flex max-w-4xl flex-col gap-10 px-6 py-16">
    <div class="space-y-3">
      <h1 class="text-4xl font-bold tracking-tight">Impedance Lab — EC-FDTD 3D</h1>
      <p class="max-w-2xl text-base-content/75">
        GPU-accelerated 3D Equivalent-Circuit Finite-Difference Time-Domain electromagnetic solver
        built in Rust and WebGPU.
      </p>
    </div>

    <section v-for="section of SECTIONS" :key="section.title" class="space-y-4">
      <h2 class="text-xl font-semibold">{{ section.title }}</h2>
      <div class="grid gap-6 md:grid-cols-2">
        <a
          v-for="card of section.cards"
          :key="card.href"
          :href="`${siteBase}${card.href}`"
          class="card border border-base-300 bg-base-200 transition hover:border-primary"
        >
          <div class="card-body">
            <h3 class="card-title">{{ card.title }}</h3>
            <p class="text-sm text-base-content/75">{{ card.text }}</p>
            <div class="card-actions justify-end pt-2">
              <span class="btn btn-outline btn-sm">{{ card.action }}</span>
            </div>
          </div>
        </a>
      </div>
    </section>
  </div>
</template>
