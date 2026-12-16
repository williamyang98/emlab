import { defineConfig } from "vitepress";
import markdown_it_mathjax3 from "markdown-it-mathjax3";

const rawSiteBase = process.env.VITE_BASE_URL ?? "/";
const siteBase = rawSiteBase.endsWith("/") ? rawSiteBase : `${rawSiteBase}/`;

export default defineConfig({
  // site-level options
  base: `${siteBase}docs/`,
  outDir: "../dist/docs",
  title: "Impedance Lab Docs",
  description: "Documentation",
  lang: "en-US",
  markdown: {
    config: (md) => {
      md.use(markdown_it_mathjax3);
    },
  },
  themeConfig: {
    nav: [
      { text: "Derivations", link: "/derivations/3d_ec_fdtd" },
      { text: "Contributing", link: "/guide/contributing" },
      { text: "Pitfalls", link: "/pitfalls/" },
    ],
    sidebar: [
      {
        text: "Derivations",
        items: [
          { text: "3D FDTD", link: "/derivations/3d_fdtd" },
          { text: "3D EC-FDTD", link: "/derivations/3d_ec_fdtd" },
          { text: "3D EC-FDTD CPML", link: "/derivations/3d_ec_fdtd_cpml" },
          { text: "3D Electrostatic", link: "/derivations/3d_electrostatic" },
        ],
      },
      {
        text: "Guide",
        items: [
          { text: "Contributing", link: "/guide/contributing" },
          { text: "Benchmarking", link: "/guide/benchmark" },
          { text: "egui Style Guide", link: "/guide/egui_style_guide" },
        ],
      },
      {
        text: "Pitfalls",
        items: [
          { text: "Overview", link: "/pitfalls/" },
          { text: "PIT-001: WebGPU 8-Buffer Limit", link: "/pitfalls/PIT-001" },
          { text: "PIT-002: CPML Alpha Pole Shift", link: "/pitfalls/PIT-002" },
          { text: "PIT-003: WGSL Struct Alignment", link: "/pitfalls/PIT-003" },
          { text: "PIT-004: Windows Naga Stack Overflow", link: "/pitfalls/PIT-004" },
          { text: "PIT-005: WASM UI Portability", link: "/pitfalls/PIT-005" },
          { text: "PIT-006: Trunk SRI & Linters", link: "/pitfalls/PIT-006" },
          { text: "PIT-007: FDTD Meshing & Thirds Rule", link: "/pitfalls/PIT-007" },
          { text: "PIT-008: Trunk Web Workers & Hashed WASM", link: "/pitfalls/PIT-008" },
          { text: "PIT-009: Vulkan Validation Layer Race", link: "/pitfalls/PIT-009" },
          { text: "PIT-010: Python GIL & GPU Poller", link: "/pitfalls/PIT-010" },
          { text: "PIT-011: wgpu Handle Equality", link: "/pitfalls/PIT-011" },
          { text: "PIT-012: Timed Device Polls", link: "/pitfalls/PIT-012" },
        ],
      },
    ],
    search: {
      provider: "local",
    },
  },
  vue: {
    template: {
      compilerOptions: {
        isCustomElement: (tag): boolean => {
          return tag.startsWith("mjx-");
        },
      },
    },
  },
});
