import { readFileSync, readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { normalizePath, type Plugin } from "vite";
import { defineConfig } from "vitepress";
import markdown_it_mathjax3 from "markdown-it-mathjax3";

const rawSiteBase = process.env.VITE_BASE_URL ?? "/";
const siteBase = rawSiteBase.endsWith("/") ? rawSiteBase : `${rawSiteBase}/`;

// The pages `npm run build:pydocs` wrote, one per Python module
const pythonApiDir = fileURLToPath(new URL("../python/api", import.meta.url));
const pythonModules = readdirSync(pythonApiDir)
  .map((file) => file.replace(/\.md$/, ""))
  .filter((name) => name !== "index")
  .sort();

// Every page in `todo/` by its heading, so that a new one needs no change here
const todoDir = fileURLToPath(new URL("../todo", import.meta.url));
const listTodoPages = (): { text: string; link: string }[] =>
  readdirSync(todoDir)
    .filter((file) => file.endsWith(".md") && file !== "index.md")
    .sort()
    .map((file) => {
      const name = file.replace(/\.md$/, "");
      const heading = /^# (.+?)\r?$/m.exec(readFileSync(`${todoDir}/${file}`, "utf8"));
      return { text: heading?.[1] ?? name, link: `/todo/${name}` };
    });
const todoPages = listTodoPages();

// VitePress only reads this file again when it changes itself. So report it as changed when a page in
// `todo/` is added, deleted or renamed, or the sidebar of a running server would keep the old list
const refreshTodoSidebar: Plugin = {
  name: "refresh-todo-sidebar",
  configureServer(server) {
    server.watcher.on("all", (_event, file) => {
      if (
        normalizePath(file).startsWith(`${normalizePath(todoDir)}/`) &&
        JSON.stringify(listTodoPages()) !== JSON.stringify(todoPages)
      ) {
        server.watcher.emit("change", fileURLToPath(import.meta.url));
      }
    });
  },
};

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
  vite: { plugins: [refreshTodoSidebar] },
  themeConfig: {
    nav: [
      { text: "Python", link: "/python/" },
      { text: "Derivations", link: "/derivations/3d_ec_fdtd" },
      { text: "Contributing", link: "/guide/contributing" },
      { text: "Design", link: "/design/" },
      { text: "Validation", link: "/validation/" },
      { text: "Pitfalls", link: "/pitfalls/" },
    ],
    sidebar: [
      {
        text: "Python Library",
        items: [
          { text: "Getting Started", link: "/python/" },
          { text: "PCB Designs", link: "/python/designs" },
          { text: "Power on a Board", link: "/python/power" },
          { text: "Your Own 3D Scene", link: "/python/scenes" },
          { text: "Streams and Async", link: "/python/streams" },
          { text: "Viewing and Profiling", link: "/python/viewing" },
          {
            text: "API Reference",
            link: "/python/api/",
            collapsed: true,
            items: pythonModules.map((name) => ({ text: name, link: `/python/api/${name}` })),
          },
        ],
      },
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
          { text: "Connect an AI Agent", link: "/guide/connect_an_agent" },
          { text: "Architecture", link: "/guide/architecture" },
          { text: "Contributing", link: "/guide/contributing" },
          { text: "Testing", link: "/guide/testing" },
          { text: "Benchmarking", link: "/guide/benchmark" },
          { text: "Fast Shaders", link: "/guide/fast_shaders" },
          { text: "Designing a Page", link: "/guide/designing_a_page" },
          { text: "egui Style Guide", link: "/guide/egui_style_guide" },
        ],
      },
      {
        text: "Design",
        items: [
          { text: "Overview", link: "/design/" },
          { text: "PCB & 3D Visualisation", link: "/design/pcb_visualisation" },
          { text: "Job Pool & Web Workers", link: "/design/web_workers" },
          { text: "Help from an Assistant", link: "/design/assistant" },
          {
            text: "Solvers",
            items: [
              { text: "2.5D Via Solver", link: "/design/solver/via_25d" },
              { text: "Hatched Planes in 2D", link: "/design/solver/planar_mom" },
              { text: "Lines in 2D and 3D", link: "/design/solver/transmission_line" },
              { text: "2.5D Current and Heat", link: "/design/solver/electrothermal_25d" },
            ],
          },
          {
            text: "Analyses",
            items: [
              { text: "2.5D Trace Impedance", link: "/design/analysis/trace_impedance" },
              { text: "Power on a Board", link: "/design/analysis/board_power" },
              { text: "Tuning a Via", link: "/design/analysis/via_tuning" },
            ],
          },
        ],
      },
      {
        text: "Validation",
        items: [
          { text: "Overview", link: "/validation/" },
          { text: "Lines and Pairs", link: "/validation/lines" },
          { text: "Vias", link: "/validation/vias" },
          { text: "Traces on Imported Boards", link: "/validation/traces" },
          { text: "Antennas", link: "/validation/antennas" },
          { text: "Power on a Board", link: "/validation/power" },
        ],
      },
      {
        text: "To Do",
        items: [{ text: "Overview", link: "/todo/" }, ...todoPages],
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
          { text: "PIT-013: kittest GPU Setup", link: "/pitfalls/PIT-013" },
          { text: "PIT-014: DirectX 12 Shader Compiler", link: "/pitfalls/PIT-014" },
          { text: "PIT-015: Cleared Workgroup Arrays", link: "/pitfalls/PIT-015" },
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
