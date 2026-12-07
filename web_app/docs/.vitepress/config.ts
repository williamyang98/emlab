import { defineConfig } from "vitepress";
import markdown_it_mathjax3 from "markdown-it-mathjax3";

const rawSiteBase = process.env.VITE_BASE_URL ?? "/";
const siteBase = rawSiteBase.endsWith("/") ? rawSiteBase : `${rawSiteBase}/`;

const links = [
  { text: "3D FDTD", link: "/3d_fdtd" },
  { text: "3D EC-FDTD", link: "/3d_ec_fdtd" },
  { text: "3D EC-FDTD CPML", link: "/3d_ec_fdtd_cpml" },
  { text: "3D Electrostatic", link: "/3d_electrostatic" },
];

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
      { text: "Home", link: "../", target: "_self" },
      { text: "Tests Workbench", link: "../#/tests", target: "_self" },
    ],
    sidebar: [
      {
        items: links,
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
