import { h } from "vue";
import type { Theme } from "vitepress";
import DefaultTheme from "vitepress/theme";
import "./index.css";

const docsBase = import.meta.env.BASE_URL;
const siteBase = docsBase.endsWith("docs/") ? docsBase.slice(0, -5) : "/";

const theme: Theme = {
  extends: DefaultTheme,
  Layout() {
    return h(DefaultTheme.Layout, null, {
      "nav-bar-content-after": () =>
        h("div", { class: "flex items-center gap-3 pl-4 text-sm font-medium" }, [
          h("a", { href: siteBase, class: "vp-app-nav-link" }, "Home"),
          h("a", { href: `${siteBase}#/tests`, class: "vp-app-nav-link" }, "Tests Workbench"),
        ]),
    });
  },
};

export default theme;
