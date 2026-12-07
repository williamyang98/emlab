import { useData, type Theme } from "vitepress";
import DefaultTheme from "vitepress/theme";
import { defineComponent, h } from "vue";
import SiteHeader from "../../../src/components/SiteHeader";
import "./index.css";

const DocsLayout = defineComponent({
  name: "DocsLayout",
  setup() {
    const { isDark } = useData();
    const docsBase = import.meta.env.BASE_URL;
    const siteBase = docsBase.endsWith("docs/") ? docsBase.slice(0, -5) : "/";

    return () =>
      h(DefaultTheme.Layout, null, {
        "layout-top": () =>
          h(SiteHeader, {
            mode: "docs",
            activeSection: "docs",
            siteBase,
            fixed: true,
            onResolvedThemeChange: (dark: boolean) => {
              isDark.value = dark;
            },
          }),
      });
  },
});

const theme: Theme = {
  extends: DefaultTheme,
  Layout: DocsLayout,
};

export default theme;
