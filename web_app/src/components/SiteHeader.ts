import { Monitor, Moon, Sun } from "@lucide/vue";
import { defineComponent, h, watch, type PropType } from "vue";
import { RouterLink } from "vue-router";
import { useTheme, type ThemePreference } from "../composables/useTheme";

export type SiteSection = "home" | "tests" | "demo" | "docs";

const THEME_OPTIONS: ReadonlyArray<{ value: ThemePreference; label: string }> = [
  { value: "system", label: "System" },
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
];

export default defineComponent({
  name: "SiteHeader",
  props: {
    mode: {
      type: String as PropType<"spa" | "docs">,
      required: true,
    },
    activeSection: {
      type: String as PropType<SiteSection>,
      required: true,
    },
    siteBase: {
      type: String,
      required: true,
    },
    fixed: {
      type: Boolean,
      default: false,
    },
    onResolvedThemeChange: {
      type: Function as PropType<(isDark: boolean) => void>,
      default: undefined,
    },
  },
  setup(props) {
    const { preference, resolvedTheme, setThemePreference } = useTheme();

    watch(
      resolvedTheme,
      (theme) => {
        props.onResolvedThemeChange?.(theme === "dark");
      },
      { immediate: true },
    );

    const renderNavLink = (section: SiteSection, label: string) => {
      const isActive = props.activeSection === section;
      const classes = ["site-header__link", { "is-active": isActive }];

      if (section === "docs") {
        return h(
          "a",
          {
            href: `${props.siteBase}docs/`,
            target: props.mode === "docs" ? undefined : "_self",
            class: classes,
          },
          label,
        );
      }

      const routePath =
        section === "home" ? "/" : section === "tests" ? "/app/tests" : "/app/demo";
      if (props.mode === "spa") {
        return h(RouterLink, { to: routePath, class: classes }, () => label);
      }

      const href = section === "home" ? props.siteBase : `${props.siteBase}#${routePath}`;
      return h("a", { href, target: "_self", class: classes }, label);
    };

    return () =>
      h("header", { class: ["site-header", { "site-header--fixed": props.fixed }] }, [
        props.mode === "spa"
          ? h(RouterLink, { to: "/", class: "site-header__brand" }, () => "Impedance Lab")
          : h(
              "a",
              { href: props.siteBase, target: "_self", class: "site-header__brand" },
              "Impedance Lab",
            ),
        h("div", { class: "site-header__right" }, [
          h("nav", { class: "site-header__nav", "aria-label": "Main navigation" }, [
            renderNavLink("home", "Home"),
            renderNavLink("tests", "Tests Workbench"),
            renderNavLink("demo", "Demo"),
            renderNavLink("docs", "Docs"),
          ]),
          h("span", { class: "site-header__divider", "aria-hidden": "true" }),
          h(
            "div",
            { class: "site-theme-toggle", role: "group", "aria-label": "Color theme" },
            THEME_OPTIONS.map((opt) => {
              const Icon = opt.value === "system" ? Monitor : opt.value === "light" ? Sun : Moon;
              return h(
                "button",
                {
                  key: opt.value,
                  type: "button",
                  class: ["site-theme-toggle__btn", { "is-active": preference.value === opt.value }],
                  title: `Theme: ${opt.label}`,
                  "aria-pressed": preference.value === opt.value,
                  onClick: () => {
                    setThemePreference(opt.value);
                  },
                },
                [
                  h(Icon, { class: "site-theme-toggle__icon" }),
                  h("span", { class: "site-theme-toggle__label" }, opt.label),
                ],
              );
            }),
          ),
        ]),
      ]);
  },
});
