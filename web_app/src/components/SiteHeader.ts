import { BookOpen, ExternalLink, Monitor, Moon, Sun } from "@lucide/vue";
import { defineComponent, h, watch, type PropType } from "vue";
import { RouterLink } from "vue-router";
import { useTheme, type ThemePreference } from "../composables/useTheme";

export type SiteSection = "home" | "tests" | "phased-array-2d" | "docs";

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

    const renderAppTab = (section: "tests" | "phased-array-2d", label: string) => {
      const isActive = props.activeSection === section;
      const classes = ["site-header__link", { "is-active": isActive }];
      const routePath = section === "tests" ? "/app/tests" : "/app/phased-array-2d";

      if (props.mode === "spa") {
        return h(RouterLink, { to: routePath, class: classes }, () => label);
      }

      return h(
        "a",
        { href: `${props.siteBase}#${routePath}`, target: "_self", class: classes },
        label,
      );
    };

    const renderDocsButton = () => {
      const isDocs = props.activeSection === "docs";
      const attrs =
        props.mode === "docs"
          ? {
              href: `${props.siteBase}docs/`,
              class: ["site-header__docs-btn", { "is-active": isDocs }],
            }
          : {
              href: `${props.siteBase}docs/`,
              target: "_blank",
              rel: "noopener noreferrer",
              class: ["site-header__docs-btn", { "is-active": isDocs }],
              title: "Open Documentation in a new tab",
            };

      return h("a", attrs, [
        h(BookOpen, { class: "site-theme-toggle__icon" }),
        h("span", "Docs"),
        ...(props.mode === "spa"
          ? [h(ExternalLink, { class: "site-header__external-icon" })]
          : []),
      ]);
    };

    return () =>
      h("header", { class: ["site-header", { "site-header--fixed": props.fixed }] }, [
        h("div", { class: "site-header__left" }, [
          props.mode === "spa"
            ? h(RouterLink, { to: "/", class: "site-header__brand" }, () => "Impedance Lab")
            : h(
                "a",
                { href: props.siteBase, target: "_self", class: "site-header__brand" },
                "Impedance Lab",
              ),
          h("span", { class: "site-header__divider", "aria-hidden": "true" }),
          h("nav", { class: "site-header__nav", "aria-label": "Workbench pages" }, [
            renderAppTab("tests", "Tests"),
            renderAppTab("phased-array-2d", "Phased Array 2D"),
          ]),
        ]),
        h("div", { class: "site-header__right" }, [
          renderDocsButton(),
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
