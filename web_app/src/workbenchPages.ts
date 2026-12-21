export const WORKBENCH_PAGES = [
  { slug: "tests-3d", label: "Tests 3D" },
  { slug: "tests-2d", label: "Tests 2D" },
  { slug: "phased-array-3d", label: "Phased Array 3D" },
  { slug: "single-ended-via-side-2d", label: "Via Side 2D" },
  { slug: "via-top-2d", label: "Via Top 2D" },
  { slug: "via-3d", label: "Via 3D" },
  { slug: "transmission-line-2d", label: "Transmission Line 2D" },
  { slug: "transmission-line-3d", label: "Transmission Line 3D" },
] as const;

export type WorkbenchPage = (typeof WORKBENCH_PAGES)[number];
export type WorkbenchPageSlug = WorkbenchPage["slug"];

export const DEFAULT_WORKBENCH_PAGE: WorkbenchPageSlug = WORKBENCH_PAGES[0].slug;

const VALID_SLUGS: ReadonlySet<string> = new Set(WORKBENCH_PAGES.map((page) => page.slug));

export function isWorkbenchPageSlug(value: unknown): value is WorkbenchPageSlug {
  return typeof value === "string" && VALID_SLUGS.has(value);
}

export function resolvePageSlug(value: unknown): WorkbenchPageSlug {
  return isWorkbenchPageSlug(value) ? value : DEFAULT_WORKBENCH_PAGE;
}

export function workbenchRoutePattern(): string {
  return WORKBENCH_PAGES.map((page) => page.slug).join("|");
}
