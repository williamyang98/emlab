export const WORKBENCH_PAGES = [
  { slug: "tests", label: "Tests" },
  { slug: "phased-array-2d", label: "Phased Array 2D" },
  { slug: "geometry", label: "Geometry & Mesher" },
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
