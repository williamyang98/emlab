import { createRouter, createWebHashHistory } from "vue-router";
import HomeView from "./views/HomeView.vue";
import WorkbenchView from "./views/WorkbenchView.vue";
import { DEFAULT_WORKBENCH_PAGE, workbenchRoutePattern } from "./workbenchPages";

export const router = createRouter({
  history: createWebHashHistory(import.meta.env.BASE_URL),
  routes: [
    {
      path: "/",
      name: "home",
      component: HomeView,
    },
    {
      path: "/app",
      redirect: `/app/${DEFAULT_WORKBENCH_PAGE}`,
    },
    {
      // Its name before: keep old links working.
      path: "/app/phased-array-2d",
      redirect: "/app/phased-array-3d",
    },
    {
      // Pages of their own before: keep old links working.
      path: "/app/:old(tests-3d|tests-2d)",
      redirect: "/app/tests",
    },
    {
      // Each solver had a page of its own before: keep old links working.
      path: "/app/:old(via-25d|via-3d)",
      redirect: "/app/via",
    },
    {
      path: "/app/:old(transmission-line-2d|transmission-line-3d)",
      redirect: "/app/transmission-line",
    },
    {
      path: `/app/:page(${workbenchRoutePattern()})`,
      name: "workbench",
      component: WorkbenchView,
    },
    {
      path: "/:pathMatch(.*)*",
      redirect: "/",
    },
  ],
});
