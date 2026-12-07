import { createRouter, createWebHashHistory } from "vue-router";
import HomeView from "./views/HomeView.vue";
import WorkbenchView from "./views/WorkbenchView.vue";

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
      redirect: "/app/tests",
    },
    {
      path: "/app/:page(tests|phased-array-2d)",
      name: "workbench",
      component: WorkbenchView,
    },
    {
      path: "/tests",
      redirect: "/app/tests",
    },
    {
      path: "/:pathMatch(.*)*",
      redirect: "/",
    },
  ],
});
