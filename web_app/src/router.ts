import { createRouter, createWebHashHistory } from "vue-router";
import HomeView from "./views/HomeView.vue";
import TestsView from "./views/TestsView.vue";

export const router = createRouter({
  history: createWebHashHistory(import.meta.env.BASE_URL),
  routes: [
    {
      path: "/",
      name: "home",
      component: HomeView,
    },
    {
      path: "/tests",
      name: "tests",
      component: TestsView,
    },
    {
      path: "/:pathMatch(.*)*",
      redirect: "/",
    },
  ],
});
