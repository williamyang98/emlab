/// <reference types="vitest/config" />
import { defineConfig, loadEnv } from 'vite'
import vue from '@vitejs/plugin-vue'
import vueDevTools from 'vite-plugin-vue-devtools'
import tailwindcss from '@tailwindcss/vite';
import svgLoader from 'vite-svg-loader';

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd()) as Partial<Record<string, string>>;
  const rawBase = env.VITE_BASE_URL ?? "/";
  const base = rawBase.endsWith("/") ? rawBase : `${rawBase}/`;
  return {
    plugins: [
      vue(),
      vueDevTools(),
      tailwindcss(),
      svgLoader(),
    ],
    server: {
      watch: {
        ignored: ["test/**", "public/app/**", "public/rustdocs/**"],
      },
      proxy: {
        [`${base}docs`]: {
          target: "http://127.0.0.1:5179",
          changeOrigin: true,
          ws: true,
        },
      },
    },
    preview: {
      proxy: {},
    },
    test: {
      include: ["test/**/*.test.ts"],
    },
    base,
  }
})
