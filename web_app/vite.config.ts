/// <reference types="vitest/config" />
import { defineConfig, loadEnv, ProxyOptions } from 'vite'
import vue from '@vitejs/plugin-vue'
import vueDevTools from 'vite-plugin-vue-devtools'
import tailwindcss from '@tailwindcss/vite';
import svgLoader from 'vite-svg-loader';

interface HttpServerConfig {
  ip: string;
  port: number;
  prefix: string;
}

function create_static_http_server_proxy_options(config: HttpServerConfig) {
  const vite_to_proxy_regex = new RegExp(`^/${config.prefix}/`);
  const proxy_to_vite_regex = new RegExp(`^https?://${config.ip}:${config.port}/`);

  const proxy_options: ProxyOptions = {
    target: `http://${config.ip}:${config.port}`,
    rewrite: (path) => {
      console.log(path);
      return path.replace(vite_to_proxy_regex, '');
    },
    configure: (proxy) => {
      proxy.on('proxyRes', (proxyRes) => {
        const location = proxyRes.headers.location
        if (!location) return
        // remove http server proxy url
        let next = location.replace(proxy_to_vite_regex, '')
        // add prefix that vue app expects
        if (next.startsWith('/') && !next.startsWith(config.prefix)) {
          next = config.prefix + next;
        }
        proxyRes.headers.location = next
      })
    },
    changeOrigin: true,
    ws: true,
  };
  return proxy_options;
}

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd()) as Partial<Record<string, string>>;
  const rawBase = env.VITE_BASE_URL ?? "/";
  const base = rawBase.endsWith("/") ? rawBase : `${rawBase}/`;

  const rust_docs_config: HttpServerConfig = {
    ip: "127.0.0.1",
    port: 5175,
    prefix: "rustdocs",
  };
  const rust_docs_proxy_config = create_static_http_server_proxy_options(rust_docs_config);

  const wasm_app_config: HttpServerConfig = {
    ip: "127.0.0.1",
    port: 5176,
    prefix: "app",
  };
  const wasm_app_proxy_config = create_static_http_server_proxy_options(wasm_app_config);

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
        // proxy to vitepress server running on ```dev:docs```
        [`${base}docs`]: {
          target: "http://127.0.0.1:5174",
          changeOrigin: true,
          ws: true,
        },
        // proxy to static http-server running on ```dev:rustdocs```
        // run ```cargo docs --no-deps --workspace``` in project root to update
        [`${base}${rust_docs_config.prefix}`]: rust_docs_proxy_config,
        // proxy to static http-server running on dev:wasm
        // run ```trunk build --release --no-sri --public-url ./``` in ```engine/workbench_app``` to update
        [`${base}${wasm_app_config.prefix}`]: wasm_app_proxy_config,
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
