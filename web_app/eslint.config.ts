import { globalIgnores } from 'eslint/config'
import { defineConfigWithVueTs, vueTsConfigs } from '@vue/eslint-config-typescript'
import pluginVue from 'eslint-plugin-vue'

// To allow more languages other than `ts` in `.vue` files, uncomment the following lines:
// import { configureVueProject } from '@vue/eslint-config-typescript'
// configureVueProject({ scriptLangs: ['ts', 'tsx'] })
// More info at https://github.com/vuejs/eslint-config-typescript/#advanced-setup

export default defineConfigWithVueTs(
  globalIgnores([
    '**/dist/**',
    '**/dist-ssr/**',
    '**/coverage/**',
    // vitepress
    'docs/.vitepress/cache/**',
    // @pitfall(PIT-006): trunk wasm build output (avoid mutating generated JS / breaking SRI)
    'public/app/**',
    // cargo doc output copied in by build:rustdocs
    'public/rustdocs/**',
  ]),
  vueTsConfigs.strictTypeChecked,
  pluginVue.configs['flat/essential'],
  {
    name: 'app/files-to-lint',
    files: ['**/*.{ts,mts,tsx,vue}'],
    rules: {
      "@typescript-eslint/no-unused-vars": ['error', {
        argsIgnorePattern: '^_',
        varsIgnorePattern: '^_',
      }],
      "@typescript-eslint/switch-exhaustiveness-check": "error",
      "no-fallthrough": ["error", {
        allowEmptyCase: false,
        commentPattern: "@fallthrough",
        reportUnusedFallthroughComment: true,
      }],
      "@typescript-eslint/restrict-template-expressions": ['error', {
        allowBoolean: true,
        allowNullish: true,
        allowNumber: true,
      }],
      // use tsconfig noImplicitReturns
      "@typescript-eslint/consistent-return": "off",
      "@typescript-eslint/no-unnecessary-condition": ["error", {
        allowConstantLoopConditions: "only-allowed-literals",
      }],
    },
  },
)
