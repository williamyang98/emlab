# Testing

How tests are organised across Rust, `egui_kittest`, Python, proofs, and the website; how to run fast subsets locally or inside an agent harness; what GitHub CI checks; and how to write new tests.

## Test matrix

| Test type | What it covers | GPU | Display | In CI? | Filter / control |
| --- | --- | --- | --- | --- | --- |
| Rust CPU | Unit, mesher, math, config, 2D solvers | No | No | Yes | Default |
| Rust UI (headless) | `egui_kittest` layout, input, state, labels | No | No | Yes | Default |
| Rust UI (GPU) | `egui_kittest` PNG snapshots & pixel/callback probes | Yes | No | No | `--skip gpu_` (`UPDATE_SNAPSHOTS=1`) |
| Rust GPU (quick) | Shaders, FDTD pipelines, scenario catalog | Yes | No | No | `--skip gpu_` |
| Rust GPU (slow) | Long accuracy/convergence runs (>1 min) | Yes | No | No | `#[ignore]`; run with `-- --ignored` |
| Python (`em_lab_py`) | Bindings, `rf_math`, designs, `test_docs.py` | Mostly | `test_window.py` only | No (`mypy` only) | `EM_LAB_SKIP_WINDOW_TESTS=1` |
| Proofs (`proofs/`) | SymPy derivations, `@equation`, `@pitfall` & `@design` refs | No | No | Yes | `python -m proofs.run_tests -n <name>` |
| Web / Docs (`web_app/`) | ESLint, `vue-tsc`, pydocs, VitePress link check | No | No | Yes | `npm --prefix web_app run <script>` |

### What the physics is compared with

| Level | The board | Compared with | Where | In CI? |
| --- | --- | --- | --- | --- |
| 1. Synthetic | Made up in code | Formulas, or our 3D solver | Most tests: `ec_fdtd_scenarios`, `electrostatic_2d`, `via_3d`, ... | Without a GPU only |
| 2. Real board | A real layout, in `data/boards` | Its KiCad file, or our 3D solver | `pcb_import`: `olimex_esp32_poe`, `real_kicad_gerber`, `kicad_board`, `trace_3d` | Yes, 3D as saved curves |
| 3. Measured | A real layout, in `data/measured` | A measurement by others | `pcb_import`: `measured` | Yes |

A higher level is closer to reality, but says less about where a difference comes from: a real board isn't quite as its files say. So when a measured case fails, compare it with 3D before changing a solver. `data/README.md` has the files, and how to add a board.

Two axes separate almost every test:

- **Headless vs windowed.** Every Rust test — including `egui_kittest` UI and GPU rendering tests — runs headlessly with no OS window. Only `engine/em_lab_py/tests/test_window.py` opens a native window.
- **CPU-only vs GPU.** Every Rust test that touches a GPU has a name starting with `gpu_`. Passing `-- --skip gpu_` runs only CPU and headless UI tests.

## Running tests locally

Build Rust tests with `--release`: FDTD and 2D solver runs are much faster in release mode.

### Fast iteration (inner loop)

Target the crate and test file you changed rather than rebuilding the whole workspace:

```bash
# One crate, with its UI page enabled
cargo test --release --features via_3d/ui -p via_3d

# One integration test file: <crate>/tests/<name>.rs
cargo test --release -p ec_fdtd_3d --test mesher

# Skip GPU tests while iterating on pure CPU or headless UI logic
cargo test --release -p via_3d --features ui --test via_preview_ui -- --skip gpu_

# One specific test by substring
cargo test --release -p via_3d --features ui --lib gpu_preset_picker

# Fast cross-reference checks without re-running SymPy derivations
python -m proofs.run_tests -n pitfalls equations doc_paths
```

### Running in an agent or sandboxed harness

When running commands in a headless container, CI runner, or restricted sandbox:

1. **Python / `em_lab_py`:** Activate the root `venv` before calling `cargo`, because `em_lab_py` is a default workspace member and PyO3 needs Python on `PATH`. If no Python environment is available, pass `--workspace --exclude em_lab_py`.
2. **No GPU available:** Pass `-- --skip gpu_` to `cargo test`. This runs all Rust CPU tests and all headless `egui_kittest` UI tests without requesting a GPU adapter.
3. **No display available:** Set `EM_LAB_SKIP_WINDOW_TESTS=1` when running `pytest` (`test_window.py` also auto-skips when it cannot open a window).
4. **Selecting a GPU backend:** Set `WGPU_BACKEND` (for example `vulkan`, `dx12`, `metal`, or `gl`) to override the default native adapter choice in `gpu_common::tests` and `via_preview_ui`.
5. **Avoid workspace-wide runs per edit:** Run `-p <crate>` (and `--test <file>`) while iterating, then run the full workspace suite once before opening a pull request.

### Full pre-PR suite

Before a pull request, run the full checklist in [Contributing](./contributing#before-a-pull-request):

```bash
# Everything in Rust except slow tests (includes GPU tests)
cargo test --release --workspace --all-features --exclude em_lab_py

# Slow tests (>1 min) — run when changing the solver, mesher, or a scenario
cargo test --release --workspace --all-features --exclude em_lab_py --tests -- --ignored

# Python bindings (rebuild after Rust changes)
python -m maturin develop --release --manifest-path engine/em_lab_py/Cargo.toml
python -m pytest -v engine/em_lab_py/tests

# Proofs & cross-reference checks
python -m proofs.run_tests

# Website & docs
npm --prefix web_app run lint:check
npm --prefix web_app run type-check
npm --prefix web_app run build:pydocs && npm --prefix web_app run build:vitepress
```

## Writing tests

### Naming and placement rules

- **`gpu_` prefix.** Give every Rust test that needs a GPU a name starting with `gpu_`, and no other test. `ec_fdtd_scenarios/tests/catalog.rs` adds the prefix to scenarios automatically.
- **Slow tests.** Mark tests that take over a minute with `#[ignore = "slow: …"]`, and keep a quick test beside them that covers the same code.
- **A scenario runs once.** `ec_fdtd_scenarios/tests/catalog.rs` runs every registered scenario and checks what it declares. Write a separate test only for something the catalog cannot check (such as comparing several runs). When a new test replaces old ones, delete the old ones in the same commit.

### `egui_kittest` UI tests

There are three forms of `egui_kittest` tests in this repository (see [PIT-013](../pitfalls/PIT-013)):

1. **Headless UI tests (no GPU, run on CI).** Use this by default for widget state, layout, accessibility queries, button clicks, dragging, camera orbiting, and labels. Build `Harness::builder()` *without* `.wgpu_setup(...)` or `.renderer(...)` and do not call `render()` or `snapshot()`.
2. **Golden-image snapshot tests (`gpu_*`, local GPU only).** Use when checking overall visual styling or theme regressions (for example `engine/visualiser_ui/tests/style.rs` and `profiler_panel.rs`). Pass `.wgpu_setup(visualiser_ui::kittest::gpu_setup())` and call `harness.snapshot("<name>")`. Review visual diffs before accepting with:

   ```bash
   UPDATE_SNAPSHOTS=1 cargo test -p visualiser_ui --test style
   ```

3. **GPU pixel-probe & paint-callback tests (`gpu_*`, local GPU only).** Use when testing custom `egui_wgpu::Callback` shaders or render caching (for example `engine/via_design/tests/via_preview_ui.rs` and `gpu_preset_picker_draws_every_preset_and_applies_the_one_clicked` in `engine/via_3d/src/page.rs`). Use `visualiser_ui::kittest::shared_render_state()` and pass `.renderer(WgpuTestRenderer::from_render_state(rs.clone()))` so the test can install callbacks and inspect `render_count` or rendered pixels via `h.render().unwrap()`.

For any GPU `egui_kittest` test, enable `visualiser_ui = { path = "../visualiser_ui", features = ["tests"] }` in `[dev-dependencies]` and use `engine/visualiser_ui/src/kittest.rs` (`gpu_setup()`, `shared_render_state()`, or `render_to_png()` for ad-hoc visual inspection):

- Never hardcode `wgpu::Backends::VULKAN` — `gpu_setup()` and `shared_render_state()` rank adapters across all native backends (excluding `BROWSER_WEBGPU`), preferring discrete/integrated GPUs over software adapters.
- `shared_render_state()` shares one `(Instance, Adapter, Device, Queue)` via `OnceLock` across parallel tests in a binary (creating a fresh `RenderState` per test) to avoid `Device(Lost)` on Vulkan.

### Standalone GPU tests

Non-UI Rust GPU tests should use `gpu_common::tests::get_test_context()` (or `get_test_harness()`), which shares a single test adapter and device across the binary, honours `WGPU_BACKEND`, and falls back across all backends.

Note that `ec_fdtd_scenarios/tests/catalog.rs` defaults to one thread because older Vulkan validation layers can race on multi-threaded debug runs ([PIT-009](../pitfalls/PIT-009)).

### Python tests

The physics is validated in Rust; `engine/em_lab_py/tests/` covers the PyO3 bindings, `em_lab.rf_math`, and a few end-to-end runs.

- Rebuild the native extension (`python -m maturin develop ...`) after changing Rust code that `em_lab` wraps.
- `test_docs.py` runs every code snippet in the READMEs and `web_app/docs/python/` and compares stdout against the output comments.
- `test_window.py` opens a real window and skips itself when no display is available or `EM_LAB_SKIP_WINDOW_TESTS=1` is set.

## Static checks and linters

Alongside runtime tests, CI enforces these static checks (all must pass with zero warnings):

| Area | Check | Command |
| --- | --- | --- |
| Rust (native) | Clippy (`-D warnings`) | `cargo clippy --workspace --all-targets --all-features -- -D warnings` |
| Rust (WASM) | Clippy for `wasm32` | `cargo clippy -p workbench_app --target wasm32-unknown-unknown -- -D warnings` |
| Rust docs | Rustdoc links & warnings | `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features` |
| Python (proofs, data scripts) | `mypy` type-check | `python -m mypy` |
| Python (`em_lab_py`) | `mypy` on package, tests, examples | `python -m mypy engine/em_lab_py/python engine/em_lab_py/tests engine/em_lab_py/examples` |
| Web (JS/TS/Vue) | ESLint | `npm --prefix web_app run lint:check` (`lint` to auto-fix) |
| Web (TypeScript) | `vue-tsc` type-check | `npm --prefix web_app run type-check` |
| Docs (VitePress) | Dead links & Python API stubs | `npm --prefix web_app run build:pydocs && npm --prefix web_app run build:vitepress` |
| Cross-references | `@equation`, `@pitfall`, `@design`, and doc file paths | `python -m proofs.run_tests -n equations pitfalls designs doc_paths` |

## How GitHub CI runs tests

`.github/workflows/linter.yml` runs on every push (and pull requests from forks) on `ubuntu-latest` with **no GPU**:

| Job | What it runs |
| --- | --- |
| `lint-web` | `npm run lint:check`, `npm run type-check`, `build:pydocs`, `build:vitepress` (fails on dead links), `mypy` (proofs + Python bindings), `python -m proofs.run_tests` |
| `lint-rust` | `cargo clippy --locked --workspace --all-targets --all-features -- -D warnings`, `cargo clippy --locked -p workbench_app --target wasm32-unknown-unknown -- -D warnings`, `RUSTDOCFLAGS=-D warnings cargo doc` |
| `test` | `cargo test --locked --release --workspace --all-features --exclude em_lab_py -- --skip gpu_` |

CI does **not** run `gpu_*` Rust tests, `#[ignore]` slow tests, or `pytest` for `em_lab_py` — run those locally before merging.

## Finding slow tests

`cargo test` prints how long each test binary took. To time individual tests inside a binary, run the compiled executable that `cargo test` prints after `Running` from its crate directory:

```bash
RUSTC_BOOTSTRAP=1 <program> -Z unstable-options --report-time --test-threads=1
```

For repeatable solver timings and comparisons across runs, use `bench_scenarios` (see [Benchmarking](./benchmark)). It also shows [how well a calculation uses the threads](./benchmark#parallelism).

## Related pitfalls

- [PIT-009](../pitfalls/PIT-009) — Vulkan validation layer race in multi-threaded debug tests (`catalog.rs`).
- [PIT-012](../pitfalls/PIT-012) — Timed `device.poll` panics on slow or software GPUs.
- [PIT-013](../pitfalls/PIT-013) — `egui_kittest` GPU setup, backend selection, and headless CI.
- [PIT-014](../pitfalls/PIT-014) — Shader compiler on DirectX 12, and how to test on it.
