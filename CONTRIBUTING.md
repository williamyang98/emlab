# Contributing & Development Guide

This document explains how every part of the workspace is structured, built, run, and tested, including cross-language build dependencies between the Rust crates, WASM targets, Python/NumPy bindings, symbolic mathematical proofs, and the VitePress documentation site.

---

## 1. Repository Layout

| Path | Language | Role |
| --- | --- | --- |
| `engine/gpu_common` | Rust | Shared WebGPU async execution & helpers: `GpuContext`, `GpuStream`, `GpuEvent`, `GpuReadback<T>`, `StagingPool`, `UploadArenaPool`, cross-platform `PollDriver` (`PollMode::Background` / `Browser` / `Manual`), `NdGpuArray`, `GpuBufferBinding`, `Camera2D`, and test harness |
| `engine/ec_fdtd_3d` | Rust + WGSL | Pure compute/physics headless 3D Equivalent-Circuit FDTD solver (`kernel_*.wgsl` only): pure-CPU `Setup` -> VRAM-only `Grid`, detached `FieldData`, configurable CFL Courant number, CFS-CPML, 2D PEC sheets, lumped RLC elements, GPU probes (`EdgeCurrent`, `PortProbe`, `interior_energy`, spatial stride, circular ring buffers), 6-face GPU NTFF Huygens-box probes & far-field reductions, `FieldRenderShader`/`RenderTarget`, `FieldStreamer`, and `GpuStream`-native `Simulation` facade |
| `engine/ec_fdtd_scenarios` | Rust | Unified RF/physics validation scenarios (32 built-in cases, including differential pairs, 1D ULAs, 2D `4×4` planar patch phased arrays, inset-fed patch & Babinet slot antennas, and X/Y/Z CPML decay), analytical RF formulas (Hammerstad-Jensen, Wheeler, Kirschning-Jansen, ABCD, Balanis), `ScenarioReport`/`PolarPlotData`/`RadiationPattern3D`, and full Rust E2E RF integration tests |
| `engine/electrostatic_3d` | Rust | Auxiliary electrostatic crate |
| `engine/visualiser_ui` | Rust + WGSL | Platform-agnostic `egui` + `egui-wgpu` + `egui_plot` visualization crate: owns all visualization WGSL shaders (`shaders/*.wgsl` with 1:1 `src/shaders/*.rs` bindings), shared `Camera3D`, composable `FieldRenderShader` layers (`VolumeLayer`, single-slice `Slice3DLayer`, `Lobe3DLayer`, headless `OverlayLayer`, `SceneComposer`), `SceneViewport`, `RadiationLobeViewer`, 2D polar plots, 3D/2D setup/NTFF/XYZ-triad overlays (`SceneOverlay`), `VisualiserUi`, `SimulationDriver`, and `RunningSimDriver` (no `winit`, `eframe`, or `ec_fdtd_scenarios`) |
| `engine/visualise_tests` | Rust + HTML (Trunk) | Standalone `eframe` workbench hosting `ScenarioDriver` to visually run and inspect all 32 built-in RF/physics validation tests (with live periodic NTFF 3D lobe & polar plot updates) — runs natively (`cargo run -p visualise_tests`) and in the browser via WebGPU/WASM (`trunk serve` in `engine/visualise_tests/`) |
| `engine/visualise_running` | Rust | Dedicated live running-simulation native visualiser library & demo binary (`cargo run -p visualise_running`) hosting `RunningWindow` / `PumpWindow` (`winit`), called by `ec_fdtd_py` to display live setup parameters, step/time, polar plots, 3D lobes, and 3D/2D probe/NTFF/source/PEC/lumped/CPML overlays |
| `engine/ec_fdtd_py` | Rust (PyO3) + Python | Python/NumPy bindings (`ec_fdtd` package) built with `maturin`, exposing `GpuContext`, `GpuStream`, `GpuEvent`, `FieldData`, `Setup`, `Simulation`, `*Readback`, `ProbeTicket`, `PortProbe`, `NtffProbeSpec`/`eval_ntff_*`, PEC sheets, lumped RLC, `ec_fdtd.rf`, `Window` (via `visualise_running`), shared `Camera3D`, composable `VolumeRenderer`/`SliceRenderer`/`LobeRenderer`/`OverlayRenderer`, `RenderTarget` (with `.clear`), `FieldStreamer`, and event-driven `asyncio` helpers |
| `engine/ec_fdtd_wasm` | Rust (`wasm-bindgen`) | Browser WebGPU / TypeScript & JavaScript bindings exposing `GpuContext`, `GpuStream`, `FieldData`, `Setup`, `Simulation`, `NtffProbeSpec`/`evalNtff*`, shared `Camera3D`, composable `FieldRenderer` (`volume`/`slice`/`lobe`/`overlay`), `RenderTarget` (with `.clear`), multi-pass zero-copy `<canvas>` `CanvasRenderer` (`beginFrame`/`draw`/`present`), and `FieldStreamer` |
| `proofs/` | Python (SymPy) | Symbolic derivations, numerical discretization checks, LaTeX equation generator (`proofs/equations.tex`), and cross-repo equation-reference verification (`test_equation_refs.py`) |
| `web_app/` | TypeScript + Vue 3 + VitePress | Static GitHub Pages web application (`#/` Home, `#/tests` embedded `visualise_tests` WebGPU workbench, `/docs/` VitePress MathJax documentation cross-checked against `proofs/equations.tex`) |
| `pdfs/` | PDF | Reference papers and lecture notes (EC-FDTD, PML, geometric/algebraic multigrid) |

---

## 2. Prerequisites & Environment Setup

### Rust
- Recent stable Rust toolchain (edition `2024`, `rust-version >= 1.85`).
- A WebGPU-capable graphics driver (Vulkan, DX12, Metal, or OpenGL) for GPU tests and the desktop visualiser.

### WebAssembly / Browser WebGPU (Optional)
Required only for running `visualise_tests` in the browser or building `ec_fdtd_wasm`:
- Install the `wasm32` Rust target: `rustup target add wasm32-unknown-unknown`
- Install [Trunk](https://trunkrs.dev/) for serving/bundling the `eframe` web app: `cargo install trunk`
- *(Optional)* Install [wasm-pack](https://rustwasm.github.io/wasm-pack/) for building the `ec_fdtd_wasm` JS/TS package: `cargo install wasm-pack`
- A WebGPU-enabled browser (Chrome/Edge 113+, Firefox Nightly, or Safari 18+).

### Python Virtual Environment (`venv`)
Python **3.13+** is required (needed for `proofs/` PEP 695 `type X = ...` syntax and matching the CPython extension build).

Create and activate the virtual environment from the repository root:

```powershell
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS (bash / zsh)
python3 -m venv venv
source venv/bin/activate
```

Install the Python dependencies into the active `venv`:

```bash
python -m pip install -r requirements.txt
```

> **Tip (`python -m ...`):** Always activate `venv` and invoke Python tools as `python -m pytest`, `python -m mypy`, `python -m maturin`, etc., rather than calling `.exe` shims directly. This works identically across Windows, macOS, and Linux and guarantees tools run against the active virtual environment instead of a global interpreter on `PATH`.

### Node.js & npm (Web App & VitePress Docs)
Required for building/serving the Vue app and VitePress documentation site (`web_app/`), running TypeScript type-checks (`vue-tsc`), and running ESLint:
- Node.js (see `engines` in `web_app/package.json`) and `npm >= 10.0.0`.
- Install JavaScript/TypeScript dependencies inside `web_app/`:

```bash
cd web_app
npm install
```

---

## 3. Rust Workspace (Core Solver, Validation Suite & Desktop Visualiser)

Root `Cargo.toml` sets `default-members` to the pure-Rust crates (`gpu_common`, `ec_fdtd_3d`, `ec_fdtd_scenarios`, `electrostatic_3d`, `visualiser_ui`, `visualise_tests`, `visualise_running`), keeping `ec_fdtd_py` out of default `cargo` invocations so pure-Rust workflows do not require a Python interpreter on `PATH`.

### Build & Run the Visualiser Binaries
```bash
# Built-in RF & physics validation test workbench (debug / release)
cargo run -p visualise_tests
cargo run --release -p visualise_tests

# Standalone live running-simulation visualiser demo (setup + 3D/2D probe overlays)
cargo run -p visualise_running
```

`visualise_tests` opens directly into the `ScenarioDriver` workbench where you can run all 32 validation scenarios with one click, inspect the Suite Overview pass/fail dashboard, edit parameters, and view live `egui_plot` RF curves, 2D polar plots, and 3D radiation lobes. `visualise_running` is the lightweight running-simulation window used by `ec_fdtd_py` (`ec_fdtd.Window`).

### Run Rust Tests
```bash
# Run all unit and GPU integration tests across the default Rust crates
cargo test

# Run async stream, staging pool, and poller tests in gpu_common
cargo test -p gpu_common

# Run specific core solver test targets
cargo test -p ec_fdtd_3d --test runner
cargo test -p ec_fdtd_3d --test simulation
cargo test -p ec_fdtd_3d --test lumped
cargo test -p ec_fdtd_3d --test streamer
cargo test -p ec_fdtd_3d --test cpml_axis

# Run full E2E RF validation suites in ec_fdtd_scenarios
cargo test -p ec_fdtd_scenarios --test rf_formulas
cargo test -p ec_fdtd_scenarios --test setups
cargo test -p ec_fdtd_scenarios --test microstrip_impedance
cargo test -p ec_fdtd_scenarios --test differential_pair
cargo test -p ec_fdtd_scenarios --test microstrip_sparams
cargo test -p ec_fdtd_scenarios --test lumped_and_pec
cargo test -p ec_fdtd_scenarios --test cpml_decay
cargo test -p ec_fdtd_scenarios --test phased_array
cargo test -p ec_fdtd_scenarios --test planar_phased_array
cargo test -p ec_fdtd_scenarios --test patch_antenna
cargo test -p ec_fdtd_scenarios --test slot_antenna

# Run headless visualiser_ui & visualise_tests widget, driver, layer, renderer, and scenario tests
cargo test -p visualiser_ui --test drivers
cargo test -p visualiser_ui --test grid_viewer
cargo test -p visualiser_ui --test volume_viewer
cargo test -p visualiser_ui --test layers
cargo test -p visualiser_ui --test renderers
cargo test -p visualise_tests --test scenarios
```

### Browser / WebGPU (`wasm32`) — `visualise_tests` & `ec_fdtd_wasm`
`visualise_tests` mounts the exact same `WorkbenchApp` (`eframe` + `VisualiserUi<ScenarioDriver>`) onto an HTML `<canvas>` using WebGPU (`wgpu::Backends::BROWSER_WEBGPU`, no WebGL2 fallback):

```bash
# Serve the interactive validation workbench in the browser at http://127.0.0.1:8080
cd engine/visualise_tests
trunk serve

# Or build a static release bundle into engine/visualise_tests/dist/
trunk build --release
```

To type-check/lint the `wasm32` targets or build the `ec_fdtd_wasm` TypeScript/JavaScript package:

```bash
# Clippy checks for both WASM crates
cargo clippy -p ec_fdtd_wasm --target wasm32-unknown-unknown -- -D warnings
cargo clippy -p visualise_tests --target wasm32-unknown-unknown -- -D warnings

# Run ec_fdtd_wasm WebGPU integration tests in headless Chrome (uses engine/ec_fdtd_wasm/webdriver.json)
wasm-pack test --headless --chrome engine/ec_fdtd_wasm

# Build the ec_fdtd_wasm ES module + TypeScript declarations into engine/ec_fdtd_wasm/pkg/
wasm-pack build engine/ec_fdtd_wasm --target web --release
```

> **Note:** Browser execution requires WebGPU support (Chrome/Edge 113+, Firefox Nightly, or Safari 18+) on `localhost` or HTTPS. If WebGPU is unavailable, the loading overlay in `engine/visualise_tests/index.html` displays the initialization error directly.

---

## 4. Python / NumPy Bindings (`engine/ec_fdtd_py`)

### Build-Order Dependency
> **Important:** The Python tests and `import ec_fdtd` depend on the compiled Rust extension module (`ec_fdtd._ec_fdtd`). You **must** run `python -m maturin develop` before running `python -m pytest` for the first time, and **re-run it** after making any Rust edits in `ec_fdtd_py`, `ec_fdtd_3d`, `gpu_common`, `visualiser_ui`, or `visualise_running`.

### Build & Install Editable Extension into Active `venv`
With `venv` activated, run from the repository root:

```bash
# Debug build (fast incremental compilation)
python -m maturin develop --manifest-path engine/ec_fdtd_py/Cargo.toml

# Release build (recommended for large grids / benchmarking)
python -m maturin develop --release --manifest-path engine/ec_fdtd_py/Cargo.toml
```

*(Note: `maturin` automatically picks up `features = ["extension-module"]` and `python-source = "python"` from `engine/ec_fdtd_py/pyproject.toml`.)*

### Run Python Binding Tests & Type Checks
The full parametric RF physics validation suite lives in Rust (`engine/ec_fdtd_scenarios/tests/`). The Python test suite focuses on PyO3/NumPy binding contracts (`test_ec_fdtd.py`), pure-NumPy `ec_fdtd.rf` utilities (`test_rf_utils.py`), and concise Python-authored E2E smoke tests (`test_python_e2e_smoke.py`).

```bash
# Run pytest suite (requires maturin develop first)
python -m pytest -v engine/ec_fdtd_py/tests

# Type-check Python wrapper, .pyi stubs, tests, and examples
python -m mypy engine/ec_fdtd_py/python engine/ec_fdtd_py/tests engine/ec_fdtd_py/examples

# Run interactive & headless Python demos
python engine/ec_fdtd_py/examples/demo_running_visualiser.py
python engine/ec_fdtd_py/examples/demo_headless_video.py
python engine/ec_fdtd_py/examples/demo_async_stream.py
python engine/ec_fdtd_py/examples/demo_patch_antenna.py
python engine/ec_fdtd_py/examples/demo_phased_array.py
```

### Build a Distributable Wheel
```bash
python -m maturin build --release --manifest-path engine/ec_fdtd_py/Cargo.toml
```

---

## 5. Symbolic Proofs & Equation Generation (`proofs/`)

The `proofs/` package uses SymPy as the **single source of truth** to derive the continuous and discretized 3D FDTD, Equivalent-Circuit FDTD, and CFS-CPML update equations, verify their discretization residuals equal zero, and generate `proofs/equations.tex`.

With `venv` activated, run from the repository root:

```bash
# Run all symbolic, numerical, and cross-repo equation-reference checks (fdtd, cpml, equations)
python -m proofs.run_tests

# Run only the equation-tag cross-reference check (web_app/docs/*.md + engine/**/*.{rs,wgsl} vs proofs/equations.tex)
python -m proofs.run_tests -n equations

# Type-check proofs (uses root mypy.ini)
python -m mypy

# Regenerate proofs/equations.tex from the symbolic derivations
python -m proofs.print_equations
```

`proofs/print_equations.py` also supports `-o -` (write to stdout) and `-n <namespace...>` to print individual sections. When updating equations, regenerate `proofs/equations.tex` and run `python -m proofs.run_tests` to confirm that all `@equation(X.Y.Z)` comments in Rust/WGSL (`engine/`) and all `\tag{X.Y.Z}` / `` `(X.Y.Z)` `` references in VitePress (`web_app/docs/`) stay aligned with `proofs/equations.tex`.

---

## 6. Web App & VitePress Documentation (`web_app/`)

The `web_app/` directory contains all TypeScript, Vue 3 (hash router), Tailwind/DaisyUI, and VitePress + MathJax (`web_app/docs/`) files, assembling a single static `web_app/dist/` bundle ready for GitHub Pages (`#/` Home, `#/tests` embedded `visualise_tests` WebGPU workbench, and `/docs/` VitePress site).

Run from `web_app/` (after `npm install`):

```bash
cd web_app

# Build the full static GitHub Pages bundle (tests WASM -> Vue SPA -> VitePress docs) into web_app/dist/
npm run build:site
# For a GitHub Pages subpath (e.g. /<repo>/), set VITE_BASE_URL=/<repo>/ before running build:site

# Preview the assembled static site locally at http://localhost:4173
npm run preview

# Local development servers (Vue SPA on :5173 proxies /docs to VitePress on :5174)
npm run dev
npm run docs:dev

# Individual build & check commands
npm run tests:build   # Builds engine/visualise_tests via Trunk into web_app/public/tests/
npm run build         # Type-check + Vue SPA build into web_app/dist/
npm run docs:build    # VitePress build into web_app/dist/docs/
npm run type-check
npm run lint
```

### Equation-Reference Workflow Across Languages
1. Derive or modify equations symbolically in `proofs/` (`fdtd.py`, `ec_fdtd.py`, `cpml.py`) and verify zero residual.
2. Regenerate `proofs/equations.tex` via `python -m proofs.print_equations`.
3. Update the corresponding WGSL/Rust kernels with `@equation(X.Y.Z)` comments and the VitePress derivations in `web_app/docs/*.md` with `\tag{X.Y.Z}` and `` `(X.Y.Z)` `` inline references.
4. Run `python -m proofs.run_tests` (from repo root) and `npm run docs:build` (from `web_app/`) to verify zero residual, zero broken/duplicate equation tags across `web_app/docs/` and `engine/`, and clean MathJax rendering.

---

## 7. Full Verification Checklist

With `venv` activated from the repository root:

```bash
# 1. Pure-Rust workspace tests & lint checks (gpu_common, solver, CPML, lumped/PEC, 32 RF scenarios, viewers, drivers)
cargo clippy --workspace --all-targets -- -D warnings
cargo test

# 2. WASM / browser WebGPU lint checks (and optional headless Chrome tests)
cargo clippy -p ec_fdtd_wasm --target wasm32-unknown-unknown -- -D warnings
cargo clippy -p visualise_tests --target wasm32-unknown-unknown -- -D warnings
# wasm-pack test --headless --chrome engine/ec_fdtd_wasm

# 3. Rebuild & test Python/NumPy bindings
python -m maturin develop --manifest-path engine/ec_fdtd_py/Cargo.toml
python -m pytest -v engine/ec_fdtd_py/tests
python -m mypy engine/ec_fdtd_py/python engine/ec_fdtd_py/tests engine/ec_fdtd_py/examples

# 4. Symbolic proofs, cross-repo equation-tag verification & type checks
python -m proofs.run_tests
python -m mypy

# 5. Web app & VitePress docs build, TypeScript type-check & ESLint
npm --prefix web_app run type-check
npm --prefix web_app run lint
npm --prefix web_app run build
npm --prefix web_app run docs:build
```

---

## 8. Key Architectural Constraints

- **WebGPU 8-storage-buffer limit:** Every WGSL shader stage must bind at most **8 storage buffers** (`wgpu::Limits::default().max_storage_buffers_per_shader_stage == 8`) so the solver remains portable to browsers/WASM. This is enforced by `engine_runs_within_webgpu_8_storage_buffer_limit` (`ec_fdtd_3d/tests/runner.rs`), `simulation_and_probes_run_within_webgpu_8_storage_buffer_limit` (`ec_fdtd_3d/tests/simulation.rs`), `decay_stop_and_lumped_elements_fit_webgpu_8_storage_buffer_limit` (`ec_fdtd_3d/tests/lumped.rs`), and `test_port_probe_multi_source_and_strict_webgpu_limits` (`test_ec_fdtd.py`).
- **Platform-agnostic `visualiser_ui`:** Keep `engine/visualiser_ui` free of `winit`, `eframe`, `ec_fdtd_scenarios`, `std::thread`, and blocking `device.poll` calls so it stays portable to native desktop, `eframe`, and `wasm32`. Live probe readbacks use non-blocking `ProbeTicket` / `GpuReadback::try_take`, and `wgpu` handles live inside `egui_wgpu::Renderer::callback_resources` (not inside `CallbackTrait` structs) so callbacks remain `Send + Sync` on `wasm32`.
- **Compute vs. visualization shader separation:** `engine/ec_fdtd_3d` holds only headless physics/compute kernels (`shaders/kernel_*.wgsl`). All visualization shaders (`shaders/shader_*.wgsl` and `compute_copy_to_texture_3d_*.wgsl`) live in `engine/visualiser_ui/shaders/` with a 1:1 Rust binding module in `engine/visualiser_ui/src/shaders/` loaded via `include_str!` (no inline WGSL string constants), composing with the solver strictly through the `ec_fdtd_3d::FieldRenderShader` trait.
- **Shared `GpuContext` & CUDA-style async streams:** `GpuContext` owns the `wgpu::Device`/`Queue` (plus optional `Instance`/`Adapter` for swapchain surfaces), `StagingPool`, `UploadArenaPool`, and cross-platform `PollDriver` (`PollMode::Background` on native, `PollMode::Browser` on `wasm32`). `Simulation`, the composable renderers (`VolumeRenderer`, `SliceRenderer`, `LobeRenderer`, `OverlayRenderer`), `FieldStreamer`, and `visualise_running` share one `GpuContext` zero-copy, compose work via ordered `GpuStream`s and `GpuEvent`/`GpuReadback<T>` handles, and keep 3D dynamic/baked `Grid` fields VRAM-only (exposed zero-copy via detached `FieldData` handles). KiCad 9+ IPC plugins should target the Python `ec_fdtd` package rather than passing GPU handles across FFI.
- **CFS-CPML pole shift (`DEFAULT_CPML_ALPHA_FACTOR`):** Keep `alpha_factor` small (`0.0005`, placing $f_\alpha$ ~100× below the resolved passband) so low-frequency / DC waves do not stall inside the CPML and rebound off the outer PEC walls. `ec_fdtd_3d/tests/cpml_axis.rs` and `ec_fdtd_scenarios/tests/cpml_decay.rs` guard against regressions along X, Y, and Z.
- **GPU buffer layouts:** Uniform and storage structs shared with WGSL must be `#[repr(C)]`, derive `bytemuck::Pod` / `Zeroable`, and include compile-time size/offset assertions matching WGSL alignment rules.
