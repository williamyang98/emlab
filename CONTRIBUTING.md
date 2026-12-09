# Contributing & Development Guide

This document explains how every part of the workspace is structured, built, run, and tested, including cross-language build dependencies between the Rust crates, WASM targets, Python/NumPy bindings, symbolic mathematical proofs, and the VitePress documentation site.

---

## 1. Repository Layout

| Path | Language | Role |
| --- | --- | --- |
| `engine/gpu_common` | Rust | Shared WebGPU async execution & helpers: `GpuContext`, `GpuStream`, `GpuEvent`, `GpuReadback<T>`, `StagingPool`, `UploadArenaPool`, cross-platform `PollDriver` (`PollMode::Background` / `Browser` / `Manual`), `NdGpuArray`, `GpuBufferBinding`, `Camera2D`, and test harness |
| `engine/ec_fdtd_3d` | Rust + WGSL | Pure compute/physics headless 3D Equivalent-Circuit FDTD solver (`kernel_*.wgsl` only): pure-CPU `DiscreteScene` (meshed ε/σ/μ, spacing, PEC sheets, lumped elements, plus declared sources, scaled probes, `LumpedPortSpec` ports and NTFF boxes registered at bake and looked up on the `Simulation` by `SourceId`/`ProbeId`/`PortId`/`FarFieldId`), `ContinuousScene` (shapes/materials in metres in painter's order plus port/load/source/probe/far-field regions, each with a stable id) meshed by the `Mesher` builder (graded grid with wavelength rule, thirds rule, PML clearance and local refinement by box or shape id; @pitfall(PIT-007)) into a `DiscreteScene` plus a `MeshReport` (per-id `Trace`, cell owners, mixed-cell subcell composition, anchor sources, warnings), or onto a given grid with `Mesher::mesh_onto` (`MeshGrid::uniform` for hand-indexed grids), the `circuit` module (`PendingCircuit` reads back every edge R/C and face L of a baked simulation via `FieldTarget`, non-blocking `try_take` or async `wait`, into `CircuitArrays` with per-cell 12-edge/6-face views, 2D plane slices, and SI-prefixed `format_circuit_value`; tested against the bake formulas plus PEC and port overrides) -> VRAM-only `Grid`, detached `FieldData`, configurable CFL Courant number, CFS-CPML, 2D PEC sheets, lumped RLC elements, GPU probes (`EdgeCurrent`, `PortProbe`, `interior_energy`, spatial stride, circular ring buffers), 6-face GPU NTFF Huygens-box probes & far-field reductions, `FieldRenderShader`/`RenderTarget`, `FieldStreamer`, and `GpuStream`-native `Simulation` facade |
| `engine/em_geom` | Rust | Solver-neutral pure-CPU 3D CSG geometry declaration (painter's `Add`/`Subtract` returning typed `OpHandle`s backed by one per-scene `EntityId` allocator, boxes, 2D PEC sheets, cylinders, spheres, frustums, rigid transforms), material table, automatic smoothly graded 1D rectilinear-grid mesher split into a solver-neutral core (`GridConfig`: `max_grading_ratio`, cell-size bounds, padding, per-edge `min_cells` overrides) and per-solver `MeshPolicy` rules (`TimeDomainMeshPolicy`: material wavelength sizing, extruded PML cells, $\lambda_{\max}/4$ PML clearance, 2D metal Thirds Rule), solver-neutral `SceneRaster` rasterisation (dominant material per cell, subcell material sample counts for mixed cells, per-plane sheet materials, and the owning op `EntityId` of every cell and sheet cell), solver-neutral semantic features (`Port`, `LumpedLoad`, `Excitation`, `Observable` for field/voltage/current/far-field) with typed handles and geometry-relative `Locus` references that follow their ops and add mesh anchors, mesh anchors tagged with their `AnchorSource`, `GridMap` (physical positions and op handles → node boxes and Yee cell/node/edge/face index blocks, with `Exact`/`Nearest`/`Inward`/`Outward` snapping) plus `GradedGrid3D::uniform` for hand-indexed grids, and CSG GPU buffer packing (index-aligned with `GeometryScene::op_ids`). Depends on no solver crate; each solver gets its own adapter crate. Superseded by `ec_fdtd_3d::{ContinuousScene, Mesher}`; only `ec_fdtd_scenarios`'s `scene_equivalence` test still uses it, and it is deleted in phase 5 of `docs/scene_rewrite_plan.md` |
| `engine/ec_fdtd_geom` | Rust | Equivalent-circuit FDTD adapter for `em_geom`: lowers a `SceneRaster` onto the Yee grid (subcell ε/σ/μ averaging, 2D PEC sheet rectangle decomposition, volumetric PEC edge overrides, each recording its source op ids for `RasterisedScene::derived_from`), CPML config from `TimeDomainMeshPolicy::pml_cells`, `CompiledScene::compile` lowering semantic features (ports → resistor + Norton source + V/I probes, R/C/L loads, excitations, field/voltage/current/NTFF observables) with `attach` returning runtime handles keyed by entity id and `explain`/`report` debugging views, `SceneInspector` (every op, feature, and lowered PEC sheet / lumped element as an id-tagged physical box, with ray picking of ops by exact SDF and of features by snapped box) DDA `pick_cell` through the raster, and `mesh_lines` / `entity_anchors` / `describe_source` (every grid line as anchor, grading fill, or PML with its anchor sources and adjacent cell widths), and `cell_quantity` / `solid_range` / `cell_composition` (per-cell εr, σ, μr, and dominant-material fraction, and each cell's subcell material shares), `ec_fdtd_3d::DiscreteScene` export, and Yee-grid DDA GPU packing. Superseded by `ec_fdtd_3d::{ContinuousScene, Mesher}`; only `ec_fdtd_scenarios`'s `scene_equivalence` test still uses it, and it is deleted in phase 5 of `docs/scene_rewrite_plan.md` |
| `engine/ec_fdtd_scenarios` | Rust | Unified RF/physics validation scenarios (32 built-in cases, including differential pairs, 1D ULAs, 2D `4×4` planar patch phased arrays, inset-fed patch & Babinet slot antennas, and X/Y/Z CPML decay; `microstrip_z0` builds its setup from a `ContinuousScene` meshed onto its uniform grid with `Mesher::mesh_onto`, with an exact-equivalence test against the original hand-indexed setup; `scene_equivalence` builds the geometry page presets and more with both the old `em_geom`/`ec_fdtd_geom` pipeline and `ContinuousScene` → `Mesher` and checks identical grids, materials, owners, PEC sheets and face flags, lumped elements, subcell composition and features), analytical RF formulas (Hammerstad-Jensen, Wheeler, Kirschning-Jansen, ABCD, Balanis), `ScenarioReport`/`PolarPlotData`/`RadiationPattern3D`, and full Rust E2E RF integration tests |
| `engine/electrostatic_3d` | Rust | Auxiliary electrostatic crate |
| `engine/visualiser_ui` | Rust + WGSL | Platform-agnostic `egui` + `egui-wgpu` + `egui_plot` visualization crate: owns all visualization WGSL shaders (`shaders/*.wgsl` with 1:1 `src/shaders/*.rs` bindings), shared `Camera3D` and `PhysicalView` (one pinhole camera in metres for rays, projection, and perspective depth), depth-writing variants of the CSG raymarch and Yee DDA pipelines (`with_depth` / `prepare_draw_depth`, `VIEW_DEPTH_FORMAT`), `gizmos` (`GizmoList` boxes/arrows/crosses, `ShaderGizmoLines` screen-width lines depth-tested against raymarched views with a dimmed X-ray pass, `ViewTarget` offscreen colour + depth), composable `FieldRenderShader` layers (`VolumeLayer`, single-slice `Slice3DLayer`, `Lobe3DLayer`, headless `OverlayLayer`, `CsgGeomLayer` (from a `ContinuousScene`), `YeeGridLayer` (from a meshed `DiscreteScene` + `MeshReport`, optionally coloured per cell via `set_cell_colors` / `pack_rgba8`), `scene_pack` (`#[repr(C)]` CSG op, material and Yee-grid buffers for those two shaders, @pitfall(PIT-003)), `SceneComposer`), `SceneViewport`, `RadiationLobeViewer`, 2D polar plots, 3D/2D setup/NTFF/XYZ-triad overlays (`SceneOverlay`), `VisualiserUi`, `SimulationDriver`, and `RunningSimDriver` (no `winit`, `eframe`, or `ec_fdtd_scenarios`) |
| `engine/workbench_app` | Rust + HTML (Trunk) | Thin multi-page `eframe` host binary consolidating `page_*` crates (`cargo run -p workbench_app` with native top tabs on desktop; `trunk build` for browser WebGPU/WASM driven by Vue hash routes `#/app/*`) |
| `engine/page_tests` | Rust | Interactive RF & physics validation tests page (`TestsPage` wrapping `VisualiserUi<ScenarioDriver>`) for all 32 built-in scenarios |
| `engine/page_phased_array_2d` | Rust | Interactive real-time steerable 2D planar microstrip patch phased array page (`PhasedArray2dPage`) with leaky NTFF lobes & Balanis error tracking |
| `engine/page_geometry` | Rust | Interactive 3D CSG geometry & graded Yee-grid mesher page (`GeometryPage`) with side-by-side analytical CSG raymarch and non-uniform Yee-grid DDA views rendered offscreen with depth, presets as plain `ContinuousScene` functions (`presets.rs`; ports, loads, a voltage probe and a far-field box) meshed with a `Mesher` built from the sliders, click-to-select by scene id in either view shared with the Painter's List, depth-tested gizmos for features, the selection, and what it lowered into, grading rulers along the domain edges (cells coloured by grading ratio, ticks by anchor source), the selection's anchor planes, domain/PML outlines, feature labels, Yee-view colour-by modes (material, owning op, εr, σ on a log scale, μr, mixed-cell dominant fraction) with a legend, an `inspect` module (every shape, snapped feature and `DiscreteScene` entry as an id-tagged box, SDF/box ray picking, DDA `pick_cell`, mesh-line table rows, cell quantities), an Inspector panel (the selection's `MeshReport::trace`, the last hovered Yee cell with ε/σ/μ, mixed-cell composition, owner, and the reason for each bounding grid line, and a per-axis mesh-line table that draws the picked plane), an Equivalent circuit section (bakes the meshed DiscreteScene on the UI GPU, auto after each rebuild, and reads back R/C/L; slice heatmap per family and plane on a log scale with open/PEC-shorted resistors flagged and a hover readout, the slice's elements and the inspected cell's 12 edges or 6 faces drawn as coloured 3D glyphs, and the cell's 18 element values), and live FDTD guideline diagnostics |
| `engine/visualise_running` | Rust | Dedicated live running-simulation native visualiser library & demo binary (`cargo run -p visualise_running`) hosting `RunningWindow` / `PumpWindow` (`winit`), called by `ec_fdtd_py` to display live setup parameters, step/time, polar plots, 3D lobes, and 3D/2D probe/NTFF/source/PEC/lumped/CPML overlays |
| `engine/ec_fdtd_py` | Rust (PyO3) + Python | Python/NumPy bindings (`ec_fdtd` package) built with `maturin`, exposing `GpuContext`, `GpuStream`, `GpuEvent`, `FieldData`, `DiscreteScene`, `Simulation`, `*Readback`, `ProbeTicket`, `PortProbe`, `NtffProbeSpec`/`eval_ntff_*`, PEC sheets, lumped RLC, `ec_fdtd.rf`, `Window` (via `visualise_running`), shared `Camera3D`, composable `VolumeRenderer`/`SliceRenderer`/`LobeRenderer`/`OverlayRenderer`, `RenderTarget` (with `.clear`), `FieldStreamer`, and event-driven `asyncio` helpers |
| `proofs/` | Python (SymPy) | Symbolic derivations, numerical discretization checks, LaTeX equation generator (`proofs/equations.tex`), and cross-repo equation-reference verification (`test_equation_refs.py`) |
| `web_app/` | TypeScript + Vue 3 + VitePress | Static GitHub Pages web application (`#/` Home, `#/app/*` embedded `workbench_app` WebGPU workbench, `/docs/` VitePress MathJax documentation cross-checked against `proofs/equations.tex`) |
| `pdfs/` | PDF | Reference papers and lecture notes (EC-FDTD, PML, geometric/algebraic multigrid) |

---

## 2. Prerequisites & Environment Setup

### Rust
- Recent stable Rust toolchain (edition `2024`, `rust-version >= 1.85`).
- A WebGPU-capable graphics driver (Vulkan, DX12, Metal, or OpenGL) for GPU tests and the desktop visualiser.

### WebAssembly / Browser WebGPU (Optional)
Required only for running `workbench_app` in the browser:
- Install the `wasm32` Rust target: `rustup target add wasm32-unknown-unknown`
- Install [Trunk](https://trunkrs.dev/) for serving/bundling the `eframe` web app: `cargo install trunk`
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

Root `Cargo.toml` sets `default-members` to the pure-Rust crates (`gpu_common`, `ec_fdtd_3d`, `em_geom`, `ec_fdtd_geom`, `ec_fdtd_scenarios`, `electrostatic_3d`, `visualiser_ui`, `page_tests`, `page_phased_array_2d`, `page_geometry`, `workbench_app`, `visualise_running`), keeping `ec_fdtd_py` out of default `cargo` invocations so pure-Rust workflows do not require a Python interpreter on `PATH`.

### Build & Run the Visualiser Binaries
```bash
# Built-in multi-page workbench (native desktop tabs: Tests, Demo, ...)
cargo run -p workbench_app
cargo run --release -p workbench_app

# Standalone live running-simulation visualiser demo (setup + 3D/2D probe overlays)
cargo run -p visualise_running
```

`workbench_app` hosts the multi-page workbench (including `page_tests`'s `ScenarioDriver` where you can run all 32 validation scenarios with one click, inspect the Suite Overview pass/fail dashboard, edit parameters, and view live `egui_plot` RF curves, 2D polar plots, and 3D radiation lobes). `visualise_running` is the lightweight running-simulation window used by `ec_fdtd_py` (`ec_fdtd.Window`).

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

# Run headless visualiser_ui, em_geom, ec_fdtd_geom & page_tests tests
cargo test -p em_geom
cargo test -p ec_fdtd_geom
cargo test -p visualiser_ui --test drivers
cargo test -p visualiser_ui --test grid_viewer
cargo test -p visualiser_ui --test volume_viewer
cargo test -p visualiser_ui --test layers
cargo test -p visualiser_ui --test renderers
cargo test -p visualiser_ui --test geometry_renderers
cargo test -p page_tests --test scenarios
```

### Browser / WebGPU (`wasm32`) — `workbench_app`
`workbench_app` mounts the exact same `WorkbenchApp` (`eframe` hosting `page_tests`, `page_phased_array_2d`, etc.) onto an HTML `<canvas>` using WebGPU (`wgpu::Backends::BROWSER_WEBGPU`, no WebGL2 fallback):

```bash
# Serve the interactive workbench in the browser at http://127.0.0.1:8080
cd engine/workbench_app
trunk serve

# Or build a static release bundle into engine/workbench_app/dist/
trunk build --release
```

To type-check/lint the `wasm32` target:

```bash
cargo clippy -p workbench_app --target wasm32-unknown-unknown -- -D warnings
```

> **Note:** Browser execution requires WebGPU support (Chrome/Edge 113+, Firefox Nightly, or Safari 18+) on `localhost` or HTTPS. If WebGPU is unavailable, the loading overlay in `engine/workbench_app/index.html` displays the initialization error directly.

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

The `web_app/` directory contains all TypeScript, Vue 3 (hash router), Tailwind/DaisyUI, and VitePress + MathJax (`web_app/docs/`) files, assembling a single static `web_app/dist/` bundle ready for GitHub Pages (`#/` Home, `#/app/*` embedded `workbench_app` WebGPU workbench, and `/docs/` VitePress site).

Run from `web_app/` (after `npm install`):

```bash
cd web_app

# Build the full static GitHub Pages bundle (WASM workbench -> type-check -> Vue SPA -> VitePress docs) into web_app/dist/
npm run build
# For a GitHub Pages subpath (e.g. /<repo>/), set VITE_BASE_URL=/<repo>/ before running build

# Preview the assembled static site locally at http://localhost:4173
npm run preview

# Local development server (starts Vue SPA on :5173 proxying /docs to VitePress on 127.0.0.1:5179)
npm run dev

# Individual utility commands
npm run build:wasm    # Rebuilds engine/workbench_app via Trunk into web_app/public/app/
npm run type-check
npm run lint
npm run test
```

### Equation-Reference Workflow Across Languages
1. Derive or modify equations symbolically in `proofs/` (`fdtd.py`, `ec_fdtd.py`, `cpml.py`) and verify zero residual.
2. Regenerate `proofs/equations.tex` via `python -m proofs.print_equations`.
3. Update the corresponding WGSL/Rust kernels with `@equation(X.Y.Z)` comments and the VitePress derivations in `web_app/docs/*.md` with `\tag{X.Y.Z}` and `` `(X.Y.Z)` `` inline references.
4. Run `python -m proofs.run_tests` (from repo root) and `npm run build` (from `web_app/`) to verify zero residual, zero broken/duplicate equation tags across `web_app/docs/` and `engine/`, and clean MathJax rendering.

---

## 7. Full Verification Checklist

With `venv` activated from the repository root:

```bash
# 1. Pure-Rust workspace tests & lint checks (gpu_common, solver, CPML, lumped/PEC, 32 RF scenarios, viewers, drivers)
cargo clippy --workspace --all-targets -- -D warnings
cargo test

# 2. WASM / browser WebGPU lint check
cargo clippy -p workbench_app --target wasm32-unknown-unknown -- -D warnings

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
```

---

## 8. Engineering Pitfalls & Invariants

Non-obvious architectural constraints and failure modes (WebGPU 8-storage-buffer limit, CPML pole shift, WGSL struct alignment, Windows `naga` stack overflow, `wasm32` UI portability, Trunk SRI, etc.) are documented in `web_app/docs/pitfalls/` (`PIT-NNN.md`) rather than duplicated here.

- In source code, enforcement points carry a concise `@pitfall(PIT-NNN)` comment. That brief inline pointer is sufficient for normal work — open `web_app/docs/pitfalls/PIT-NNN.md` whenever you need the full root cause, constraints, or guarding tests before changing code near that invariant.
- Run `python -m proofs.run_tests -n pitfalls` (included in `python -m proofs.run_tests`) to verify all `@pitfall(PIT-NNN)` annotations in code and `web_app/docs/pitfalls/index.md` entries stay in sync.
