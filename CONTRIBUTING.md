# Contributing & Development Guide

This document explains how every part of the workspace is structured, built, run, and tested, including cross-language build dependencies between the Rust crates, Python/NumPy bindings, and symbolic mathematical proofs.

---

## 1. Repository Layout

| Path | Language | Role |
| --- | --- | --- |
| `engine/gpu_common` | Rust | Shared `wgpu` helpers (`NdGpuArray`, `GpuBufferBinding`, `WgpuContext`, `Camera2D`, test harness) |
| `engine/ec_fdtd_3d` | Rust + WGSL | Core headless 3D Equivalent-Circuit FDTD solver, configurable CFL Courant number, CFS-CPML, 2D PEC sheets, lumped RLC elements, GPU probes (`PortProbe`, `interior_energy`, spatial/temporal stride), composable `StopCondition`, `FieldStreamer`, and `Simulation` facade |
| `engine/ec_fdtd_scenarios` | Rust | Unified RF/physics validation scenarios (23 built-in cases, including differential pairs and X/Y/Z CPML decay), analytical RF formulas (Hammerstad-Jensen, Wheeler, Kirschning-Jansen, ABCD), `ScenarioReport`, and full Rust E2E RF integration tests |
| `engine/electrostatic_3d` | Rust | Auxiliary electrostatic crate |
| `engine/visualiser_ui` | Rust | Platform-agnostic `egui` + `egui-wgpu` + `egui_plot` UI building blocks: 2D slice & 3D volume viewers, 3D/2D setup & probe overlays (`SceneOverlay`), `OffscreenRenderer`, `VisualiserUi`, `SimulationDriver`, and `RunningSimDriver` (no `winit`, `eframe`, or `ec_fdtd_scenarios`) |
| `engine/visualise_tests` | Rust | Standalone `eframe` desktop workbench binary (`cargo run -p visualise_tests`) hosting `ScenarioDriver` to visually run and inspect all 23 built-in RF/physics validation tests (complementing headless `cargo test -p ec_fdtd_scenarios`) |
| `engine/visualise_running` | Rust | Dedicated live running-simulation native visualiser library & demo binary (`cargo run -p visualise_running`) hosting `RunningWindow` / `PumpWindow` (`winit`), called by `ec_fdtd_py` to display live setup parameters, step/time, and 3D/2D field probe, source, PEC, lumped, and CPML overlays |
| `engine/ec_fdtd_py` | Rust (PyO3) + Python | Python/NumPy bindings (`ec_fdtd` package) built with `maturin`, exposing `Simulation(...)` (with `courant_number`), `edit_materials()`, `PortProbe`, strided/interior energy probes, PEC sheets, lumped RLC, `StopCondition` / `run_until_stop()`, `ec_fdtd.rf`, `Window` (via `visualise_running`), `OffscreenRenderer`, `FieldStreamer`, and `asyncio` helpers |
| `proofs/` | Python (SymPy) | Symbolic derivations, numerical discretization checks, and LaTeX equation generator (`proofs/equations.tex`) |

---

## 2. Prerequisites & Environment Setup

### Rust
- Recent stable Rust toolchain (edition `2024`, `rust-version >= 1.85`).
- A WebGPU-capable graphics driver (Vulkan, DX12, Metal, or OpenGL) for GPU tests and the visualiser.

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

`visualise_tests` opens directly into the `ScenarioDriver` workbench where you can run all 23 validation scenarios with one click, inspect the Suite Overview pass/fail dashboard, edit parameters, and view live `egui_plot` RF curves. `visualise_running` is the lightweight running-simulation window used by `ec_fdtd_py` (`ec_fdtd.Window`).

### Run Rust Tests
```bash
# Run all unit and GPU integration tests across the default Rust crates
cargo test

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

# Run headless visualiser_ui & visualise_tests widget, driver, offscreen, and scenario tests
cargo test -p visualiser_ui --test drivers
cargo test -p visualiser_ui --test grid_viewer
cargo test -p visualiser_ui --test volume_viewer
cargo test -p visualiser_ui --test offscreen
cargo test -p visualise_tests --test scenarios
```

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

# Run interactive & headless Python demos (Options 1, 2, and 3)
python engine/ec_fdtd_py/examples/demo_running_visualiser.py
python engine/ec_fdtd_py/examples/demo_headless_video.py
python engine/ec_fdtd_py/examples/demo_async_stream.py
```

### Build a Distributable Wheel
```bash
python -m maturin build --release --manifest-path engine/ec_fdtd_py/Cargo.toml
```

---

## 5. Symbolic Proofs & Equation Generation (`proofs/`)

The `proofs/` package uses SymPy to derive the continuous and discretized Equivalent-Circuit FDTD + CFS-CPML update equations and verify their discretization residuals equal zero.

With `venv` activated, run from the repository root:

```bash
# Run all symbolic & numerical proof checks (FDTD + CPML)
python -m proofs.run_tests

# Type-check proofs (uses root mypy.ini)
python -m mypy

# Regenerate proofs/equations.tex from the symbolic derivations
python -m proofs.print_equations
```

`proofs/print_equations.py` also supports `-o -` (write to stdout) and `-n <namespace...>` to print individual sections. When updating equations, keep `@equation(X.Y.Z)` comments in Rust/WGSL code aligned with the generated labels in `proofs/equations.tex`.

---

## 6. Full Verification Checklist

With `venv` activated from the repository root:

```bash
# 1. Pure-Rust workspace tests & lint checks (solver, CPML, lumped/PEC, 23 RF scenarios, viewers, drivers)
cargo clippy --workspace --all-targets -- -D warnings
cargo test

# 2. Rebuild & test Python/NumPy bindings
python -m maturin develop --manifest-path engine/ec_fdtd_py/Cargo.toml
python -m pytest -v engine/ec_fdtd_py/tests
python -m mypy engine/ec_fdtd_py/python engine/ec_fdtd_py/tests engine/ec_fdtd_py/examples

# 3. Symbolic proofs & type checks
python -m proofs.run_tests
python -m mypy
```

---

## 7. Key Architectural Constraints

- **WebGPU 8-storage-buffer limit:** Every WGSL shader stage must bind at most **8 storage buffers** (`wgpu::Limits::default().max_storage_buffers_per_shader_stage == 8`) so the solver remains portable to browsers/WASM. This is enforced by `engine_runs_within_webgpu_8_storage_buffer_limit` (`ec_fdtd_3d/tests/runner.rs`), `simulation_and_probes_run_within_webgpu_8_storage_buffer_limit` (`ec_fdtd_3d/tests/simulation.rs`), `decay_stop_and_lumped_elements_fit_webgpu_8_storage_buffer_limit` (`ec_fdtd_3d/tests/lumped.rs`), and `test_port_probe_multi_source_and_strict_webgpu_limits` (`test_ec_fdtd.py`).
- **Platform-agnostic `visualiser_ui`:** Keep `engine/visualiser_ui` free of `winit`, `eframe`, `ec_fdtd_scenarios`, `std::thread`, and blocking `device.poll` calls so it stays portable to native desktop, `eframe`, and `wasm32`. Live probe readbacks use non-blocking `PendingProbeReadback::try_take`, and `wgpu` handles live inside `egui_wgpu::Renderer::callback_resources` (not inside `CallbackTrait` structs) so callbacks remain `Send + Sync` on `wasm32`.
- **Rust-owned `wgpu` context:** `ec_fdtd_3d` / `ec_fdtd_py` create and own the `wgpu` `Device` and `Queue` (`WgpuContext`) and share them zero-copy with `visualise_running`, `OffscreenRenderer`, and `FieldStreamer`. KiCad 9+ IPC plugins should target the Python `ec_fdtd` package rather than passing GPU handles across FFI.
- **CFS-CPML pole shift (`DEFAULT_CPML_ALPHA_FACTOR`):** Keep `alpha_factor` small (`0.0005`, placing $f_\alpha$ ~100× below the resolved passband) so low-frequency / DC waves do not stall inside the CPML and rebound off the outer PEC walls. `ec_fdtd_3d/tests/cpml_axis.rs` and `ec_fdtd_scenarios/tests/cpml_decay.rs` guard against regressions along X, Y, and Z.
- **GPU buffer layouts:** Uniform and storage structs shared with WGSL must be `#[repr(C)]`, derive `bytemuck::Pod` / `Zeroable`, and include compile-time size/offset assertions matching WGSL alignment rules.
