# Contributing

How the repository is laid out, and how to build, run and test each part.

## Quick start

With a Python virtual environment active (see [Setup](#setup)):

```bash
cargo run --release -p workbench_app                 # the workbench
cargo test                                           # every Rust test
cargo clippy --workspace --all-targets -- -D warnings
```

Before a pull request, run the [checklist](#before-a-pull-request).

## Repository layout

| Path | What it is |
| --- | --- |
| `engine/gpu_common` | WebGPU plumbing: context, streams, events, readbacks, buffer pools, polling |
| `engine/ec_fdtd_3d` | The solver: `ContinuousScene` → `Mesher` → `DiscreteScene` → GPU `Simulation` |
| `engine/ec_fdtd_scenarios` | The 41 validation scenarios, RF formulas and end-to-end tests |
| `engine/sim_report` | Report data (metrics, plots, radiation patterns) shared by scenarios and UI |
| `engine/visualiser_ui` | The workbench UI, layered 3D scene, geometry inspector and shaders |
| `engine/page_tests` | Workbench page that runs the validation scenarios |
| `engine/page_phased_array_2d` | Workbench page that steers a 2D patch array live |
| `engine/page_remote` | Workbench page (`RemoteViewer`) for live externally-driven simulations |
| `engine/workbench_app` | Desktop and browser app hosting the `page_*` crates |
| `engine/remote_workbench` | Native window host (`RemoteWindow`) for `page_remote`, used by the Python bindings |
| `engine/ec_fdtd_py` | Python / NumPy bindings (the `ec_fdtd` package) |
| `engine/electrostatic_3d` | Placeholder for an electrostatic solver; empty for now |
| `proofs/` | SymPy derivations of the update equations, and the cross-reference checks |
| `web_app/` | Vue site with the browser workbench and the VitePress docs (`web_app/docs/`) |
| `pdfs/` | Reference papers and lecture notes |

Each crate's own documentation (`cargo doc --open`) describes its parts in detail.

## Setup

| You need | For |
| --- | --- |
| Rust 1.85+ (edition 2024) and a GPU with Vulkan, DirectX 12, Metal or OpenGL | Everything |
| Python 3.13+ in a `venv` | `cargo test` (see below), the Python bindings and `proofs/` |
| `wasm32-unknown-unknown` target and [Trunk](https://trunkrs.dev/) | The browser build |
| Node.js (version in `web_app/package.json`) and npm 10+ | The website and docs |

**Python.** Create the virtual environment in the repository root and install the
dependencies:

```powershell
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```bash
# Linux / macOS
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

Activate it before running `cargo`: `ec_fdtd_py` is a default workspace member, and its
`pyo3` build needs a Python interpreter on `PATH`. To work without Python, add
`--workspace --exclude ec_fdtd_py` to `cargo` commands. Run Python tools as `python -m <tool>`
so they use the venv.

**Browser build.** `rustup target add wasm32-unknown-unknown` and `cargo install trunk`. It
needs a WebGPU browser: Chrome or Edge 113+, Firefox Nightly, or Safari 18+.

**Website.** `npm install` in `web_app/`.

## Rust

```bash
cargo run --release -p workbench_app    # the workbench (Tests and Phased Array 2D pages)
cargo run -p remote_workbench           # the standalone remote workbench window demo

cargo test                              # everything
cargo test -p ec_fdtd_scenarios         # the RF validation suite
cargo test -p ec_fdtd_3d --test mesher  # one test file: <crate>/tests/<name>.rs
```

Most tests need a GPU. The RF validation suite is the slow part; while iterating, run the test
file for what you changed.

### Browser build (`wasm32`)

`workbench_app` runs the same app in the browser on WebGPU (there is no WebGL fallback):

```bash
cd engine/workbench_app
trunk serve                                         # http://127.0.0.1:8080
trunk build --release --no-sri --public-url ./      # static bundle in dist/
cargo clippy -p workbench_app --target wasm32-unknown-unknown -- -D warnings
```

`--no-sri` skips subresource-integrity hashes and `--public-url ./` makes the bundle work from
any path. The page must be served from `localhost` or HTTPS; if WebGPU is unavailable, the
loading screen shows the error.

## Python bindings

`import ec_fdtd` loads a compiled extension, so build it into the venv first, and again after
any Rust change in `ec_fdtd_py` or the crates it uses (`ec_fdtd_3d`, `gpu_common`,
`visualiser_ui`, `page_remote`, `remote_workbench`):

```bash
python -m maturin develop --manifest-path engine/ec_fdtd_py/Cargo.toml            # debug
python -m maturin develop --release --manifest-path engine/ec_fdtd_py/Cargo.toml  # for big grids
python -m maturin build --release --manifest-path engine/ec_fdtd_py/Cargo.toml    # a wheel
```

```bash
python -m pytest -v engine/ec_fdtd_py/tests
python -m mypy engine/ec_fdtd_py/python engine/ec_fdtd_py/tests engine/ec_fdtd_py/examples
python engine/ec_fdtd_py/examples/demo_patch_antenna.py     # see examples/ for the others
```

The physics is validated in Rust; the Python tests cover the bindings, `ec_fdtd.rf` and a few
end-to-end runs. `test_window.py` opens a real window, and skips itself where it can't or when
`EC_FDTD_SKIP_WINDOW_TESTS` is set.

## Equations and proofs

`proofs/` derives the FDTD, EC-FDTD and CFS-CPML update equations in SymPy, checks that their
discretisation residuals are zero, and generates `proofs/equations.tex`. Each equation has a
number, cited as `@equation(X.Y.Z)` in Rust and WGSL and as `\tag{X.Y.Z}` or `` `(X.Y.Z)` `` in
the docs.

```bash
python -m proofs.run_tests               # derivations and all cross-reference checks
python -m proofs.run_tests -n equations  # only the equation-number check
python -m proofs.print_equations         # regenerate proofs/equations.tex
python -m mypy                           # type-check proofs/
```

To change an equation: edit the derivation in `proofs/`, regenerate `equations.tex`, update the
`@equation` comments in the kernels and the derivation pages in `web_app/docs/`, then run
`python -m proofs.run_tests`.

## Website and docs

`web_app/` builds one static site: the home page, the browser workbench (`#/app/*`), the Rust
API docs and the VitePress docs (`/docs/`). From `web_app/`:

```bash
npm run dev          # all dev servers at once (see the dev:* scripts in package.json)
npm run build        # the full site into dist/; set VITE_BASE_URL=/<repo>/ for a subpath
npm run preview      # serve dist/ at http://localhost:4173
npm run type-check
npm run lint
npm run test
```

`npm run build:wasm` and `npm run build:rustdocs` rebuild just the workbench or the API docs.
This file is also the docs site's contributing page.

## Pitfalls

Non-obvious constraints (the WebGPU 8-storage-buffer limit, WGSL struct alignment, CPML pole
shift, Windows `naga` stack overflow, Trunk SRI and others) are written up in
`web_app/docs/pitfalls/PIT-NNN.md`. Code that depends on one carries an `@pitfall(PIT-NNN)`
comment: read the page before changing that code. `python -m proofs.run_tests` checks that
every reference matches a page.

## Before a pull request

With the venv active, from the repository root:

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p workbench_app --target wasm32-unknown-unknown -- -D warnings
cargo test

python -m maturin develop --manifest-path engine/ec_fdtd_py/Cargo.toml
python -m pytest -v engine/ec_fdtd_py/tests
python -m mypy engine/ec_fdtd_py/python engine/ec_fdtd_py/tests engine/ec_fdtd_py/examples

python -m proofs.run_tests
python -m mypy

npm --prefix web_app run type-check
npm --prefix web_app run lint
npm --prefix web_app run build
```
