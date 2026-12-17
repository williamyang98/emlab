# Contributing

How the repository is laid out, and how to build, run and test each part.

## Quick start

With a Python virtual environment active (see [Setup](#setup)):

```bash
cargo run --release -p workbench_app                 # the workbench
cargo test --release                                 # every Rust test but the slow ones
cargo clippy --workspace --all-targets -- -D warnings
```

Before a pull request, run the [checklist](#before-a-pull-request).

## Repository layout

| Path | What it is |
| --- | --- |
| `engine/gpu_common` | WebGPU plumbing: context, streams, events, readbacks, buffer pools, polling |
| `engine/rf_math` | Shared textbook RF & antenna formulas (Hammerstad–Jensen, Kirschning–Jansen, Cohn stripline, Balanis arrays, TDR, S-parameters, FFT), and the parametric search (`ParamSearch`) |
| `engine/ec_fdtd_3d` | The solver: `ContinuousScene` → `Mesher` → `DiscreteScene` → GPU `Simulation` |
| `engine/via_3d` | 3D PCB via pipeline (`ViaConfig` → `ViaResults`) and `ui`-gated Via 3D page |
| `engine/phased_array_3d` | 1D/2D planar patch phased-array pipeline and `ui`-gated Phased Array 3D page |
| `engine/transmission_line_3d` | Composable microstrip/stripline/differential/guard-trace pipeline and `ui`-gated page |
| `engine/pcb_stackup` | Reusable PCB stackup descriptor, material/copper presets, and `ui`-gated table editor and 2D diagram |
| `engine/ec_fdtd_scenarios` | The 41 validation scenarios and end-to-end tests |
| `engine/bench_scenarios` | Scenario benchmark runner and history tracking |
| `engine/sim_report` | Report data (metrics, plots, radiation patterns) shared by scenarios and UI |
| `engine/visualiser_ui` | The workbench UI, layered 3D scene, geometry inspector and shaders |
| `engine/electrostatic_2d` | Pure-CPU 2D inhomogeneous Cartesian & cylindrical electrostatic solver (`faer` sparse LU) and non-blocking native/WASM worker |
| `engine/electrostatic_2d_ui` | Shared 2D workbench UI shell (`Workbench2dUi`), theme-aware 4-layer 2D viewport, inspector, and reusable form widgets |
| `engine/search_ui` | `Parameter Search` tab shared by the designers' pages (`SearchPanel`) |
| `engine/transmission_line_2d` | 2D quasi-TEM PCB transmission-line solver, parametric search, and `ui`-gated page |
| `engine/single_ended_via_side_2d` | 2D axisymmetric single-ended via side cross-section solver, parametric search, and `ui`-gated page |
| `engine/page_tests` | Workbench page that runs the validation scenarios |
| `engine/page_remote` | Workbench page (`RemoteViewer`) for live externally-driven simulations |
| `engine/workbench_app` | Desktop and browser app hosting the workbench pages |
| `engine/remote_workbench` | Native window host (`RemoteWindow`) for `page_remote`, used by the Python bindings |
| `engine/em_lab_py` | Python / NumPy bindings (the `em_lab` package) |
| `engine/electrostatic_3d` | Placeholder for an electrostatic solver; only draft shaders so far |
| `proofs/` | SymPy derivations of the update equations, and the cross-reference checks |
| `web_app/` | Vue site with the browser workbench and the VitePress docs (`web_app/docs/`), including the `em_lab` guide (`web_app/docs/python/`) |
| `pdfs/` | Reference papers and lecture notes |

Each crate's own documentation (`cargo doc --open`) describes its parts in detail.

How these fit together, and where new code should go, is in `web_app/docs/guide/architecture.md`
(Architecture on the docs site). Read it before you add a crate or change what one depends on.

## Setup

| You need | For |
| --- | --- |
| Rust 1.85+ (edition 2024) and a GPU with Vulkan, DirectX 12, Metal or OpenGL | Everything |
| Python 3.13+ in a `venv` (the `em_lab` package itself supports 3.10+) | `cargo test` (see below), the Python bindings and `proofs/` |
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

Activate it before running `cargo`: `em_lab_py` is a default workspace member, and its
`pyo3` build needs a Python interpreter on `PATH`. To work without Python, add
`--workspace --exclude em_lab_py` to `cargo` commands. Run Python tools as `python -m <tool>`
so they use the venv.

**Browser build.** `rustup target add wasm32-unknown-unknown` and `cargo install trunk`. It
needs a WebGPU browser: Chrome or Edge 113+, Firefox Nightly or Safari 18+.

**Website.** `npm install` in `web_app/`.

## Rust

```bash
cargo run --release -p workbench_app    # the workbench (Tests, Phased Array 3D, Via 3D, Transmission Line 3D)
cargo run -p remote_workbench           # the standalone remote workbench window demo

cargo test --release --features via_3d/ui -p via_3d  # one crate, with its page: use this while iterating
cargo test --release -p ec_fdtd_3d --test mesher     # one test file: <crate>/tests/<name>.rs
cargo test --release --workspace --all-features --exclude em_lab_py   # everything but the slow tests
cargo test --release --workspace --all-features --exclude em_lab_py --tests -- --ignored  # the slow ones
```

Most tests need a GPU. Build them with `--release`: they run much faster. While iterating, test only
the crate you changed; rebuilding the whole workspace takes longer than that crate's tests.

**Slow tests** are marked `#[ignore = "slow: …"]` and run only when asked for. Run them before a pull
request that changes the solver, the mesher or a scenario. Mark a test that takes over a minute, and
keep a quick one beside it that covers the same code.

**A scenario runs once.** `ec_fdtd_scenarios/tests/catalog.rs` runs each one and checks what it declares.
Write another test only for what that cannot see, such as how several runs compare. Its
`scenarios_run_once` test fails when another test file there runs scenarios.

**When a new test replaces old ones, delete them in the same commit.** Every scenario once ran three
times, for 18 minutes, because the catalog was added beside the tests it replaced. Nothing fails when
that happens, so compare the run time before and after a change to the tests.

**To find what is slow,** `cargo test` prints how long each test file took. For each test, start the
built test program that `cargo test` names after `Running`, from its crate's folder:

```bash
RUSTC_BOOTSTRAP=1 <program> -Z unstable-options --report-time --test-threads=1
```

To time the scenarios and compare runs, use `cargo run -p bench_scenarios --release`; its guide is
`web_app/docs/guide/benchmark.md` (Benchmarking on the docs site).

**Doc comments & intra-doc links.** `cargo clippy` does not run `rustdoc`, so stale, moved, private,
or redundant intra-doc links only surface during `cargo doc`. Use `` [`Item`] `` (or
`` [`crate::Item`] ``) for public items so `rustdoc` verifies renames and removals automatically,
omit redundant explicit targets when the item is already in scope, and use plain backticks
(`` `Item` ``) for private items or conceptual names. Verify with:

```bash
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
```

### Adding a new workbench page

A page is the front end of a design, in the same crate: see the architecture guide for what a design is.
Feature pages (`via_3d`, `phased_array_3d`, `transmission_line_3d`) follow one self-contained
crate layout built directly on `ec_fdtd_3d`'s stable types:

```text
Config ──► ContinuousScene ──► Mesher ──► (DiscreteScene, MeshReport) ──► Simulation ──► Results
```

1. **Create `engine/<name>`** with `default = []` (headless) and
   `ui = ["dep:egui", "dep:egui-wgpu", "dep:visualiser_ui"]`:
   - `src/config.rs`: plain data descriptor with `validate()`, `build() -> Result<ContinuousScene, String>`, and `mesher() -> Result<Mesher, String>`. Label ports/probes/sources on `ContinuousScene` so downstream stages need no wrapper structs.
   - `src/runner.rs`: resolves handles by label from `ContinuousScene` (`find_port`, `find_probe`…), bakes `Simulation`, exposes headless `run_to_completion().await` (for tests) and non-blocking stepping (for UI/WASM). Take a scene that is already meshed (`from_meshed` in the 3D crates), so a caller can change it first. A 2D crate adds `prepare_meshed` to its config instead, which returns an `electrostatic_2d::Solve2d` to `run` or `start` in the background.
   - `src/results.rs`: GPU-free result struct and post-processing. Put reusable textbook equations in `engine/rf_math` with citations.
   - `src/search.rs` (optional): `rf_math::SearchDesign` for the config, which says what a search can vary and read. The page adds names with `search_ui::SearchPage` and gets the whole search tab.
   - `src/page.rs` (`#[cfg(feature = "ui")]`): `Driver` (`SimSource` + `WorkbenchPage`) and `Page` (`VisualiserUi<Driver>`), keeping the egui editor co-located with `Config`. If the probe set implements `ec_fdtd_3d::PulsedRun`, hold a `visualiser_ui::pulsed_driver::PulsedDriver`: it steps the run, reads the probes back and keeps the results up to date.
   - `tests/`: pure-CPU meshing tests on `(DiscreteScene, MeshReport)` plus a GPU end-to-end test.
2. **Register the page**:
   - Add `"engine/<name>"` to `Cargo.toml` (`members` and `default-members`).
   - Add `<name> = { path = "../<name>", features = ["ui"] }` to `engine/workbench_app/Cargo.toml` and register a `PageId` variant in `engine/workbench_app/src/app.rs`.
   - Add the route slug in `web_app/src/workbenchPages.ts` and a card in `web_app/src/views/HomeView.vue`.

For UI layout, typography, theme palettes, icons, dirty-field feedback, and Workbench layer
conventions (for both 3D `VisualiserUi` and 2D `Workbench2dUi` pages), follow
`web_app/docs/guide/egui_style_guide.md` (egui Style Guide on the docs site).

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

`import em_lab` loads a compiled extension, so build it into the venv first, and again after
any Rust change in `em_lab_py` or the crates it uses (`ec_fdtd_3d`, `electrostatic_2d`,
`gpu_common`, `page_remote`, `pcb_stackup`, `phased_array_3d`, `remote_workbench`, `rf_math`,
`single_ended_via_side_2d`, `transmission_line_2d`, `transmission_line_3d`, `via_3d`, `via_top_2d`,
`visualiser_ui`):

```bash
python -m maturin develop --manifest-path engine/em_lab_py/Cargo.toml            # debug
python -m maturin develop --release --manifest-path engine/em_lab_py/Cargo.toml  # for big grids
python -m maturin build --release --manifest-path engine/em_lab_py/Cargo.toml    # a wheel
python -m maturin develop --no-default-features --features extension-module --manifest-path engine/em_lab_py/Cargo.toml  # without em_lab.ui
```

If Python still loads an old build, or `import em_lab` fails with `cannot import name 'VERSION'`,
delete `engine/em_lab_py/python/em_lab/_native.cp3*`: builds from before the stable ABI left a file
there that Python prefers to the new one.

**Wheels** use Python's stable ABI, so one per platform covers every CPython from 3.10 on, the version
in `requires-python` and in the `abi3-py310` feature in `Cargo.toml`. `--out dist` collects them, and
`python -m maturin sdist` packs the source with every crate it needs. The version comes from
`Cargo.toml`. A Linux wheel only runs on systems with the same glibc or a newer one, so build those to
share in maturin's `manylinux` container. Code that has to build for the stable ABI can't use PyO3 or
NumPy features that need a newer Python.

| Module | What it is |
| --- | --- |
| `em_lab.gpu` | GPU context, command streams and events, shared by every GPU solver |
| `em_lab.ec_fdtd_3d` | The 3D EC-FDTD solver |
| `em_lab.electrostatic_2d` | The 2D electrostatic solver, on the CPU |
| `em_lab.pcb_stackup` | The layers of a board, for the line and via designs below |
| `em_lab.transmission_line_2d` | PCB traces and differential pairs, solved from a config |
| `em_lab.via_2d` | Vias from the top (`engine/via_top_2d`) and the side (`engine/single_ended_via_side_2d`) |
| `em_lab.transmission_line_3d` | PCB traces and differential pairs, simulated in 3D from a config |
| `em_lab.via_3d` | Vias between microstrips, simulated in 3D: TDR, impedance and S-parameters |
| `em_lab.phased_array_3d` | Steerable patch arrays, simulated in 3D: radiation patterns |
| `em_lab.rf_math` | `engine/rf_math`: analytical line, via and array formulas, pulses, TDR and S-parameters |
| `em_lab.profiler` | Records runs: CPU scopes, GPU passes, why the GPU was idle, Chrome traces |
| `em_lab.testbenches` | Ready-made microstrip boards |
| `em_lab.ui` | Offscreen renderers and the native window; needs the `ui` cargo feature (on by default) |

Everything compiled lives in one extension, `em_lab._native`, with a submodule per Python module.
To add a class or function, register it in its Rust module's `register`, add it to the matching
`python/em_lab/_native/*.pyi` stub, and re-export it from the Python module.

The stubs are also the API reference: `web_app/scripts/gen_python_api.py` turns them into the docs
site's pages. Give anything that its name doesn't explain a docstring there. `tests/test_docs.py` runs
every snippet in the READMEs and the guide (`web_app/docs/python/`), and compares what it prints with
the comments that show its output.

Design configs are immutable: keyword arguments build one and `.replace()` copies it, both through
`set_fields` in `src/fields.rs`, and an invalid one raises `ValueError` when it is made.

A 3D design whose probe set implements `ec_fdtd_3d::PulsedRun` gets its Python simulation class and
`simulate` from `pulsed_simulation_class!` in `src/design_run.rs`. The class shares its
`ec_fdtd_3d.Simulation` with Python, so a script can also step, probe or draw it directly.

```bash
python -m pytest -v engine/em_lab_py/tests
python -m mypy engine/em_lab_py/python engine/em_lab_py/tests engine/em_lab_py/examples
python engine/em_lab_py/examples/demo_patch_antenna.py     # see examples/ for the others
```

The physics is validated in Rust; the Python tests cover the bindings, `em_lab.rf_math` and a few
end-to-end runs. `test_window.py` opens a real window, and skips itself where it can't or when
`EM_LAB_SKIP_WINDOW_TESTS` is set.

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
npm run lint         # fixes what it can; lint:check only reports
npm run test
```

`npm run build:wasm`, `npm run build:rustdocs` and `npm run build:pydocs` rebuild just the workbench,
the Rust API docs or the Python API reference. The last needs Python on `PATH`, but not a build of
`em_lab`; run it before `npm run dev:docs` on its own.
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
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
cargo test --release --workspace --all-features --exclude em_lab_py
# If the solver, the mesher or a scenario changed, the slow tests too:
cargo test --release --workspace --all-features --exclude em_lab_py --tests -- --ignored

python -m maturin develop --manifest-path engine/em_lab_py/Cargo.toml
python -m pytest -v engine/em_lab_py/tests
python -m mypy engine/em_lab_py/python engine/em_lab_py/tests engine/em_lab_py/examples

python -m proofs.run_tests
python -m mypy

npm --prefix web_app run type-check
npm --prefix web_app run lint:check
npm --prefix web_app run build
```

## Commit messages

A summary line, in the form:

```text
type(scope, scope) Summary in the imperative mood
```

- **Scope** is the crate or area touched (`ec_fdtd_3d`, `visualiser_ui`, `docs`, …); list
  several separated by commas. Leave it out only when the change has no clear home.
- **No colon** after the scope. Start the summary with a capital letter and an imperative
  verb ("Add", "Fix", "Declare"), not past tense ("Added", "Fixed"). No trailing full stop.
- Say what the change does for the project, not how the diff looks.

| Type | Use for |
| --- | --- |
| `feat` | A new feature or user-visible behaviour |
| `fix` | A bug fix |
| `fixup` | A follow-up correction to a recent commit |
| `clean` | Removing dead code, leftover files or stale names |
| `refactor` | Restructuring that neither fixes a bug nor adds a feature |
| `perf` | Performance improvements |
| `test` | Adding or correcting tests |
| `docs` | Documentation-only changes |
| `style` | Formatting only, no logic change |
| `build` | Build system or dependency changes (Cargo, Trunk, npm, maturin) |
| `ci` | CI configuration and scripts |
| `chore` | Maintenance that touches neither code nor tests (lint fixes, tooling) |
| `revert` | Reverting a previous commit |

Examples:

```text
feat(via_3d) Add differential vias support
fix(visualiser_ui) Keep layer opacity sliders visible on the selected row
refactor(phased_array_3d, rf_math) Unify the phased_array_3d pipeline and move Balanis math to rf_math
```

### Body

Add a body, after a blank line, whenever the summary alone would leave a reader asking why
or what else changed. Most commits need one; skip it only for small changes the summary
fully explains. Size it to the change: a short paragraph for a small fix, two to five for
a large feature. Wrap lines at about 80 characters.

- Start with the cause or motivation, then what the change does, in plain prose.
- Call out anything a reader could trip over: renamed or removed types, changed defaults,
  tests whose checks or tolerances moved, and measured numbers that shifted (with values).
- Use a bulleted list when the change is a set of separate parts.
- End by pointing at related docs or pitfalls (`PIT-NNN`) if there are any.
- Don't list every file, restate the diff or narrate how you got there.

```text
fix(visualiser_ui) Keep layer opacity sliders visible on the selected row

The slider's trailing fill uses the selection colour, which is also the
selected layer row's background, so the fill vanished on that row. The
layer opacity sliders now fill with the accent colour, which stands out
on every row in both light and dark mode.
```
