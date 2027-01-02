# Contributing

How the repository is laid out, and how to build, run and test each part.

## Quick start

With a Python virtual environment active (see [Setup](#setup)):

```bash
cargo run --release -p workbench_app                 # the workbench
cargo test --release                                 # every Rust test but the slow ones
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

Before a pull request, run the [checklist](#before-a-pull-request).

## Repository layout

| Path | What it is |
| --- | --- |
| `engine/scope` | Named, nested scopes with source locations, which timing and memory tracking attribute work to |
| `engine/mem_track` | A global allocator that counts live CPU memory by scope |
| `engine/job_pool` | Runs heavy CPU work on threads or in Web Workers, behind one handle |
| `engine/gpu_common` | WebGPU plumbing: context, streams, events, readbacks, buffer pools, polling, GPU memory reports |
| `engine/rf_math` | Textbook line, via and antenna formulas, TDR, S-parameters, FFT, and the search for one size (`ParamSearch`) |
| `engine/ec_fdtd_3d` | The solver: `ContinuousScene` → `Mesher` → `DiscreteScene` → GPU `Simulation` |
| `engine/electrostatic_2d` | The 2D electrostatic solver, on the CPU, which can run in the background as a job of `job_pool` |
| `engine/sparse_cholesky` | Sparse Cholesky factorisation on one thread, which solvers keep to solve with many times |
| `engine/multigrid` | Solves large networks of resistors or other conductances by multigrid, in little memory and on several threads |
| `engine/electrothermal_25d` | The 2.5D solver for direct current and heat in stacked thin layers of copper that vias join, on the CPU. Its scene is declared in metres and knows no boards |
| `engine/planar_shapes` | Flat shapes, such as traces, pads and polygons with holes, and where a line crosses them |
| `engine/electrostatic_2d_scenarios` | The 2D electrostatic validation and scaling scenarios |
| `engine/electrothermal_25d_scenarios` | The validation scenarios for how warm a trace gets, against the charts of IPC-2152 and a 3D solver |
| `engine/line_design` | Shared design of a trace or pair: config, presets, sizes to search over, and the settings of its 2D and 3D solver |
| `engine/transmission_line_3d` | Design: traces and differential pairs, in 3D |
| `engine/via_3d` | Design: vias, in 3D, with their optimiser |
| `engine/antenna_3d` | Design: single antennas on a board, in 3D: a patch and an inverted-F. Without a page so far |
| `engine/phased_array_3d` | Design: 1D and 2D patch arrays, in 3D |
| `engine/planar_mom` | What hatched planes change on a line: a planar method of moments (MoM) for one period of the hatch, on the CPU, as a job of `job_pool` |
| `engine/transmission_line_2d` | Design: the cross-section of a trace or pair, with solid or hatched planes |
| `engine/via_design` | Shared via config, stackup presets, 3D preview, 2D feed solver, TDR optimiser, calculator panels, and result types |
| `engine/via_25d` | Design: fast 2.5D hybrid electrostatic + ABCD via solver |
| `engine/pcb_import` | Reads KiCad boards, and Gerber and drill files, and finds the impedance along a trace |
| `engine/board_power` | What a current does to a board: voltage drop, load of the vias and temperature. It makes the scene for `electrothermal_25d` from a board |
| `engine/pcb_stackup` | The layers of a board, with presets and, with `ui`, a table editor and diagram |
| `engine/design_preview` | The 3D drawing of a design that is being edited, for the pages of vias and lines: its model, and the widget with `ui` |
| `engine/ec_fdtd_scenarios` | The 3D EC-FDTD validation scenarios |
| `engine/board_scenarios` | The validation scenarios for lines in 2D and 3D, hatched planes, and vias and traces on boards, against 3D, someone else's solver and a measurement |
| `engine/test_catalog` | The list of all validation tests, and what runs them for `cargo test` or in the app, without a UI |
| `engine/bench_common` | Shared benchmark run history, tagging, baseline diffing, call trees, parallelism and churn helpers |
| `engine/app_assistant` | Lets the user's own AI model see the running app over MCP, guide them, and suggest values |
| `engine/bench_render` | Headless GPU/CPU frame-time benchmark runner for `visualiser_ui` render layers |
| `engine/bench_scenarios` | Scenario benchmark runner and history tracking (3D EC-FDTD, 2D electrostatic, vias and traces on boards, current and heat, and the job pool) |
| `engine/sim_report` | Report data (metrics, plots, radiation patterns) shared by scenarios and UI |
| `engine/visualiser_ui` | What the 3D pages share: layout, 3D scene, geometry inspector, mesher settings and shaders (`VisualiserUi`) |
| `engine/electrostatic_2d_ui` | What the 2D pages share: layout, viewport, inspector, mesher settings and form widgets (`Workbench2dUi`) |
| `engine/design_runs` | What the pages of a design with two solvers share: a quick one that follows the edits, and 3D runs (`Following`, `FdtdDriver`) |
| `engine/page_tests` | The Tests page: a summary that runs all validation tests, with the two pages below as its other parts |
| `engine/page_tests_2d` | Shows a 2D electrostatic validation scenario, with its fields and mesh |
| `engine/page_tests_3d` | Shows a 3D EC-FDTD validation scenario, with its plots, fields and mesh |
| `engine/page_line` | The Transmission Line page: one design, solved in 2D and in 3D, with the results of both beside each other |
| `engine/page_pcb` | The PCB Import page: the board in 2D and 3D, the impedance of its traces, and what a current does to it |
| `engine/page_via` | The Via page: one design, solved in 2.5D and in 3D, with the results of both beside each other |
| `engine/page_remote` | Workbench page (`RemoteViewer`) for live externally-driven simulations |
| `engine/workbench_app` | Desktop and browser app hosting the workbench pages |
| `engine/remote_workbench` | Native window host (`RemoteWindow`) for `page_remote`, used by the Python bindings |
| `engine/em_lab_py` | Python / NumPy bindings (the `em_lab` package) |
| `data/` | Boards, saved curves and measurements that the tests compare with: see `data/README.md` |
| `proofs/` | SymPy derivations of the update equations, and the cross-reference checks |
| `web_app/` | Vue home page of the website, and the VitePress docs (`web_app/docs/`), including the `em_lab` guide (`web_app/docs/python/`) |
| `pdfs/` | Reference papers and lecture notes |

A design crate with one solver holds the config, scene, results and, behind its `ui` feature, the workbench page. Lines
and vias have two solvers, so their config and their page are crates of their own.
`cargo doc --open` describes each crate in detail.

How these fit together, and where new code should go, is in `web_app/docs/guide/architecture.md`
(Architecture on the docs site). Read it before you add a crate or change what one depends on.

## Setup

| You need | For |
| --- | --- |
| Rust 1.95+ (edition 2024) and a GPU with Vulkan, DirectX 12, Metal or OpenGL | Everything |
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
cargo run --release -p workbench_app    # the workbench
cargo run -p remote_workbench           # the standalone remote workbench window demo

cargo test --release --features phased_array_3d/ui -p phased_array_3d    # one crate while iterating
cargo test --release --workspace --all-features --exclude em_lab_py                # everything but slow tests
cargo test --release --workspace --all-features --exclude em_lab_py -- --skip gpu_ # without a GPU
```

See `web_app/docs/guide/testing.md` (Testing on the docs site) for the full test matrix, `egui_kittest`
rules, slow tests (`#[ignore]`), scenario catalog conventions, and profiling slow tests. Give every Rust
test that needs a GPU a `gpu_` name prefix, and no other test.

To time scenarios and compare runs, use `cargo run -p bench_scenarios --release`; its guide is
`web_app/docs/guide/benchmark.md` (Benchmarking on the docs site). What makes our shaders fast is in
`web_app/docs/guide/fast_shaders.md`.

**Doc comments.** Link public items as `` [`Item`] ``, so that `rustdoc` notices when one is renamed or
removed, and use plain backticks for private ones. Clippy doesn't check these links, so run:

```bash
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
```

### Adding a new workbench page

A page is the front end of a design, in the same crate: the architecture guide says what a design is.
`phased_array_3d` is an example. A design with several solvers has a crate without a solver, such as `line_design` or
`via_design`, and a page for all of them has one too, such as `page_line` or `page_via`.

1. **Create `engine/<name>`**, with `default = []` and a `ui` feature that turns on the optional UI
   crates (`egui`, `egui-wgpu`, `visualiser_ui`):

   | File | Holds |
   | --- | --- |
   | `src/config.rs` | The config, with `validate()`, `build()` for the scene and `mesher()`. Label the ports, probes and sources. |
   | `src/runner.rs` | The run. It finds ports and probes by label, and can run to the end or step without blocking. `from_meshed` takes a scene that the caller may have changed. |
   | `src/results.rs` | The results and how they are calculated, without the GPU. Textbook formulas go in `rf_math`, with citations. |
   | `src/search.rs` | Optional: `rf_math::SearchDesign`, what a search can vary and read. |
   | `src/page.rs` | With `ui`: the editor, a `Driver` (`SimSource` + `WorkbenchPage`) and the `Page` (`VisualiserUi<Driver>`). |
   | `tests/` | Meshing on the CPU, and a run on the GPU. |

   If the 3D run's probes implement `ec_fdtd_3d::PulsedRun`, hold a
   `visualiser_ui::pulsed_driver::PulsedDriver` in the page: it steps the run, reads the probes back and
   keeps the results up to date. A 2D design needs no runner: `prepare_meshed` on its config returns an
   `electrostatic_2d::Solve2d`, to `run` or to `start` in the background.
2. **Register the page** in the workspace's `Cargo.toml` (`members` and `default-members`), in
   `engine/workbench_app` (`Cargo.toml`, with `features = ["ui"]`, and `PageId` in `src/app.rs`) and on
   the website's home page (a card in `web_app/src/views/HomeView.vue`).

For what a page should do, follow `web_app/docs/guide/designing_a_page.md` (Designing a Page on the docs site), and for
how it looks `web_app/docs/guide/egui_style_guide.md` (egui Style Guide).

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

`import em_lab` loads a compiled extension, so build it into the venv first, and again after any change
to the Rust code it uses:

```bash
python -m maturin develop --manifest-path engine/em_lab_py/Cargo.toml            # debug
python -m maturin develop --release --manifest-path engine/em_lab_py/Cargo.toml  # for big grids
python -m maturin build --release --manifest-path engine/em_lab_py/Cargo.toml    # a wheel
python -m maturin develop --no-default-features --features extension-module --manifest-path engine/em_lab_py/Cargo.toml  # without em_lab.ui
```

**Wheels** use Python's stable ABI, so one per platform covers every CPython from 3.10 on. That rules out
PyO3 and NumPy features that need a newer Python. The minimum is set twice, by `requires-python` and by
the `abi3-py310` feature in `Cargo.toml`. A Linux wheel needs the same glibc or a newer one, so build
those to share in maturin's `manylinux` container. `python -m maturin sdist` packs the source.

`web_app/docs/python/index.md` (Python library on the docs site) lists the modules. `em_lab.ui` needs the
`ui` cargo feature, which is on by default.

Everything compiled lives in one extension, `em_lab._native`, with a submodule per Python module.
To add a class or function, register it in its Rust module's `register`, add it to the matching
`python/em_lab/_native/*.pyi` stub, and re-export it from the Python module.

The stubs are also the API reference: `web_app/scripts/gen_python_api.py` turns them into the docs
site's pages. This is our own small generator, not Sphinx or pdoc, so change the script to change how the
pages look, and never edit the pages in `web_app/docs/python/api/` by hand. Give anything that its name
doesn't explain a docstring in the stubs. `tests/test_docs.py` runs every snippet in the READMEs
and the guide (`web_app/docs/python/`), and compares what it prints with the comments that show its
output.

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

See `web_app/docs/guide/testing.md` for details on the Python test suite (including `test_docs.py` and
`EM_LAB_SKIP_WINDOW_TESTS`).

## Equations and proofs

`proofs/` derives the FDTD, EC-FDTD, CFS-CPML, dielectric loss and copper loss equations in SymPy, checks that their
discretisation residuals are zero, and generates `proofs/equations.tex`. Each equation has a
number, cited as `@equation(X.Y.Z)` in Rust and WGSL and as `\tag{X.Y.Z}` or `` `(X.Y.Z)` `` in
the docs.

```bash
python -m proofs.run_tests               # derivations and all cross-reference checks
python -m proofs.run_tests -n equations  # only the equation-number check
python -m proofs.print_equations         # regenerate proofs/equations.tex
python -m mypy                           # type-check proofs/ and the scripts in data/
```

To change an equation: edit the derivation in `proofs/`, regenerate `equations.tex`, update the
`@equation` comments in the kernels and the derivation pages in `web_app/docs/`, then run
`python -m proofs.run_tests`.

## Website and docs

`web_app/` builds one static site: the home page, which links to the rest, the browser workbench (`/app/`,
with a page such as Via at `/app/#/via`), the Rust API docs (`/rustdocs/`) and the VitePress docs (`/docs/`).
The workbench draws its own header and handles its own address (`engine/workbench_app/src/web.rs`). From
`web_app/`:

```bash
npm run dev          # all dev servers at once (see the dev:* scripts in package.json)
npm run build        # the full site into dist/; set VITE_BASE_URL=/<repo>/ for a subpath
npm run preview      # serve dist/ at http://localhost:4173
npm run type-check
npm run lint         # fixes what it can; lint:check only reports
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

## Design documents

How a larger piece of the code works, at the level of its parts and rules, is written up in
`web_app/docs/design/`: the solvers in `solver/`, what they are used for in `analysis/`, and the app beside them.
The code it describes carries an `@design(<page>)` or `@design(<page>#<section>)` comment, such as
`@design(solver/via_25d#loss-in-the-copper)` for that section of `web_app/docs/design/solver/via_25d.md`.
Read it before changing that code, and change it in the same commit when the behaviour it describes changes.
`python -m proofs.run_tests` checks that references, pages and sections match, also for links between docs.

## Validation

What the solvers are compared with, how close they are and what is missing is in `web_app/docs/validation/`. Add a
new scenario, test board or measured case to its page there. `python -m proofs.run_tests` checks that all are listed.

## To do

Work left for later is in `web_app/docs/todo/`, with one page for each area. Read
`web_app/docs/todo/index.md` before adding to it.

## Before a pull request

With the venv active, from the repository root:

```bash
cargo clippy --workspace --all-targets --all-features -- -D warnings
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

**On GitHub,** three workflows in `.github/workflows/` do this without a GPU, so the GPU and Python tests
only run on your machine (see `web_app/docs/guide/testing.md` for the full CI breakdown):

| Workflow | Runs | Does |
| --- | --- | --- |
| `linter.yml` | On every push | The linters, the proofs and the Rust tests that need no GPU |
| `github_pages.yml` | When `linter.yml` passes on `main` | Builds the website and deploys it to GitHub Pages |
| `native_app.yml` | When `linter.yml` passes on `main` | Builds the desktop app, as zips on the run's page |

The Rust version is pinned in all three.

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
