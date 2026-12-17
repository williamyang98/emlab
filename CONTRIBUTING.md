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
| `engine/rf_math` | Textbook line, via and antenna formulas, TDR, S-parameters, FFT, and the parametric search (`ParamSearch`) |
| `engine/ec_fdtd_3d` | The solver: `ContinuousScene` → `Mesher` → `DiscreteScene` → GPU `Simulation` |
| `engine/electrostatic_2d` | The 2D electrostatic solver, on the CPU, with a background worker for native and WASM |
| `engine/transmission_line_3d` | Design: traces and differential pairs, in 3D |
| `engine/via_3d` | Design: vias between microstrips, in 3D, with the TDR optimiser |
| `engine/phased_array_3d` | Design: 1D and 2D patch arrays, in 3D |
| `engine/transmission_line_2d` | Design: the cross-section of a trace or pair |
| `engine/via_top_2d` | Design: a via and its cage from the top |
| `engine/single_ended_via_side_2d` | Design: a single-ended via from the side |
| `engine/pcb_stackup` | The layers of a board, with presets and, with `ui`, a table editor and diagram |
| `engine/ec_fdtd_scenarios` | The validation scenarios and their tests |
| `engine/bench_scenarios` | Scenario benchmark runner and history tracking |
| `engine/sim_report` | Report data (metrics, plots, radiation patterns) shared by scenarios and UI |
| `engine/visualiser_ui` | What the 3D pages share: layout, 3D scene, geometry inspector, mesher settings and shaders (`VisualiserUi`) |
| `engine/electrostatic_2d_ui` | What the 2D pages share: layout, viewport, inspector, mesher settings and form widgets (`Workbench2dUi`) |
| `engine/search_ui` | The Parameter Search tab that the design pages share (`SearchPanel`) |
| `engine/page_tests` | Workbench page that runs the validation scenarios |
| `engine/page_remote` | Workbench page (`RemoteViewer`) for live externally-driven simulations |
| `engine/workbench_app` | Desktop and browser app hosting the workbench pages |
| `engine/remote_workbench` | Native window host (`RemoteWindow`) for `page_remote`, used by the Python bindings |
| `engine/em_lab_py` | Python / NumPy bindings (the `em_lab` package) |
| `engine/electrostatic_3d` | Placeholder for an electrostatic solver; only draft shaders so far |
| `proofs/` | SymPy derivations of the update equations, and the cross-reference checks |
| `web_app/` | Vue site with the browser workbench and the VitePress docs (`web_app/docs/`), including the `em_lab` guide (`web_app/docs/python/`) |
| `pdfs/` | Reference papers and lecture notes |

A design crate holds the config, scene, results and, behind its `ui` feature, the workbench page.
`cargo doc --open` describes each crate in detail.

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
cargo run --release -p workbench_app    # the workbench
cargo run -p remote_workbench           # the standalone remote workbench window demo

cargo test --release --features via_3d/ui -p via_3d  # one crate, with its page: use this while iterating
cargo test --release -p ec_fdtd_3d --test mesher     # one test file: <crate>/tests/<name>.rs
cargo test --release --workspace --all-features --exclude em_lab_py   # everything but the slow tests
cargo test --release --workspace --all-features --exclude em_lab_py --tests -- --ignored  # the slow ones
cargo test --release --workspace --all-features --exclude em_lab_py -- --skip gpu_  # without a GPU
```

Build tests with `--release`: they run much faster. While iterating, test only the crate you changed;
rebuilding the whole workspace takes longer than that crate's tests.

**GPU tests** have names that start with `gpu_`, so that `--skip gpu_` leaves them out on a machine without
a GPU. Give every Rust test that needs a GPU this prefix, and no other test. The catalog adds it to the
scenarios by itself.

**Slow tests** are marked `#[ignore = "slow: …"]` and run only when asked for. Run them before a pull
request that changes the solver, the mesher or a scenario. Mark a test that takes over a minute, and
keep a quick one beside it that covers the same code.

**A scenario runs once.** `ec_fdtd_scenarios/tests/catalog.rs` runs each one and checks what it declares.
Write another test only for what that cannot see, such as how several runs compare. When a new test
replaces old ones, delete them in the same commit: every scenario once ran three times, for 18 minutes,
because nothing fails when tests repeat each other.

**To find what is slow,** `cargo test` prints how long each test file took. For each test, start the
built test program that `cargo test` names after `Running`, from its crate's folder:

```bash
RUSTC_BOOTSTRAP=1 <program> -Z unstable-options --report-time --test-threads=1
```

To time the scenarios and compare runs, use `cargo run -p bench_scenarios --release`; its guide is
`web_app/docs/guide/benchmark.md` (Benchmarking on the docs site).

**Doc comments.** Link public items as `` [`Item`] ``, so that `rustdoc` notices when one is renamed or
removed, and use plain backticks for private ones. Clippy doesn't check these links, so run:

```bash
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
```

### Adding a new workbench page

A page is the front end of a design, in the same crate: the architecture guide says what a design is.
`via_3d`, `phased_array_3d` and `transmission_line_3d` are examples in 3D, `transmission_line_2d` in 2D.

1. **Create `engine/<name>`**, with `default = []` and a `ui` feature that turns on the optional UI
   crates (`egui`, `egui-wgpu`, `visualiser_ui`):

   | File | Holds |
   | --- | --- |
   | `src/config.rs` | The config, with `validate()`, `build()` for the scene and `mesher()`. Label the ports, probes and sources. |
   | `src/runner.rs` | The run. It finds ports and probes by label, and can run to the end or step without blocking. `from_meshed` takes a scene that the caller may have changed. |
   | `src/results.rs` | The results and how they are calculated, without the GPU. Textbook formulas go in `rf_math`, with citations. |
   | `src/search.rs` | Optional: `rf_math::SearchDesign`, what a search can vary and read. With `search_ui::SearchPage`, the page gets the whole search tab. |
   | `src/page.rs` | With `ui`: the editor, a `Driver` (`SimSource` + `WorkbenchPage`) and the `Page` (`VisualiserUi<Driver>`). |
   | `tests/` | Meshing on the CPU, and a run on the GPU. |

   If the 3D run's probes implement `ec_fdtd_3d::PulsedRun`, hold a
   `visualiser_ui::pulsed_driver::PulsedDriver` in the page: it steps the run, reads the probes back and
   keeps the results up to date. A 2D design needs no runner: `prepare_meshed` on its config returns an
   `electrostatic_2d::Solve2d`, to `run` or to `start` in the background.
2. **Register the page** in the workspace's `Cargo.toml` (`members` and `default-members`), in
   `engine/workbench_app` (`Cargo.toml`, with `features = ["ui"]`, and `PageId` in `src/app.rs`) and on
   the website (`web_app/src/workbenchPages.ts`, and a card in `web_app/src/views/HomeView.vue`).

For how pages look and behave, follow `web_app/docs/guide/egui_style_guide.md` (egui Style Guide on the
docs site).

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

`web_app/docs/python/index.md` (Python library on the docs site) lists the modules. `em_lab.via_2d` binds
both `via_top_2d` and `single_ended_via_side_2d`, and `em_lab.ui` needs the `ui` cargo feature, which
is on by default.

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

**On GitHub,** three workflows in `.github/workflows/` do this without a GPU, so the GPU and Python tests
only run on your machine:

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
