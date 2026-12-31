# Testing

How tests are organised across Rust, `egui_kittest`, Python, proofs, and the website; how to run fast subsets locally or inside an agent harness; what GitHub CI checks; and how to write new tests.

## Test matrix

| Test type | What it covers | GPU | Display | In CI? | Filter / control |
| --- | --- | --- | --- | --- | --- |
| Rust CPU | Unit, mesher, math, config, 2D solvers | No | No | Yes | Default |
| Rust UI (headless) | `egui_kittest` layout, input, state, labels | No | No | Yes | Default |
| Rust UI (GPU) | `egui_kittest` PNG snapshots & pixel/callback probes | Yes | No | No | `--skip gpu_` (`UPDATE_SNAPSHOTS=1`) |
| Rust UI (assistant) | The [assistant's tools](#testing-the-assistant) on the whole app | Yes | No | No | `-p workbench_app --test assistant` |
| Rust GPU (quick) | Shaders, FDTD pipelines, scenario catalog | Yes | No | No | `--skip gpu_` |
| Rust GPU (slow) | Long accuracy/convergence runs (>1 min) | Yes | No | No | `#[ignore]`; run with `-- --ignored` |
| Python (`em_lab_py`) | Bindings, `rf_math`, designs, `test_docs.py` | Mostly | `test_window.py` only | No (`mypy` only) | `EM_LAB_SKIP_WINDOW_TESTS=1` |
| Proofs (`proofs/`) | SymPy derivations, `@equation`, `@pitfall` & `@design` refs | No | No | Yes | `python -m proofs.run_tests -n <name>` |
| Web / Docs (`web_app/`) | ESLint, `vue-tsc`, pydocs, VitePress link check | No | No | Yes | `npm --prefix web_app run <script>` |

What the solvers are compared with, how close they are and what is still missing is in [Validation](../validation/).

Two axes separate almost every test:

- **Headless vs windowed.** Every Rust test — including `egui_kittest` UI and GPU rendering tests — runs headlessly with no OS window. Only `engine/em_lab_py/tests/test_window.py` opens a native window.
- **CPU-only vs GPU.** Every Rust test that touches a GPU has a name starting with `gpu_`. Passing `-- --skip gpu_` runs only CPU and headless UI tests.

## Running tests locally

Build Rust tests with `--release`: FDTD and 2D solver runs are much faster in release mode.

### Fast iteration (inner loop)

Target the crate and test file you changed rather than rebuilding the whole workspace:

```bash
# One crate, with its UI page enabled
cargo test --release --features phased_array_3d/ui -p phased_array_3d

# One integration test file: <crate>/tests/<name>.rs
cargo test --release -p ec_fdtd_3d --test mesher

# Skip GPU tests while iterating on pure CPU or headless UI logic
cargo test --release -p via_design --features ui --test via_preview_ui -- --skip gpu_

# One specific test by substring
cargo test --release -p page_via --test page gpu_the_preset_picker

# Fast cross-reference checks without re-running SymPy derivations
python -m proofs.run_tests -n pitfalls equations doc_paths validation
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

- **`gpu_` prefix.** Give every Rust test that needs a GPU a name starting with `gpu_`, and no other test. `test_catalog/tests/catalog.rs` adds the prefix to scenarios automatically.
- **Slow tests.** Mark tests that take over a minute with `#[ignore = "slow: …"]`, and keep a quick test beside them that covers the same code.
- **A scenario runs once.** `test_catalog/tests/catalog.rs` runs every scenario on [the list](#the-list-of-validation-tests) and checks what it declares. Add it to its page in [Validation](../validation/), too. Write a separate test only for something the catalog cannot check (such as comparing several runs). When a new test replaces old ones, delete the old ones in the same commit.

### Saved results of traces on boards

`engine/pcb_impedance/tests/saved_results.rs` compares ten traces on boards with results that are saved as text, to 8 digits. It says that something changed, and not whether it is right. The first line that differs is the first thing on the way of the signal that did. If a change is meant to be, save the new results in the same commit, and say what changed and why. The elements and patterns of whole boards, and the routes and structures of some traces, are saved in the same way, in `engine/pcb_features/tests`:

```bash
SAVE_RESULTS=1 cargo test --release -p pcb_impedance --test saved_results
```

`engine/pcb_features/tests/elements.rs` does the same for the pieces that whole boards are made of. `route.rs` has what the signal meets on its way. If several tests fail, look at the elements first, then at the route, and then at `structures.rs`, which has what each part of a trace was made from. Each is found from the one before.

`engine/pcb_impedance/tests/ignored.rs` checks what is ignored: the score of each piece of copper against solving without it, and that three traces of a real board stay within the tolerance.

### The list of validation tests

`engine/test_catalog` has one list of all validation tests: the 3D scenarios, the 2D ones, the vias, traces on boards and lines in several solvers (`engine/board_scenarios`), and what checks the job pool. `cargo test`, `bench_scenarios` and the [Tests page](#the-tests-page) take the tests from it, so none is defined twice. It doesn't depend on any UI:

- `TestId` says what a test is: its slug, title, solver and category, how long it takes (`Tier`), what it is compared with (`ComparedWith`), and whether it needs a GPU or files from the repository.
- `TestId::run` runs one and waits for it. `TestId::start` returns a `RunningTest` to `poll` each frame, which never waits, as nothing can wait in the browser. Dropping it stops the test.
- `TestRunner` runs several, one at a time. It keeps each `TestResult` (the report, times, steps, cells and memory), but drops the fields and frees the memory of a test before it builds the next one.

```bash
# All of them, or those whose name has this in it
cargo test --release -p test_catalog --test catalog
cargo test --release -p test_catalog --test catalog lumped/

# Only those that don't need a GPU
cargo test --release -p test_catalog --test catalog -- --skip gpu_
```

Most vias in 3D take 7 to 60 seconds. Those only run with `--ignored`, and the page has a checkbox for them.

The meshes of the terminated line and the two finest coaxial vias are on the list, but this test leaves them out: `ec_fdtd_scenarios/tests/mesh_convergence.rs` and `coax_via.rs` run them, to compare them with each other.

### The Tests page

The `Tests` page of the workbench (`engine/page_tests`) runs the same list, on the desktop and in the browser. Use it to see whether everything works on a computer, or to look at a test that fails:

- **`Summary`** has every test in a table: its result, how many checks passed, what it is compared with, how long it took, how busy the GPU was or how many workers there were, and its memory. `Run all` leaves out those that take over 20 seconds, such as most vias in 3D, unless `Long tests` is on. Search or filter first to run only some. The copy button copies the table as Markdown, with the name of the GPU.
- **`3D FDTD` and `2D`** show one test with its plots, and their workbenches show its fields and mesh. `Show fields` in the summary opens a test there. A result counts in the summary and on these pages. Vias and traces on boards have no page of their own: the details in the summary show their curves.

The tests go on while another page shows. Those with a real board read it from the repository, so they can't run in the browser. The time of a test depends little on that of a frame, as a frame has as many steps as the GPU can do meanwhile. Use [`bench_scenarios`](./benchmark) to compare times.

What the table shows, its filters and the copied text are in `page_tests/src/rows.rs`, which draws nothing.

### `egui_kittest` UI tests

There are three forms of `egui_kittest` tests in this repository (see [PIT-013](../pitfalls/PIT-013)):

1. **Headless UI tests (no GPU, run on CI).** Use this by default for widget state, layout, accessibility queries, button clicks, dragging, camera orbiting, and labels. Build `Harness::builder()` *without* `.wgpu_setup(...)` or `.renderer(...)` and do not call `render()` or `snapshot()`.
2. **Golden-image snapshot tests (`gpu_*`, local GPU only).** Use when checking overall visual styling or theme regressions (for example `engine/visualiser_ui/tests/style.rs` and `profiler_panel.rs`). Pass `.wgpu_setup(visualiser_ui::kittest::gpu_setup())` and call `harness.snapshot("<name>")`. Review visual diffs before accepting with:

   ```bash
   UPDATE_SNAPSHOTS=1 cargo test -p visualiser_ui --test style
   ```

3. **GPU pixel-probe & paint-callback tests (`gpu_*`, local GPU only).** Use when testing custom `egui_wgpu::Callback` shaders or render caching (for example `engine/via_design/tests/via_preview_ui.rs` and `gpu_the_preset_picker_draws_every_preset_and_applies_the_one_clicked` in `engine/page_via/tests/page.rs`). Use `visualiser_ui::kittest::shared_render_state()` and pass `.renderer(WgpuTestRenderer::from_render_state(rs.clone()))` so the test can install callbacks and inspect `render_count` or rendered pixels via `h.render().unwrap()`.

For any GPU `egui_kittest` test, enable `visualiser_ui = { path = "../visualiser_ui", features = ["tests"] }` in `[dev-dependencies]` and use `engine/visualiser_ui/src/kittest.rs` (`gpu_setup()`, `shared_render_state()`, or `render_to_png()` for ad-hoc visual inspection):

- Never hardcode `wgpu::Backends::VULKAN` — `gpu_setup()` and `shared_render_state()` rank adapters across all native backends (excluding `BROWSER_WEBGPU`), preferring discrete/integrated GPUs over software adapters.
- `shared_render_state()` shares one `(Instance, Adapter, Device, Queue)` via `OnceLock` across parallel tests in a binary (creating a fresh `RenderState` per test) to avoid `Device(Lost)` on Vulkan.

### Testing the assistant

The [assistant](../design/assistant) lets the user's AI model see the app and suggest values, over MCP. Two questions need two kinds
of tests:

- **Do the tools do what they say?** Tests without a model answer that. They give the same answer each time.
- **Can a model help somebody with them?** Only [a trial with a model](#trials-with-a-model) shows what is missing or misunderstood.
  Its answers differ each time, so it is no test that can fail, and never runs by itself.

#### Without a model

```bash
# The outline, guides, proposals and the MCP messages. No GPU, so also on CI
cargo test --release -p app_assistant

# The tools on the real app, offscreen
cargo test --release -p workbench_app --test assistant
```

| To check | Write the test in | How |
| --- | --- | --- |
| What a step or a proposal does next | `app_assistant/src/guide.rs`, `proposal.rs` | A made-up page, as a list of items. Time is a number that the test counts up |
| What a layout looks like as text | `app_assistant/src/outline.rs` | A small layout in `egui_kittest`, and its text |
| What the server says to an AI program | `app_assistant/src/mcp.rs` | Lines of JSON in and out, with an app that is a fake |
| A tool on a page | `workbench_app/tests/assistant.rs` | `App::call` calls it on a thread, as it waits for frames that the test draws. `App::call_while` also does what the user does meanwhile, such as a click on Apply |
| That a new page works with it | Nothing to write | `gpu_every_page_has_names` opens every tab of every page |

- **Check what the user has, not only the answer.** After Undo, all settings have to be as before. The answer can say so and be wrong.
- **Check what must not happen too**: that a solver isn't started, and that the card isn't in what the model sees.

#### Trials with a model

A strong model runs the trial and changes the code. A small and cheap one plays the assistant, as it stumbles over what a strong
one works out by itself, and is closer to a local model. It only gets the app, not the code. This works for a person with an AI
program too.

1. **Start apps without a window**, one for each task. They run until the first of the files is deleted. The build replaces
   `target/release/workbench_app`, so copy it if you want to go on building:

   ```bash
   ASSISTANT_FILES="<folder>/a.json;<folder>/b.json" \
     cargo test --release -p workbench_app --test assistant -- --ignored gpu_serve --nocapture
   ```

2. **Let the small model use one.** An AI program can start `workbench_app mcp` with `IMPEDANCE_LAB_ASSISTANT=<folder>/a.json`. A
   subagent often can't add an MCP server, but can run commands:

   ```bash
   python engine/workbench_app/tests/assistant_trial.py <folder>/a.json intro
   python engine/workbench_app/tests/assistant_trial.py <folder>/a.json look '{"about": "Z0"}'
   ```

   `WORKBENCH_APP` names the copy of the program from the first step.

3. **The script is also the user.** It presses Apply, and does the steps of a guide while the tool waits. `a.json.plan` has a line
   for each proposal if they should do something else, such as `Dismiss`, or `tick, Apply` to let the model go on without asking.
   To step in by hand:

   ```bash
   python engine/workbench_app/tests/assistant_trial.py <folder>/a.json user "click Stop"
   ```

   It says so if there is no control with that name.

4. **Read `a.json.log`, not only the report.** It has each call with its answer, and what the user did. Models often don't notice
   what went wrong, or name another reason for it.
5. **Write down each task in a row**, so that the same trouble shows in several of them:

   | Task | What the model did | What the user got | Why | Fix |
   | --- | --- | --- | --- | --- |
   | In the words of the user | Its calls, in short: `look`, then `propose` with 2 changes | The result with its numbers, and if it is right | What the model didn't know, or took for something else | The test and the change, or "None" |

6. **Turn what went wrong into a test without a model**, then fix it, and give the same task to a new subagent that knows nothing of
   the first try.

What to tell the small model:

> You are the assistant that a user has connected to the desktop app Impedance Lab. Use only these commands: *the ones above, and*
> `tell "<text>"`, *which is all that the user sees of you*. Don't read any files of the project. The user writes: "*the task*". Do
> that, and tell the user the result. Then report to me in a table, with a row for each call: what you wanted to know or do, the call,
> what it answered in a few words, and what was confusing or in your way. Below that, the result with its numbers.

- **Write the task as a user would**, who doesn't know the names of the controls: "I need 100 ohm between two ground planes". Not
  "set `Zdiff target`".
- **Know the right answer before**, or work it out in the log. A report can sound right with numbers of an older design.
- **Vary the user**: one who dismisses, presses Stop, opens another page, or asks for what the app can't do.
- **Three or four tasks at once** are enough to see what comes up again. What only one model says once may be chance.
- **Let the small model have no more than the app.** With the code at hand, it finds its way around what the tools don't say.

[The design page](../design/assistant#testing-with-agents) has a few such rows as examples. Replace one there if a new trial shows more,
and leave the rest to the commit that fixes it.

### Standalone GPU tests

Non-UI Rust GPU tests should use `gpu_common::tests::get_test_context()` (or `get_test_harness()`), which shares a single test adapter and device across the binary, honours `WGPU_BACKEND`, and falls back across all backends.

Note that `test_catalog/tests/catalog.rs` defaults to one thread because older Vulkan validation layers can race on multi-threaded debug runs ([PIT-009](../pitfalls/PIT-009)).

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
| Cross-references | `@equation`, `@pitfall`, `@design`, doc file paths, and that [Validation](../validation/) lists every scenario and case | `python -m proofs.run_tests -n equations pitfalls designs doc_paths validation` |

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
