# Benchmarking

Two release-mode benchmark harnesses track solver and renderer performance over time, sharing
history, tagging, baseline diffing, call-tree, parallelism and memory-tracking plumbing via `bench_common`
(`engine/bench_common`):

- **`bench_scenarios`** (`engine/bench_scenarios`) runs the 3D EC-FDTD (`ec_fdtd_scenarios`),
  2D electrostatic (`electrostatic_2d_scenarios`) and current and heat (`electrothermal_25d_scenarios`) validation scenarios, checks that each still passes,
  and reports wall/GPU/CPU time and memory. It also runs what the app hands to its
  [job pool](../design/web_workers), such as the impedance of a trace on a board, and reports
  [how well that uses the threads](#parallelism). All of them are on
  [the list of validation tests](./testing#the-list-of-validation-tests).
- **`bench_render`** (`engine/bench_render`) benchmarks headless 3D `visualiser_ui` render layers
  (`CsgGeomLayer` and `YeeGridLayer`) with wall and GPU frame times.

Both write a Markdown summary meant to be read by people and by agents, a JSON file for scripts,
and (for `bench_scenarios`) a Chrome trace per scenario, if asked for, for
[Perfetto](https://ui.perfetto.dev). Every run is kept and indexed, so later runs can be compared
against it.

Always build with `--release`: debug timings say little about release performance.

```sh
cargo run -p bench_scenarios --release                           # every scenario, once
cargo run -p bench_scenarios --release -- --solver 3d            # every 3D scenario
cargo run -p bench_scenarios --release -- --solver 2d            # every 2D electrostatic scenario (CPU-only)
cargo run -p bench_scenarios --release -- --solver 25d           # vias and traces on boards in 2.5D
cargo run -p bench_scenarios --release -- --solver power         # current and heat in copper (CPU-only)
cargo run -p bench_scenarios --release -- --solver pool          # what runs on the job pool (CPU-only)
cargo run -p bench_scenarios --release -- -s antenna/patch_10ghz
cargo run -p bench_render --release                              # all 3D render layer cases
cargo run -p bench_scenarios --release -- --help
```

## Two ways to use it

**Suite mode** (no selection, or a few namespaces) runs each scenario once, exactly as its
validation test does, as a regression and timing sweep. All of them take about 14 minutes
on an RTX 5060 Ti, mostly for vias in 3D. Use it to check nothing broke or slowed down, and to find where to look next.

**Focus mode** (exactly one scenario, or only some that don't need the GPU) is the optimisation loop: one untimed warm-up run, then
three timed repetitions, reported as their median with the spread. Make a change, run it again,
read the comparison, repeat. `--reps` and `--warmup` change the counts.

Pass/fail is checked on every repetition, so a change that is faster but breaks the physics shows
as `FAIL`, not as a win. The process exits non-zero if any scenario fails.

## Choosing scenarios

Every scenario has a slug, `<namespace>/<case>`, such as `microstrip/fr4_50ohm`.

| flag | selects |
|---|---|
| none | every scenario (`--solver all` is the default) |
| `--solver 3d` | every 3D scenario |
| `--solver 2d` | every 2D electrostatic scenario (CPU-only; never initialises a GPU) |
| `--solver 25d` | every via and trace on a board in 2.5D (some are compared with a 3D simulation, which needs a GPU) |
| `--solver power` | every scenario of current and heat in copper (CPU-only) |
| `--solver pool` | every scenario of the job pool (CPU-only) |
| `-n microstrip coax_via` | every scenario in those namespaces |
| `-s microstrip/fr4_50ohm` | that scenario |
| `-s coax_via/cells_*` | every slug starting with `coax_via/cells_` |
| `--max-tier quick` | only those that take about a second; `standard` leaves out only the slowest, such as most vias in 3D |
| `--list` | prints every scenario, its label, its tier and its stop rule, and exits |

For 2D electrostatic scenarios (`--solver 2d`), the summary prints a dedicated 2D table with
`DOFs`, `mesh`, `solve`, `total`, `CPU peak`, and `vs baseline`, plus the CPU call tree and memory
breakdown per scenario. Because 2D runs are CPU-only, they work on headless machines without a GPU.

Each scenario runs until its **stop rule** says stop, the same rule its validation test uses: the
pulse-driven lines and antennas run until their energy has decayed (in simulated time, so the same
on any mesh), the rest run their recommended steps. The rules live with the scenarios in
`ec_fdtd_scenarios` (`ScenarioFamily::stop_rule`), and `RunToStop` applies them for the tests, the bench and the
workbench. So a scenario ends at the same step in all three, however many steps the workbench does per frame.
A change that alters how quickly a run decays changes its step count, so comparisons are made per
step. `--steps N` instead runs exactly `N` steps everywhere, for identical work between runs (the
pass/fail result may then mean little).

A scenario of the job pool runs as its page does, without the user interface. It also runs on one thread, to
compare, and passes if both give the same result:

| scenario | what it solves |
|---|---|
| `pool_trace/two_layer_pair` | a pair with one via, on a small board with 2 layers |
| `pool_trace/olimex_usb_pair` | the USB pair of the Olimex ESP32-PoE, a dense board with 4 layers |
| `pool_via/four_layer` | the first design of the Via page |

### Hatched planes

Two scenarios are for the speed of the [planar solver](../design/solver/planar_mom), and solve nothing else. Both need no GPU:

| scenario | what it solves |
|---|---|
| `line_hatched/thin_pair_guards` | a pair with guards on 50 µm of polyimide, the slowest line that we know. It is large enough to be [cut into several jobs](../design/solver/planar_mom#on-several-workers) |
| `line_hatched/presets` | ten lines, most of which take a few milliseconds |

```sh
cargo run -p bench_scenarios --release -- -s line_hatched/thin_pair_guards line_hatched/presets
```

They pass if the capacitance, the inductance and the loss of the copper are within 0.1 % of the same solver with a
residual of 1e-8. So a change that only stops earlier fails. If a change moves the converged result itself, such as
other cells, the numbers in `board_scenarios/src/hatched_converged.rs` need to be found again.

## What a run writes

```text
target/bench/                          or $BENCH_DIR, or --dir
├── runs.jsonl                         the index: one line per run, oldest first
├── tags.json                          names for runs: {"before-fusion": "<run id>"}
└── 2026-12-12T14-34-05Z_42043e8/      one folder per run, named by its id
    ├── summary.md                     the digest, also printed to stdout
    ├── results.json                   everything in the digest, and more, as JSON
    └── antenna__patch_10ghz.trace.json   with --trace, and always for the job pool
```

A **run id** is the UTC start time and the commit, with `-dirty` if the working tree had
uncommitted changes. Benchmarking uncommitted code is the normal case while optimising, so a dirty
run also records a fingerprint of its changes (a hash of `git diff HEAD` and the untracked file
names): two runs on one commit with different edits show different fingerprints.

`-m "fused current kernels"` attaches a description, shown in the summary and in `runs`.
`--format json` prints the JSON instead of the digest, `--format none` prints nothing, and
`--brief` leaves out each scenario's detailed profile.

`target/` is deleted by `cargo clean`. To keep runs elsewhere, set `BENCH_DIR` or pass `--dir`.
Don't commit runs to the repository: they depend on the machine, and traces are large (about
16 MB for the patch antenna).

## Reading the summary

### Header

The run id and description, the build, the GPU and driver, the commit and any uncommitted-changes
fingerprint, the repetitions and whether GPU timestamps were available. Then which runs the
baseline came from (see [Comparing runs](#comparing-runs)).

### The table

| column | meaning |
|---|---|
| result | `PASS`, `FAIL` (a metric failed, or the energy never decayed) or `ERROR` (the build or run panicked) |
| steps | steps run by the median repetition |
| run (median) | wall time of the median repetition, excluding the build |
| µs/step | run time per step: the number to compare between runs |
| Mcell/s | million cell updates per second |
| GPU busy | share of the run the GPU was executing this run's submissions |
| GPU mem | GPU buffer and texture memory held at the end of the run, and the peak if that is over 5 % more |
| CPU peak | highest CPU heap usage during the build or the run |
| bottleneck | what limits the run (below) |
| vs baseline | change in µs per step against the baseline |

Every share is of the scenario's run time. A share that changes is reported in percentage points
(`+1.2 pt`: from 19.9% to 21.1%); a time or a count in percent (`-30.0%`).

### Bottlenecks

The GPU's time in a run is split into: time inside timed passes; time between passes inside a
command buffer; and idle time between submissions, which the profiler blames on one of three
causes. The bottleneck is **GPU-bound** if timed passes fill at least 85% of the run, otherwise
the biggest loss:

| bottleneck | the GPU was | so look at |
|---|---|---|
| GPU | running passes most of the time | the kernels themselves, see [Fast Shaders](./fast_shaders) |
| pass gaps | busy, but between passes (barriers and dispatch overhead) | fewer or fused passes |
| sync stalls | idle while a CPU thread waited for it | queueing the next work before waiting (the summary names the wait and its call path) |
| submit | idle with nothing queued and nothing waiting | CPU-side cost of feeding it, often `queue.submit` (see the CPU call tree) |
| queued | idle with work already queued | untimed work (such as uploads) or launch latency |

### Noise and `~`

A change marked `~` is inside the run-to-run noise and is probably not real. The noise is the
spread of the repetitions (at least 3%), or 25% when either side is a single run: single runs of
short, submit-bound scenarios vary by up to that much with the same code. Use focus mode, which
repeats, for any comparison that matters.

### Each scenario's profile

Unless `--brief`, each scenario gets a section:

- **Bottleneck**, as a sentence.
- **Memory**: the most CPU memory at once while building and while running (with the profiler's
  own peak broken out separately), what is held at the end of the run on the CPU and the GPU (plus
  the GPU peak when over 5 % higher, and GPU bytes per cell). A via or a trace on a board frees its 3D
  simulation before the end, so only the peak has that, and `--no-profile` leaves it out. Then there
  is cumulative CPU allocation churn (bytes and allocations per step, excluding profiler overhead).
  CPU memory held before the build doesn't count. In focus mode (multiple repetitions), cross-repetition memory retention ≥ 64 KiB is
  flagged as a warning. `--no-profile` leaves out the profiler's own records. Each scenario also
  prints tables of the **largest memory holders** at the end of the run (with per-holder baseline
  diffs), the **CPU build peak scopes**, and the **CPU run churn scopes**. `--memory-lines`
  additionally lists the source lines that hold CPU memory: build with `--profile profiling`
  instead of `--release` for that, as a release build has no line numbers. `--profile-build` also
  records a CPU call tree (and build trace with `--trace`) for the build phase.
- **run**: steps, simulated time, the repetitions' spread, µs per step and the build time.
- **metrics**: the scenario's validation checks, measured against expected.
- **GPU**: busy time split into timed passes and gaps between them, and each idle cause's share,
  gap count and longest gap; then the longest sync stalls, each with the thread, what it waited in
  and the scopes it was inside.
- **CPU** threads: time in scopes, blocked and awaiting the GPU.
- **submissions**: count per 1000 steps, and the median submit call, queue wait, GPU time and
  completion latency.
- **Compared with**: the baseline run, then a table of baseline / now / change for µs per step,
  steps, memory, GPU busy, each part of the GPU's time and submissions per 1000 steps.
- **GPU passes**: every pass with its count per step, mean and p95 time, share of all pass time
  and change in mean since the baseline.
- **CPU call tree**: each thread's profile scopes nested as they ran, with share of the run, total
  time, self time (total minus the scopes inside it) and call count. Paths under 1% of the run are
  folded into `(n other scopes)`. Read it top-down: a scope with a large *self* time is where the
  CPU time actually goes.

```text
main
[100.0% |    1.79 s |    2.4 ms |      1] run_scenario_until_decayed
[ 77.7% |    1.39 s |   52.4 µs |    152]   Simulation::flush
[ 77.7% |    1.39 s |    8.8 ms |    152]     GpuStream::flush
[ 77.2% |    1.38 s |    1.38 s |    152]       queue.submit
[ 19.4% |  347.8 ms |  347.8 ms |     54]   energy decay check
```

Here, for `microstrip/fr4_50ohm`, `queue.submit` itself spends 77% of the run: the scenario is
submit-bound. The `energy decay check` is time spent awaiting the decay readback.

The profiler's background collector shows up as the `profiler collector` thread; its cost is real
but small.

## Parallelism

A call tree says what the CPU time went to. It adds up each thread, so it can't say *when* things ran: whether the
threads worked at the same time, or waited for each other. For a scenario of the job pool, the summary has a
**Parallelism** section for that. It is calculated from when each job began and ended.

### The verdict

The **bottleneck** of such a scenario is the first of these that fits:

| in the table | it means | so look at |
|---|---|---|
| long jobs | one job, or a few that wait for each other, take at least 70% of the run. More threads can't help | the jobs that it names: split them, make them faster, or let them start earlier |
| work | the workers are busy at least 85% of the time | the call tree: less or faster work is what's left |
| no jobs | the workers are idle, mostly as no job was there | the thread that hands them out: what it does could be a job |
| jobs wait | mostly as the next jobs need the results of the ones that run | which results they really need |
| last jobs | mostly as only the last few jobs still run | the order: long jobs first. Or split them |

For example, `pool_trace/two_layer_pair` once had this one:

> one long job: "solve a via" takes 99% of the run, so more workers can't make it faster; split that job or make it
> faster

### What the section has

- **Speedup** over the same work on one thread. It can't be more than the number of cores by much, as two threads
  of one core share it.
- **How much longer the same steps take while others run.** Threads share the memory, the cache and the cores, so
  each of them is slower than alone. This is lost time that no timeline shows, as every worker looks busy. A table
  at the end has it for the largest steps, per call.
- **What the workers did with their time**: busy, or idle for one of the three reasons above.
- **No name for much of a job**: that much time of a kind of job is in none of its steps. In the timeline this looks
  like a gap, although the worker is busy. It is listed from 20% of the job's time on. Put a
  `gpu_common::profile_scope!("name")` in the functions that it calls.
- **Workers busy**: for how long how many of them ran at once.
- **Where the most time of workers is lost**: when, for which reason, and what ran meanwhile.
- **Kinds of jobs**, and **the last jobs to end** with their longest steps. These hold up the end of the run.

The call tree of such a scenario has all workers together, with shares of all of their work.

### Looking at a part of the run

The summary leaves out most of what was recorded. `timeline` shows what every thread did between two times, in
milliseconds since the start of the run. It reads the trace of the newest run and runs nothing:

```sh
cargo run -p bench_scenarios --release -- timeline pool_trace/two_layer_pair --from 0 --to 160
cargo run -p bench_scenarios --release -- timeline pool_trace/two_layer_pair --run before-fix   # all of it
cargo run -p bench_scenarios --release -- timeline mine.trace.json                             # a file
```

It has a row for each thread, then its jobs in that window with their longest steps:

```text
0.0–160.0 ms of 179.2 ms, 2.00 ms for each column, `.` is idle
  a = solve a pad, branch or gap (769.5 ms)
  b = solve a cut (634.2 ms)
  c = solve a cut of a via (175.3 ms)

job_pool_2  .bbbbbbbbbbbbbbbbbbbbbbbaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa...
job_pool_5  .ccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
job_pool_15 ..cccccccccbbbbbbbbbbbbbbbbbbbbbbb..............................................

job_pool_5
       3.0 – 168.6    solve a cut of a via (165.7 ms)
                         81.2 ms sp_cholesky_numeric
                         27.1 ms sp_cholesky_symbolic
```

A trace that Python has written with `recording.profile.write_chrome_trace("mine.trace.json")` works as well.

::: tip What this can't show
It is about the threads of the desktop app. The browser has at most four workers, which start more slowly and get
their data as copies. Watch those in the **Profiler** and its **Workers** tab, see
[Profiling the jobs](../design/web_workers#profiling-the-jobs).
:::

## Comparing runs

By default each run compares against `--baseline last`: for every scenario it runs, the newest
earlier run that is **compatible** and **passed** that scenario. Compatible means the same results
schema, build (release or debug), GPU, driver, `--steps` override, profiling setting and
`--memory-lines` setting. A run in
debug, without profiling or with a step override is therefore never picked as `last` for a normal
run, and a failed run never becomes a baseline. The summary lists which runs the scenarios came
from, and each scenario's section names its own.

`--baseline` can also name one run, used for every scenario:

| `--baseline` | means |
|---|---|
| `last` | the default, above |
| `before-fusion` | a tag |
| `2026-12-12T14-34-05Z_42043e8` | a run id, or any prefix of one that matches a single run |
| `path/to/results.json` | a results file, even one from another machine or folder |

A named run is used even if it is not compatible; the summary then warns which settings differ.
`--no-baseline` turns comparison off.

### Comparing two saved runs

`diff` compares two runs you already have, without running anything or touching the GPU. It
prints the summary of the second run against the first, in about a second:

```sh
cargo run -p bench_scenarios --release -- diff before-fusion 2026-12-12T14-34
cargo run -p bench_scenarios --release -- diff before-fusion after-fusion -n microstrip --brief
cargo run -p bench_scenarios --release -- diff old/results.json new/results.json --format json
```

Each side is a tag, a run id or a unique prefix of one, or a `results.json` path. `-n` and `-s`
limit the summary to some scenarios, as for a run. Unlike `--baseline last`, every scenario is
compared with the first run's, even where it failed there. The same rules apply: a run in another
schema is refused, and the summary warns if the two differ in build, GPU, driver, `--steps` or
profiling. `--format json` prints the second run's results with the first run's matching scenario
under each one's `"baseline"`. Nothing is written or added to the index.

### Tags

Tags name runs you want to keep comparing against, such as the state before an optimisation:

```sh
cargo run -p bench_scenarios --release -- -s antenna/patch_10ghz -m "before fusion" --tag before-fusion
cargo run -p bench_scenarios --release -- tag main 2026-12-12T14-34   # tag an earlier run
cargo run -p bench_scenarios --release -- tag main --remove
```

Tagging a run with a name that is already in use moves the name. Tagged runs are never pruned.

### Listing and pruning runs

```sh
cargo run -p bench_scenarios --release -- runs              # the 20 newest runs
cargo run -p bench_scenarios --release -- prune --keep 20 --dry-run
cargo run -p bench_scenarios --release -- prune --keep 20
cargo run -p bench_scenarios --release -- prune --keep 5 --traces-only
```

`prune` deletes the folders of all but the newest `--keep` runs, sparing tagged runs, and removes
them from the index; `--traces-only` deletes just their traces. `--dry-run` lists what would go.

### The results schema

Every `results.json` records the version of its format (`"schema"`). Adding a field keeps the
version; removing a field or changing what one means bumps it (`report::SCHEMA` in
`bench_scenarios`). Results with a different schema are never used as a baseline: `last` skips
them, and naming one is refused with an error that gives both versions. When you bump the schema,
note what changed in the comment on `SCHEMA`.

## Traces

`--trace` writes the median repetition of each scenario as Chrome Trace Event JSON. Open it at
[ui.perfetto.dev](https://ui.perfetto.dev) (or `chrome://tracing`). It has:

- a **CPU** process with a thread per lane, holding its profile scopes and its waits for the GPU;
- a **Sessions** row with the run;
- a **Memory** process with counter tracks for live CPU MB and live GPU MB sampled during the run;
- a **GPU** process per device with, per stream, a thread of submissions and a thread of passes,
  and an **idle gaps** thread naming each gap's cause, the waiting thread and its call path.

Times are microseconds from the start of the run, with GPU times placed on the CPU clock.

Perfetto's `trace_processor` can query a trace with SQL, which is the quickest way to dig into one
without loading 100,000 events into a context window:

```sql
-- GPU passes by total time
SELECT name, COUNT(*) AS calls, SUM(dur) / 1e6 AS total_ms, AVG(dur) / 1e3 AS mean_us
FROM slice WHERE category = 'pass' GROUP BY name ORDER BY total_ms DESC;

-- The ten longest idle gaps and what they were blamed on
SELECT ts / 1e3 AS at_us, dur / 1e3 AS gap_us, name,
       EXTRACT_ARG(arg_set_id, 'args.waited_in') AS waited_in,
       EXTRACT_ARG(arg_set_id, 'args.call_path') AS call_path
FROM slice WHERE category = 'idle' ORDER BY dur DESC LIMIT 10;
```

The profiler can also produce a trace from code: `gpu_common::profiler::chrome_trace(&batch)` in
Rust, or `em_lab.profiler.record` in Python:

```python
with profiler.record("my run") as recording:
    with profiler.scope("my python code"):
        ...
print(recording.profile)
recording.profile.write_chrome_trace("trace.json")
```

## A worked loop

An agent or a person optimising the patch antenna:

1. `cargo run -p bench_scenarios --release -- -s antenna/patch_10ghz -m "baseline" --tag patch-start`
2. Read the bottleneck: *pass-gap-bound, 33% of the run between passes*. The passes table shows which
   passes run in every step.
3. Change the code: for example, fuse passes to cut the gaps between them.
4. `cargo run -p bench_scenarios --release -- -s antenna/patch_10ghz -m "fused probes and sources"`
5. Read the comparison: µs per step, between passes, and each pass's mean. A `~` change is noise;
   a `FAIL` means the change broke the physics.
6. Repeat from 3. Compare against `--baseline patch-start` to see the total gain so far, or
   `diff patch-start <run>` to compare any two runs again without rerunning them.
7. Before committing, run the whole suite (`cargo run -p bench_scenarios --release`) to check
   nothing else broke or slowed down.

For the job pool it is the same, with the [parallelism](#parallelism) in place of the GPU's time: read the verdict,
look at the window that it names with `timeline`, change the code, and compare the speedup and the time of each kind
of job.

For an agent, `--format json` or the run folder's `summary.md` are the inputs; the digest is
already pre-computed, so there is no need to read the trace except to answer a specific question.

## Benchmarking 3D render layers (`bench_render`)

`bench_render` (`engine/bench_render`) renders representative RF scenes offscreen through
`CsgGeomLayer` (`csg/*`) and `YeeGridLayer` (`yee/*`) at a fixed viewport size (`1280×720` by
default), orbiting the camera each frame after a short warm-up. It reports setup time, wall
ms/frame, GPU pass ms/frame (mean and p95 via `gpu_common::profiler::begin_render_pass`), FPS,
and GPU memory, and keeps its own history in `target/bench_render/` (or `--dir` / `BENCH_RENDER_DIR`).

```sh
cargo run -p bench_render --release                                       # all cases
cargo run -p bench_render --release -- -n csg --frames 120 --tag before   # only CSG cases
cargo run -p bench_render --release -- -s csg/via_4layer_fence --width 1920 --height 1080
cargo run -p bench_render --release -- diff before after
cargo run -p bench_render --release -- runs
cargo run -p bench_render --release -- prune --keep 20
```

## Adding a scenario

One for the job pool is a variant of `PoolScenarioId` (`test_catalog/src/pool.rs`), which has to be able to run in
the pool and on one thread. If its solver keeps results, let `forget` drop them, or only the first repetition does the
work.

One for a via or a trace on a board is a variant of `BoardScenarioId` (`board_scenarios/src/lib.rs`). It is an `async`
function that returns a report, and waits only with the methods of its `Env`, so that a page can draw meanwhile.

One for current and heat is a variant of `ScenarioId` in `electrothermal_25d_scenarios/src/lib.rs`: a list of boards, each of
which is a job for the pool, and a report on how warm they got.

A 2D scenario is a variant of `Scenario2dId` (`electrostatic_2d_scenarios/src/lib.rs`), built in `cases.rs`.

A 3D scenario is a `Variant` of a `ScenarioFamily` (`ec_fdtd_scenarios/src/family.rs`). Add it to the family's
`variants()` and to `ScenarioId`, and a new family to `family_variants()` in the tests of `lib.rs`, which check that
none is missing from the list. It then appears in the bench, the
workbench and the tests. The family also says what it is compared with (`COMPARED_WITH`), and `tier` if it takes
more than about a second. A family runs its recommended steps unless it declares a `stop_rule`. If that waits for a pulse's energy to decay,
implement `LiveRun::pulse_duration_s` too, so that a run never stops before the pulse ends.

None of them needs a test of its own: `test_catalog/tests/catalog.rs` runs every scenario and checks what it
declares. Write one only for what that cannot see, such as how several runs compare, and then add those
scenarios to `RUN_ELSEWHERE` in `catalog.rs` so that they don't run twice. If one takes over a minute,
leave it out of the everyday tests: see "Slow tests" in [Contributing](./contributing.md#rust).
