# Job Pool & Web Workers

How heavy work leaves the thread that draws the app: on threads in the native app, and in Web Workers in the browser. The code that asks for the work is the same for both.

## In short

1. You submit a **job**, which is data, and get a **handle** at once.
2. You await the handle, or ask it once per frame. Either gives you a `Result`.
3. **Nothing that goes wrong in a job panics in your code.** You get an error value.
4. You can stop a job. Its result is then `Stopped`.

```rust
let mut job = job_pool::submit(SolveCut { plan, segment });

// Get the result in one of three ways. In async code, which uses up the handle:
let solved = job.await?;

// In egui, once per frame. It gives `None` until the job is done:
if let Some(result) = job.try_take() { /* ... */ }

// In tests and Python, but not in the browser, where the page must never block:
let solved = job.wait()?;

// Or give up on it. Dropping it does the same:
job.stop();
```

## A job is data

A Web Worker has its own memory, so it can't be given a closure, a reference or a function: only bytes. What gets sent is in effect an enum: which kind of job it is, and its data. The worker runs the same build of the app, so it already has the code. It matches on the kind and calls that code.

In Rust, each kind is a type of its own:

```rust
#[derive(Serialize, Deserialize)]
struct SolveCut { /* ... */ }

impl Job for SolveCut {
    const NAME: &'static str = "solve a cut";
    type Output = CachedSliceImpedance;
    type Error = PcbImportError;

    fn run(self, context: &JobContext) -> Result<CachedSliceImpedance, JobError<PcbImportError>> { /* ... */ }
}
```

Why not one large enum in the code as well?

- **The result has the right type.** `submit(SolveCut)` gives a `CachedSliceImpedance`. With one enum, each caller would get an enum of all results, and have to handle those that can't happen.
- **The pool stays independent.** It is at the bottom, and doesn't know the crates that use it. Each crate has its own jobs, and the app lists them all once at the start, in `workbench_app::register_jobs`. That list is the `match`.

A native thread gets the job as it is, without turning it into bytes.

## Work in stages

Some jobs need the results of others, and a job can't start any. So whoever asks for the work does, in an `async` function. An app that draws frames puts it in a `Polled`, and asks that once per frame, like a handle:

```rust
let work = async {
    let parts = [0, 1].map(|half| submit(SolveHalf { half }));
    let mut halves = Vec::new();
    for part in parts {
        halves.push(part.await?);
    }
    submit(Join { halves }).await
};
let mut work = Polled::new(work, request_repaint);
```

It only moves on when it is asked, so the next stage starts a frame later. Dropping it stops its jobs. The [hatched planes](./solver/planar_mom#on-several-workers) of a large line use this.

## What can happen to a job

| Result | When |
| --- | --- |
| `Ok(output)` | It is done |
| `Err(Failed(error))` | The work itself returned an error, such as a cut without ground |
| `Err(Stopped)` | Somebody stopped it |
| `Err(Crashed(message))` | It panicked, ran out of memory, or its worker was lost |
| `Err(Taken)` | `try_take` has already given the result away |

**The result is moved out, once.** Results can be large, so the pool keeps no copy. `await` and `wait` take the handle itself, so the compiler won't let you use it again. `try_take` can't do that, as a page asks in every frame, so after the result it only returns `None`.

A crashed job isn't tried again, as it would most likely crash again.

## No panics

The pool never panics, and never hides that something went wrong. Every submitted job ends in one of the results above, so nobody waits forever.

| | Native | Browser |
| --- | --- | --- |
| **A job panics** | `catch_unwind` catches it. The thread goes on | The whole worker is unusable afterwards, as Rust can't clean up there. It is replaced, and jobs that waited go to another |
| **A job runs out of memory** | The app ends. This can't be caught | Like a panic: only that worker is lost |
| **A worker doesn't start** | | Another one is tried. After two in a row, those that run do its work. If there are none, jobs run on the page's thread until the page is loaded again, and the monitor says so |

What this can't cover:

- **A panic on the page's thread in the browser** ends the app. That includes a job that runs there because no worker started.
- **A browser may end a worker without telling the page**, for example when memory is short. The monitor shows how long each job has been running, so that this can be seen.

Jobs still return errors for what can be expected to go wrong. `Crashed` is for mistakes in the code, and should be fixed like one.

## Stopping a job

`stop` can be called at any time, and the handle gives `Stopped` straight away. If the job was done before that, you get its result. Dropping the handle stops the job too, so a closed page leaves nothing running.

What it does to the work depends on where the job is:

| The job is | Native | Browser |
| --- | --- | --- |
| Waiting | Removed | Removed |
| Running | A flag is set, and the job stops where it next looks at it | The worker may go on for half a second. If the job still runs then, the worker is ended |

**The flag** is for work with a loop, which looks at it once per round:

```rust
for step in steps {
    context.check_stop()?; // returns `Stopped`
    // ...
}
```

Work without a loop, such as solving one matrix, runs to its end on native. Its thread is busy until then, but nobody waits for it.

**The browser can't use a flag.** A worker only receives messages between jobs, so "please stop" would arrive after the job is done. A flag that both can see needs shared memory, which [we don't have](#why-not-shared-memory). Ending the worker works for every job, with or without a loop. But a new one has to start and get its [shared data](#large-data) again, and most jobs are done within the half second, so it is only done to those that aren't.

## Rules

1. **A job starts no other job, and waits for none.** Its caller does. Otherwise all workers could be busy waiting for jobs that have no worker left.
2. **Results don't depend on timing.** They are the same with one worker and with eight. If two cuts look the same, the caller submits the first one of the plan, and uses its result for both.
3. **Two priorities:** what somebody is waiting for, such as a cut that was clicked, goes before the rest. Within each, first come, first served.
4. **The pool knows nothing of egui or boards.** It runs in tests and Python without a user interface.
5. **One pool for the app.** Native uses one thread less than the processor has, and the browser up to 4 workers, because of their memory. A solver gets more threads by splitting its work into several jobs, as the cuts of a 2.5D via are. So the pool knows how busy the processor is. The one exception is [multigrid](#threads-within-a-job).

### Threads within a job

Some work can't be split into jobs, such as one large matrix: its threads have to wait for each other many times in each step, and [a job may not wait for others](#rules). Only multigrid has that so far, so it has a pool of its own (`on_threads` in `engine/multigrid/src/threads.rs`):

| | Pool of the jobs | Pool of multigrid |
| --- | --- | --- |
| **Who uses it** | All solvers | Only multigrid. All of its solves share it |
| **Shares out** | Whole jobs | The rows of a matrix |
| **Native** | One thread less than the processor has | Half as many as the processor has |
| **Browser** | Up to 4 workers | None: it runs on the thread of its job |

- **Neither pool knows of the other.** With both busy there are more threads than the processor has. The results are the same, but each can take longer.
- **If another solver needs this too**, move `on_threads` to a crate that both use, instead of giving each solver a pool.
- **Why not one pool for both?** With `rayon` for the jobs as well, a thread that waits for a part of a matrix could start another job meanwhile, and the matrix would have to wait for that one.

## Starting a worker

This is for the browser only. On native, all threads run the same program anyway.

A worker runs the whole app, which is a WebAssembly file of about 24 MB. The browser has to compile that before it can run, but **only once**: the page has done it already, and sends the result to each worker with its first message.

```rust
// The page, in web.rs
let fields = [("moduleUrl", module_url.into()), ("wasm", wasm_bindgen::module())];
```

```ts
// The worker, in job_worker.ts
await loaded.default({ module_or_path: message.wasm });
```

Before, each worker got the address of the file, and loaded and compiled it again. Four that start together did that four times, at the same time. For the slowest [hatched line](./solver/planar_mom#on-several-workers), in a build without `wasm-opt`:

| Solve | Each compiles its own | The page's is sent |
| --- | --- | --- |
| The first, which starts 4 workers | 3.6 s | 0.38 s |
| After a pause in which they ended | 4.0 s | 0.34 s |
| With the workers running | 0.28 s | 0.29 s |

The second row matters most: a worker ends [after 30 seconds without a job](#watching-the-workers), so it is what you get after thinking about a design for a while.

**Only the code is shared.** Each worker still has a memory of its own, so everything below about sending data stays true. That is also why it needs none of what [shared memory](#why-not-shared-memory) does.

## Sending data

This is for the browser only.

**As binary, not as text.** The data is only copied within the computer, so its size hardly matters, but turning it into text and back takes time. For one cut of a real board, writing the text took 12 ms on the page's thread and reading it 8 ms in the worker. Both sides are the same build of the app, so the format can change at any time and needs no version.

**Send what the work starts from, not what can be worked out from it.** A cut is about 20 pieces of copper, but 72 000 cells once it has a mesh. So a worker makes the mesh itself, which also takes that off the page's thread.

### Large data

Many jobs need the same board. `Shared<PcbBoard>` is like an `Arc`: on native, all jobs use the one there is. In the browser it is sent to each worker once, before the first job there that needs it, and jobs only have its number. A worker forgets it when the last one on the page is gone.

A test sends jobs and results through bytes and back, and checks that they stay the same: `copy_through_bytes`.

### What a worker doesn't know

Some results are kept for the whole program, such as the width of a trace that was solved for 50 Ω (`ViaConfig::solved_feed`). On native, all threads share them. A worker has its own memory, so it doesn't know what the page has solved, and would use the width of the textbook formula instead. No error says so: the result is only slightly off.

So a job takes along what it needs: `KnownFeeds` has the solved traces of a via, and the job runs in its `with`, where they count as solved.

The same can happen without a worker, as the store is emptied when it has 256 results. So 2.5D and 3D vias also take their solved traces along from one step to the next, from the mesh to the results.

## Watching the workers

Each worker has a memory of its own, which the app can't see into. So a worker reports with each result, and the pool keeps the latest report of each:

- its state: starting, idle or running, since when, and which job
- how many jobs it has done
- the size of its heap, the most it used during its last job, and the use of each part of the code

The heap of a worker never shrinks. A worker that has been idle for 30 seconds is ended, which gives the memory back.

The pool also counts the jobs that wait, those that crashed, and the workers that it had to replace. For each kind of job it adds up how many were done, how long they waited for a worker, and how long they ran. The **Workers** tab of the profiler shows all this, and `job_pool::status()` gives it to a test. On native it shows the threads, without memory, as they share that of the app.

## Profiling the jobs

Every job is in the timeline of the profiler, under its name and on the lane of its worker. The pool does that, so nothing has to be written for a new job, neither in it nor where it is submitted.

Its steps are there too, where the code has a `scope!`:

```rust
scope::scope!("Mesher2d::mesh"); // until the end of the block
```

The 2D mesher and solver have them. They also say what memory is used for, so the same line does both.

It works without the app: `gpu_common::profiler::Recorder` in Rust and `em_lab.profiler` in Python get the same records. A [benchmark](../guide/benchmark#parallelism) calculates from them how well the jobs of a trace or via use the threads, and what holds them up. The app's profiler records while a page has a session open, which it does for a calculation. Turn off **Only during runs** to record everything.

**In the browser**, the worker records, and sends the times with the result. Its clock starts when the worker does, so the page moves them to its own clock. Browsers say when each clock started, but not exactly. So a job is never placed before the page sent it, or after its result came. Two steps show there which native doesn't have: reading the job, and writing the result.

Jobs that were stopped or lost in the browser aren't in the timeline, as nothing comes back from them.

## What goes through it

| Work | Jobs |
| --- | --- |
| Planning a trace | One |
| Cuts and pads of a trace | One each, all at once. A cut makes its mesh in the job. Cuts that look the same are solved once |
| Vias of a trace | Those of a 2.5D via, at the same time as the cuts and pads. A pair has one more, for the coupling between its sides |
| Branches and gaps of a trace | One each, once all cuts are there, as they use them |
| A 2.5D via, also in its optimiser | One for each trace that wasn't solved before, and one for each cut, with its mesh. The cuts wait for the traces if a width isn't known yet |
| The start of the via optimiser | One, for the widths of the traces, and in 3D for its first guess from the 2.5D model |
| Which size of a via moves which part of its circuit | One, when a part is picked in the 2.5D Workbench. It solves the via again with each size changed |
| [DC Power](./analysis/board_power) of a board | One for the whole calculation, as current and heat are solved in turn. On a large board it uses [more than one thread](#threads-within-a-job) |
| The mesh of DC Power, without solving it | One, while the Mesh tab or the Solver panel shows it, and for each calculation, to find the gaps that the cells close |
| 2D solves of the other pages | One for each field. Their mesh is still made on the app's thread. One more for [hatched planes](./solver/planar_mom), or about ten in two stages if they are large |

The 3D solver isn't part of it, as it runs on the GPU.

## How much it helps

Two traces in the native app, on a processor with 8 cores:

| Trace | One thread | 15 threads |
| --- | --- | --- |
| Pair with a via, on a small board with 2 layers | 0.76 s | 0.18 s |
| USB pair of the Olimex ESP32-PoE, with 4 layers | 6.4 s | 1.2 s |

`bench_scenarios --solver pool` [measures them](../guide/benchmark#parallelism), and says what keeps them from being faster. The browser takes longer, as it has at most 4 workers, but its page stays responsive: when the USB pair was measured there, no frame took more than 60 ms. The board has 1.3 MB as bytes, and the results of all its pieces together 5.2 MB, nearly all of it the fields of the via.

## Why not shared memory

Threads that share memory also exist in the browser, and would be closer to native. As of December 2026 they need:

- a nightly Rust compiler that builds the standard library again
- special headers from the web server, which GitHub Pages can't send
- changes to `visualiser_ui`, which keeps GPU objects where threads could reach them, and `wgpu` doesn't allow that

If that changes, they can replace the workers behind the same handle.

## In the code

- `engine/job_pool/src/lib.rs`: `Job`, `submit`, `JobError`. `handle.rs`: the handle. `polled.rs`: work in stages. `shared.rs`: data that many jobs need. `status.rs`: what the monitor shows. `times.rs`: what a worker sends to the profiler. `engine/scope/src/timing.rs`: where all scopes are recorded.
- `threads.rs`: the native pool. `web.rs`: the pool in the browser, and what a worker calls. `engine/workbench_app/job_worker.ts`: the worker's side of the messages. How it finds the program is [PIT-008](../pitfalls/PIT-008).
- Jobs: `SolveJob` in `electrostatic_2d`, `PlanarLine` and `HatchPart` in `planar_mom`, `jobs.rs` in `pcb_import` and in `board_power`, `SolveFeed` in `via_design`, and `SolveCut`, `StartOptimiser` and `MeasureParts` in `via_25d`.

**To add a kind of job**, implement `Job` for a type with its data, and add it to `workbench_app::register_jobs`. A test there has the list. Without that, it works on native but crashes in the browser, where the error says that it isn't registered.
