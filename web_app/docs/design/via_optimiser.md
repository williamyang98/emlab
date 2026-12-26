# Via Optimiser

How `engine/via_design/src/optimiser.rs` turns a via into one that matches a target impedance, with the results of either solver. Code that this page describes carries `@design(via_optimiser)`.

The same optimiser runs on [2.5D](./via_25d_solver) and on 3D FDTD. `ViaOptimiseSpec::solver` says which, and that decides these things:

| | 2.5D | 3D |
| --- | --- | --- |
| **First guess** | None: it is what makes the guess for 3D | From a fit in 2.5D |
| **Finer-mesh check at the end** | None | If asked for |
| **Smallest useful change** (`RunRules`) | Smaller, as its results hardly depend on where the cells are | Larger, to stand clear of the noise from remeshing |
| **Use of a run** (`RunRules::is_slow`) | A run is quick, so steps grow again after one that helped | A run is slow, so the core's 2D model sizes the first probes, and steps stay short after one that didn't help |

All the rest is shared: the parameters and their ranges, the correction of the traces, the fit of the via body (`optimiser/fit.rs`), the score, and when it stops. So the scores of both mean the same.

The first guess for 3D is a fit in 2.5D of the via body alone, so a change of the rules for 2.5D also moves where 3D starts. On cells of 0.1 mm that can decide how good its result is: a start that differed by 2 % once ended at 1.9 Ω instead of 0.6 Ω. Run the slow tests after such a change.

To tune a via by hand instead, or to see why the optimiser moves a size, see [Tuning a Via](./via_tuning).

Symbols are numbered by stackup row, as in the app: `W0` is the width of the trace on row 0.

## What it does

Given a via and a target impedance, it solves a short series of designs and returns the best one. In 3D each is a full FDTD run, tens of seconds to minutes long, so the design goal is **few runs**: typically 5 to 10, not hundreds.

It gets by with few runs because it does not treat a run as one number. A run gives the whole TDR curve, the impedance seen along the path from port 1 to port 2. That says **where** the design is wrong and **in which direction**, so one run can correct every part at once.

It tunes dimensions only. It never changes the materials, the layers the via connects, the number or the angles of the return vias, the fence, the pour or the lengths of the traces. The drills and the heights of the dielectrics change only if you ask for it, as a fab mostly gives those.

## How the parts fit together

```text
             ┌──────────────── ViaOptimiser ────────────────┐
 ViaConfig ─►│ next_candidate() ──► design to solve         │──► status, points, best,
 spec ──────►│ record(results)  ◄── results of that design  │    outcomes, caveats
             └──────────────────────────────────────────────┘
                     ▲                         │
                     └─── 2.5D or 3D run ◄─────┘
```

`ViaOptimiser` never solves anything itself. It proposes a design, is given the results, and proposes the next. It can read the results of any solver that gives `ViaMeasurements` (the trait `OptimisedResults`). These drive it:

| Caller | Used by |
| --- | --- |
| `via_3d::optimise_via_fdtd` and `via_25d::optimise_via_25d` run to the end | Rust tests, and [`em_lab.via_25d.optimise`](../python/designs.md#matching-a-via) |
| [`em_lab.via_3d.optimise`](../python/designs.md#matching-a-via) (`engine/em_lab_py/src/via_3d.rs`) runs to the end or Ctrl-C, without the finer-mesh check. `tune` in both picks what to change | Python scripts |
| The Optimiser tab of the [Via page](./via_page) (`engine/page_via/src/optimiser.rs`) runs a step per frame | The workbench, with one form for both solvers. It works out the warm start [in the background](./web_workers) with `via_25d::StartingOptimiser`, shows every run live, and hands over results it already has for the original design |
| The 🔍 button beside a size in the Calculator (`page_via::optimisers::Optimiser25d::start_one`) tunes that size alone in 2.5D, and the design takes the result | The workbench |

This split is also what lets the quick tests replace FDTD with a formula.

`ViaOptimiseSpec` says what to tune, in which ranges, to what target, and for how many runs. `ViaOptimiseSpec::default_for(config)` picks the recommended parameters for the kind of via.

### Tuning one size

`ViaOptimiseSpec::for_one` tunes a single size. It replaced a search that moved one size until one number, such as the highest impedance, was right. The optimiser looks at the whole curve instead, so it doesn't lift a peak by deepening a dip next to it. One size can rarely flatten a via alone: `miss_ohms` says how far off the target the best run is, and `at_limit` whether the range stopped it.

`tuned_design` is the original with only the tuned sizes changed. A run has the widths of its traces fixed, and with `tuned_design` an automatic width stays automatic. The gap of a pair is one size while the exit follows the entry: both are tuned, and stay one if they come out the same.

The sizes, their names and their limits are in `engine/via_design/src/search.rs`.

## The TDR curve and its sections

`ViaConfig::tdr_path` splits the path into five sections, each with its length and wave speed. `ViaConfig::transitions` turns them into the six times, `t[0]` to `t[5]`, at which the curve passes from one to the next:

```text
 Z
 │  entry trace     ┊ entry  ┊ via core ┊ exit   ┊    exit trace
 │──────────────────┊─╮      ┊          ┊      ╭─┊──────────────────  target
 │                  ┊ ╰╮   ╭─┊──────────┊─╮   ╭╯ ┊
 │                  ┊  ╰───╯ ┊          ┊ ╰───╯  ┊
 │  ◄─ median ─►    ┊  pad   ┊          ┊  pad   ┊     ◄─ median ─►
 └──┬───────────────┬────────┬──────────┬────────┬───────────────┬──► round trip time
   t[0]            t[1]     t[2]       t[3]     t[4]            t[5]
                 ◄─margin┼──── via window ────┼margin─►
```

| Section | From | To | Set by |
| --- | --- | --- | --- |
| Entry trace | Port 1 | The entry pad, or the dogbone of a pair that needs one | `W` of the entry trace, or a pair's gap there |
| Entry transition | There | The barrel | Pad, antipad |
| Via core | The entry layer | The exit layer | Barrel, return vias, a pair's pitch |
| Exit transition | The barrel | The edge of the exit pad, or the end of its dogbone | Pad, antipad |
| Exit trace | There | Port 2 | `W` of the exit trace, or a pair's gap there |

The sections follow the signal's copper, so every via has all five, whatever planes it crosses. A stub hangs off the path, so it has no section: it shows up as extra capacitance [from where it branches off](./via_tuning#where-a-part-shows), partly over the exit trace.

The sections are used in two different ways:

- **The traces are long**, so each is read on its own: the median over the middle of its section, clear of the via and the port.
- **The via is short.** Its sections last a few picoseconds, less than the edge of the test pulse, so they blur into each other. Reading the pad, then the core, then the other pad one by one is not possible. The whole **via window**, `t[1]` to `t[4]` and one pulse edge (`margin`) either side, is fitted as a curve instead.

Near its ends the window still sees the traces. If the entry trace is 3 Ω high, so is the start of the window, and that is not the via's fault. `TdrWindow::line_shares` estimates how much of each sample belongs to a trace, and that share of the trace's error is taken out before the via is fitted.

## Why everything is tuned at once

| Way | Why not, or why |
| --- | --- |
| One section after another | The blurred sections cannot be read separately. Moving the antipad also shifts what the best return ring is, so each pass would undo part of the last one |
| One number, such as worst `S11`, with a general optimiser | It needs many more runs: one number does not say which parameter to move |
| **The curve, all at once** | The curve has about as much information as there are parameters. The traces barely affect the via window once their share is removed, so **the same run** serves both |

So there are two loops that share their runs: a simple correction for each trace, and a curve fit for the via.

### Traces

The textbook formula for a trace is usually a few percent off what the solver reads, and by nearly the same percentage at a slightly different width. So each run gives `measured / formula` for each trace, and the trace is set to the width (or the gap) at which the formula, corrected by that ratio, gives the target. One correction is normally enough.

The exit trace is read **through** the via. A via that loses energy into the board, such as one with few return vias or no planes, shifts that reading by 10 % or more although nothing is wrong with the trace. So when both traces are the same kind of line, the entry reading, which comes before the via, sets both (`ViaOptimisePoint::line_ohms`). Only an exit trace of another kind is tuned from its own reading. The score still uses what was read at both ends, and `caveats` explains a difference between two equal traces.

Each trace keeps the value from whichever run read closest to the target, even when that was not the best run for the via (`best_trace`). It is left alone when:

- it is within `FEED_DEADBAND` of the target; or
- the last correction did not halve its error. On a coarse mesh a small change of width can land on the same cells and do nothing, or tip over to the next cell and overshoot. Chasing that wastes runs.

Each trace of a pair is tuned by its width or by its gap, as both set the same impedance. One trace can use its width and the other its gap. If a gap is tuned, both ends get a gap of their own first, so an exit gap that isn't ticked doesn't follow the entry's.

**Heights move the traces too.** The impedance of a trace depends on its height above the plane. So where a height is tuned (`ViaOptimiseSpec::moves_traces`), every step fits the tuned traces to the new heights, at the impedance that the formula gave them before (`with_traces_of`). Automatic widths that aren't tuned are solved again for each height. A width that was set by hand stays, so there the height is what brings the trace to the target, and its error counts in the fit.

### Via body

The fit is a Gauss–Newton method with limits. It needs to know how the curve answers to each parameter:

1. A **probe** per parameter moves only that one, and the change in the curve is its column of the Jacobian.
2. A **refinement** solves for the step in all parameters together that should flatten the window best, within their ranges and within the trust region (`MAX_STEP` at first).
3. The curve that comes back also corrects the Jacobian (a Broyden update), so no parameter is probed twice.

Every parameter is used as a relative change, so millimetre-sized and tenth-of-a-millimetre-sized ones weigh the same. Some do nearly the same thing: the pad and the antipad, or a pair's pitch and ring. `DAMPING` keeps the fit from pushing two of them far in opposite directions for almost no gain.

## Stages

```text
 Original ─► Warm start ─► Probe (one per body parameter) ─► Refine … Refine ─► Confirm
            (if different)                                                    (if asked for)
```

| Stage | Design | Purpose |
| --- | --- | --- |
| **Original** | As given | The reference that every result is compared with. It can win if nothing beats it, unless it is outside the ranges |
| **Warm start** | Traces and body solved with the fast 2.5D solver (`via_25d::start_optimiser`), or 2D traces + core fallback | Only in 3D. Covers most of the distance for one FDTD run. Left out when it is the same design as the original. If the body it asks for cannot be built, only the traces are taken from it |
| **Probe** | The best so far, with one body parameter moved | Measures what the parameter does. It steps the way that should help, so a probe is often an improvement too |
| **Refine** | The best so far, with every body parameter moved | Closes in on the target |
| **Confirm** | The best, unchanged, on a finer mesh | Only in 3D. Shows whether the result depends on the mesh. It never replaces the best design |

Every run after the warm start also carries the latest trace corrections. Each run steps away from the **best** design so far, not from the last one, so a bad run is never built upon.

The warm start scales all core parameters by one common factor. For a pair that means pitch and ring together: opening only one stops raising the impedance once it outgrows the other.

`ViaOptimiser::phases` lists every stage with where it stands: done, being solved, still to come, or left out and why. `ViaOptimiseSpec::phases` gives the same list before anything has run. The page's Progress table shows it, so the whole plan is visible from the start. The number of refinements is not known in advance, only the most that the run limit leaves room for.

A probe has no room when its parameter is at a limit in both directions. It is then left out, and the parameter stays where it is.

Candidates must be buildable. `with_body` keeps the antipad clear of the return vias and a ring of copper round the drill, and `valid_step` halves a step until `ViaConfig::validate` accepts it.

## The score, and when it stops

```text
 score = √( RMS error across the via window² + RMS error of the two traces² )      in ohms
```

A lower score is a flatter TDR. `S11` is reported but not minimised; see [Limits](#limits).

After a refinement:

| Result | What happens |
| --- | --- |
| Better than the best | It is the new best |
| Not better | The trust region shrinks to half of that step (in 2.5D: to half of what it was), and the next run starts from the best again |
| Gained less than `RunRules::min_gain` | Counts as a stall |

| Status | When |
| --- | --- |
| `Converged` | `MAX_STALLS` stalls, or the next step would be smaller than `RunRules::min_step`: what is left is mostly noise from remeshing |
| `RunLimit` | `max_runs` is used up, and another run was planned. The original and the confirmation are not counted |
| `Stopped` | The user cancelled it |
| `Failed` | A design could not be solved or its curve could not be read. Earlier runs are kept |

`Converged` means that no better step is expected. It does **not** mean that the target was met: `caveats` says when the via still misses it, when a parameter ended on its limit, or when `S11` got worse.

## How it differs between kinds of via

The method is the same for every via. The kind of via decides which parameters there are, and how much the 2D models can help.

### What is tuned

| Parameter | Available when | Default |
| --- | --- | --- |
| Width of each trace | Always | On |
| Gap of each trace (`S`), instead of its width | A pair | Off |
| Return via distance (`Rc`) | Always | On |
| Via pitch | A pair | On |
| Antipad diameter (`Da`) | The drill passes a plane | On |
| Exit antipad diameter (`Da2`) | The drill passes both entry-side and exit-side planes (`has_exit_antipad`) | On when transitions are asymmetric (e.g. top-to-inner), off on symmetric boards |
| Antipad of one layer (`Da L4`) | The drill passes a plane or a pour on that layer | Off: each costs a run of its own |
| Pad diameter (`Dp`) | Always | Off: real fabs use the minimum annular ring on all layers, and `Dp` opposes `Da` |
| Drill diameter (`Dd`) and that of the return vias (`Dr`) | Always | Off: fabs have few drills, and a small one is limited by the thickness of the board. Round the result to one they have |
| Height of one dielectric (`H3`) | Every core and prepreg, not solder mask | Off: fabs have few of these, and all traces of the board change with it |

What each of them does to the curve is in [Tuning a Via](./via_tuning#what-each-size-does). `ViaOptimiseSpec::feed_params` and `ViaOptimiseSpec::body_params` hold these rules. Either width can be tuned without the other, which then stays as drawn.

### Why asymmetric transitions split `Da` and `Da2`

On a symmetric board (for example top-to-bottom microstrips with equal prepregs), both transitions see the same capacitance, so a single shared `Da` saves a probe run and avoids collinearity. On an asymmetric transition such as top microstrip to inner stripline, the inner exit pad sits between two ground planes and often has a short open stub piercing the bottom plane, giving it 2–3× the capacitance of the surface entry pad. Splitting `Da` (entry-side planes by physical $z$-proximity) from `Da2` (exit-side / stub planes) lets the optimiser open the exit antipad to lift the exit TDR dip without over-opening the entry side, and `probe_direction` steers each antipad probe by its own half of the via window. We intentionally stop at an entry/exit split rather than per-plane antipads: adjacent planes 0.2 mm apart are only ~3 ps apart in round-trip time and blur together under a 15–20 ps TDR edge.

### What the kind of via changes

| Kind | What changes |
| --- | --- |
| **Single-ended, top to bottom** | Two microstrips of the same kind, and a core between the planes. The core has a 2D model if the return vias run all the way through it |
| **Differential** | Impedances are differential. Pitch is tuned as well, and the core has a 2D model even if the return vias stop short of it |
| **Top to inner** | A microstrip and a stripline: each has its own formula, width and correction, and one gap cannot match both. With only one plane crossed the core has no 2D model, so the body starts from the design as drawn |
| **Inner to inner** | Two striplines, often with no plane between them. The antipads are then in the planes above and below, round the parts of the barrel that are stubs |
| **Two layers** | No planes: no 2D model of the core, and no antipad. Only the ring, a pair's pitch and the traces are left |
| **Stub or backdrill** | The stub is not on the path and is not tuned. Its capacitance is in the window, so the other parameters make up for part of it, but not for its resonance. Backdrill it instead |

The 2D core model describes the barrel between the first and last plane **crossed on the way** from the entry layer to the exit layer (`core_planes`), and so does the two-plane reading. With fewer than two planes the optimiser must not use that model (`core_params`): for a pair it would still give a number, but for a structure that is not there. The core section of the TDR is there all the same.

## Limits

- **Only drilled vias with a straight barrel.** `ViaSpan` can't describe laser-drilled microvias, which taper, are one dielectric deep, and can be stacked or staggered.
- **The TDR and `S11` can disagree.** The score sees errors inside the via window. Resonances of the planes, the pour or a stub come later or not at all in it, and they can dominate `S11`. The more energy the via loses, the less the two agree. `better_s11_run` and `caveats` point out when another run was better by that measure.
- **It finds the nearest good design**, not the best one in the whole range. Vias are smooth enough for this to be enough in practice.
- **The core reading is only a hint.** In a thin core (about 1 mm) the two-plane measurement only works at high frequencies, where it can be 25 % away from what the TDR shows. It sizes the first probe of a core parameter, and is shown to the user, but it is not part of the score. Trust the TDR.
- **The mesh sets a floor.** Moving a hole by a fraction of a cell changes the curve in small jumps. Below that the optimiser sees noise, and stops.
- **A few runs may be spent without a gain at the end.** That is how it finds out that it is done.

## Extending it

| To add | Do this |
| --- | --- |
| A via body parameter | Add it to `ViaSearchParam` with its getter, setter and bounds, then to `body_params` with the condition under which it exists. Probing and fitting need nothing more. Say in `probe_direction` if raising it lowers the impedance. If it changes a clearance, see `joint_bounds` |
| A parameter that sets the core's 2D cross-section | The above, and `solve_core`, which sizes its first probe in 3D. Add it to `core_params` only if the core opens up as it grows: the warm start scales those together |
| A size with a button in the Calculator | Nothing more: `tune_button` draws one for whatever `ViaOptimiseSpec::can_tune` allows |
| A way to tune the traces | `feed_params`, and how the impedance moves with it in `solve_feed` |
| A new kind of via | Nothing, if `tdr_path` describes it. Check what `body_params` offers, and add it to the slow tests |
| Another solver | `OptimisedResults` for its results, a `ViaSolver`, and its `RunRules` |
| Something else to aim for | `TdrFit` for the residual, `measure` for the score. Anything that adds samples to the residual is fitted as it is; a number added only to the score picks the best run but does not steer the steps |

Update this page in the same commit.

## Tests

| Tests | Cover |
| --- | --- |
| Unit tests in `engine/via_design/src/optimiser/fit.rs` | The fit: the bounded step, the Jacobian, and what a step may change |
| Unit tests in `engine/via_design/src/optimiser.rs` | The rules on this page, on a formula instead of a solver. They need no GPU |
| `optimiser_…` in `engine/via_25d/tests/via_25d_pipeline.rs` | The whole loop in 2.5D |
| `gpu_optimiser_…` in `engine/via_3d/tests/via_pipeline.rs` | One quick run of the whole loop on FDTD |
| `engine/via_3d/tests/via_optimiser.rs` | Every kind of via above on FDTD: slow, so only run when asked for |

The slow tests check what matters to a user: the design returned is buildable, is better than the original by a set factor, and has both traces on target. Together they take about 13 minutes, three at a time, and each prints its runs; add a name such as `inner_to_inner` for just one. Run them after changing the optimiser, the via's geometry or how the TDR is read:

```bash
cargo test --release -p via_3d --test via_optimiser -- --ignored --nocapture --test-threads=3
```
