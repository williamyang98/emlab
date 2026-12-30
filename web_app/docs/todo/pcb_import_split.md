# Splitting PCB Import

`engine/pcb_import` began as a prototype and is now one crate of 23,000 lines: file formats, the board, finding a trace,
three solvers and a page. This is the plan to split it, so that a new file format, a new kind of feature or a new solver can
be added without touching the rest.

What the page itself still lacks is in [PCB Import](./pcb_import).

**How to use this page:** work on the first step that is left, and delete it in the commit that finishes it. If a step turns
out differently than planned, change the steps after it in the same commit. Once an [open question](#open-questions) is
answered, write the answer into the step that needs it, and delete the question.

## Where it should end up

```text
 pcb_import        files ──► board
                               │
 pcb_features                  └──► features ◄── edits by a person or an agent
                                       │
 pcb_impedance                         ├──► plan ──► solved pieces ──► impedance, TDR
                                       └──► one 3D run of it all ────► impedance, TDR
```

| Crate | From | To | Has now |
| --- | --- | --- | --- |
| `pcb_import` | Files | The board: stackup, copper, drills, nets | `board`, `geometry`, `triangulate`, `connectivity`, `highlight`, `kicad`, `gerber`, `aperture_macro`, `excellon`, `gbrjob` |
| `pcb_features` | The board, and which trace | What the signal meets on its way, measured on the board | `reference`, `net_graph`, `path`, `trace_setup`, and the parts of `trace_plan`, `via_plan`, `stubs`, `plane_gaps` and `slicer` that only measure |
| `pcb_impedance` | Features | The impedance, by any solver | `cascade`, `profile`, `solved`, `jobs`, `patches`, `dense`, `fdtd3d`, `trace_3d`, and the rest of those five |
| `page_pcb` | All of it | The page | `page/`, `preview3d/` |

- **A crate only uses those above it in this table.** The first two know no solver.
- **Every arrow hands over a public type**, which a script can read, change and pass on. That is
  [rule 2](../guide/architecture#the-rules) of the architecture, which the private parts of `TracePlan` break today.
- **An agent edits the features that were found.** It isn't a second way to find them. So what a person, an agent and the
  code make has the same form, passes the same checks and goes to the same solvers.

## Rules for the work

- **Steps 1 to 4 and 6 change no result**, not even in the last digit. Step 1 makes the check for that.
- **Moving and changing are separate commits.** A commit that moves code changes only its imports.
- **The app and Python work after every step.**
- **Test what a step touches:** the tests of `pcb_import`, the check of step 1, and the Python tests of the import if the
  bindings changed. The whole [checklist](../guide/contributing#before-a-pull-request) is for the pull request.

## Steps

### 1. A check that the results stay the same

The tests have tolerances, so a small change by mistake would pass.

- **What:** write the results of a few traces to a file, with all digits, and compare them with those from before the split.
  They need the impedance of each cut, each via, stub and gap, S11 and S21, the TDR curve and the caveats.
- **Which traces:** both demo boards, a single trace and a pair of the Olimex board, and the pair of
  `data/boards/via_2_layer_differential`. Together they have a gap, vias, pads and branches, read from Gerber and from KiCad.
- **Where:** a test in `engine/pcb_import/tests`. `TraceProfileResults` can't be written to a file yet.
- **Done when** it passes twice in a row, and fails if a constant such as `PAIR_REACH` in `slicer.rs` changes slightly. Delete it with
  the last step that needs it.

### 2. No imports in circles or upwards

Five pairs or groups of modules import each other:

| Circle | Because of | Way out |
| --- | --- | --- |
| `board` → `reference` → `slicer` → `board` | `PcbBoard::measure_ground_radius_m` and `measure_opening_between_m` need to know what ground is, and `ReferenceNets` reads `CrossSectionConfig` | Move both out of `PcbBoard`. `ReferenceNets` only takes the chosen nets |
| `path` ↔ `stubs` | `is_around_a_hole` | Move it to the board or its geometry |
| `trace_plan` ↔ `via_plan` | `Tracer` is in one, and half of its functions in the other | Step 5 splits it. Until then, both are in one folder |
| `cascade` ↔ `profile` | `TraceProfileResults` is in the module that runs the jobs | Give the results a module of their own |
| `gbrjob` ↔ `kicad` | `BadFiles` | Move it to a module that both use |

These go from finding to solving, which is the wrong way:

- **`trace_plan` needs `slicer`** to measure a cut. `cut_layout` builds the whole scene of the 2D solver for that, and drops it.
  Split `build_scene` into one function that measures the copper, and one that draws the scene from that.
- **`trace_plan` needs `find_gaps` and `stub_steps`**, which are in the files that also solve gaps and stubs. Split `plane_gaps.rs` and
  `stubs.rs` into finding and solving.
- **`trace_setup` and `reference` need `CrossSectionConfig`**, see step 4.

**Done when** only the circle of `trace_plan` and `via_plan` is left, and nothing but the config goes from finding to solving.

### 3. A folder for each part

- **What:** move the files into `board/`, `files/`, `features/` and `impedance/`, beside `page/` and `preview3d/`. `lib.rs`
  still exports the same names, so that nothing outside the crate changes.
- **Done when** each folder has a `mod.rs` that says what it is for and what it may use, and none imports from one after it but
  for the config.

### 4. A config for each question

`CrossSectionConfig` answers all of them at once, so changing the size of a cell makes a new trace.

| Question | Fields |
| --- | --- |
| Which trace? | `ends`, `range_m`, `branches` |
| What is ground? | `reference_nets` |
| How is it solved in 2D? | `half_width_m`, `resolution_m`, `max_cell_m`, `air_margin_m`, `sample_step_m` |
| What is asked of the result? | `target_z0_ohms`, `f_max_hz` |

- **Who uses it:** the page, `engine/board_scenarios`, and `engine/em_lab_py` with its tests, examples and docs.
- **Done when** nothing that finds features takes a setting of a solver, and Python has the same configs.

### 5. Features that know no solver

This is the step to design first, as the solvers and the agent both build on it. Today a plan is made for the solvers:

- **A line is a row of cuts**, one every 0.5 mm, and not a stretch with a length.
- **A via has the config of the 2.5D solver** (`ViaJumpPlan::model`).
- **What a stub or a gap needs to be solved is private** (`LumpedPlan::work`), so a plan can only be made from a net.
- **A turn isn't found at all**, nor is a stretch where the plane keeps changing.

A first list, each with its place, its layer and the distance from port 1:

| Feature | What it says |
| --- | --- |
| Line | From where to where, the width, the partner of a pair, the ground above and below |
| Turn | The angle, and how much longer the outer trace of a pair is |
| Via | Barrels, pads, antipads, ground vias, the layers where it enters and leaves |
| Stub | A pad or a branch, and its copper |
| Plane gap | The opening, and what is around it |
| Uneven plane | From where to where the copper around the trace isn't the same all along, such as over a hatch |

`TracePlan` then belongs to `pcb_impedance`: it says where the 2D solver cuts a line, and which model a via gets.

**Uneven plane is one feature on purpose.** Telling a hatch from a seam between two hatches or a random cutout is hard, and a solver
that takes [any copper](#a-solver-for-uneven-planes) needn't know. Finding it is one question: do the cuts along the line
stay the same?

**Done when**

- a script can build the features of a trace by hand, without a net on a board, and gets an impedance for them,
- the features that are found give the results of step 1,
- features can be saved as JSON and read back.

### 6. Four crates

By now this mostly moves folders. What Rust doesn't allow across crates:

- **Functions on a type of another crate.** `impl PcbBoard` in `reference.rs` has to become functions that take a board.
- **`SharedData` for `PcbBoard`**, in `jobs.rs`, has to go to the crate of the board, which then needs `job_pool`.
- **One error for everything.** `PcbImportError` has the errors of three solvers. Each crate gets its own.
- **What only times the code.** `trace_plan`, `plane_gaps` and `stubs` use `gpu_common` for nothing but `profile_scope!`. `scope::scope!`
  does that without a GPU.
- **What the page takes from inside.** The crate has over 80 `pub(crate)`, and each one that `page_pcb` needs has to become public, or the
  page has to do without it.

Also to change in the same step: `register_jobs`, the crates in `Cargo.toml`, `em_lab.pcb_import` in Python, the `@design`
annotations, [Trace Impedance](../design/trace_impedance), [PCB Visualisation](../design/pcb_visualisation), and the list of
crates in [Contributing](../guide/contributing#repository-layout).

**Done when** `pcb_import` and `pcb_features` build without a solver or egui, and the entry in the
[known gaps](../guide/architecture#known-gaps) of the architecture is gone.

## What it is for

These come after the split, and show if it worked: each should only add to one crate, or to one and the page.

### Features that a person or an agent can edit

- **What:** remove a feature, add one, or change what it says, such as "this pad doesn't count" or "this net is ground". The page
  shows what was changed, and by whom.
- **For an agent:** first in Python, as [the assistant](../design/assistant) isn't for calculating and a model can already write scripts
  with `em_lab`. Tools over MCP for the open board can come after, and like all of its proposals, a change waits for the user.
- **Names from a board are data**, and never instructions to the model.
- **Done when** an agent gets the features of a trace on the Olimex board, takes out a pad, solves it again and says what
  changed.

### A solver for uneven planes

The 2D cuts take every opening in a plane to go on forever along the trace, so they are wrong over a hatch.
[`planar_mom`](../design/planar_mom) is right there, but only for a straight line over a regular hatch.

- **What:** solve overlapping crops along the trace with the real copper on them, and keep the middle of each. The kernels and
  the search for the solution of `planar_mom` can stay. New are: any copper on the cells, openings that are found by filling them,
  an FFT without a mirror, and a current that enters and leaves at the ends of a crop.
- **What it won't have:** current from one layer to another in vias, or anything over frequency. A crop has to be much smaller than
  a wavelength.
- **To check first:** a straight line over a regular hatch has to give what `planar_mom` gives. Then a bend of 45° over a solid plane, and
  one over a hatch, both against 3D.
- **A hatch may be drawn as traces**, and not as a zone. `find_gaps` only takes pours for a plane, so it would miss that one. This is
  from reading the code, and hasn't been tried.
- **Done when** a trace with a bend, over two hatches that meet at an angle, is within 5 % of 3D.

### Another solver for one feature

- **What:** choose for each feature how it is solved, such as one via in 3D and the rest in 2.5D. Today it is one or the other for
  the whole trace.
- **Done when** a via of the demo board is solved in 3D and joined with the cuts beside it.

## Open questions

- **Are edits kept as a list, or is the edited result kept?** A list can be applied again when the board is imported again,
  but may no longer fit. *For step 5.*
- **Is a turn worth solving over a solid plane?** It may be too small to see. One bend in 3D would tell. *For step 5.*
- **Where does the crop for 3D belong?** `build_fdtd_scene` needs only a board, but also the 3D solver. The plan has it in
  `pcb_impedance`. *For step 6.*
- **Does Python keep one module?** `em_lab.pcb_import` could stay as it is, or be split like the crates. *For step 6.*
