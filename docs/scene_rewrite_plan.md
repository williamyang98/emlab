# Scene rewrite plan: ContinuousScene → Mesher → DiscreteScene → Simulation

Status: phases 1–6 **done**. Phase 7 (scenarios declared physically on graded meshes) is in
progress: steps 1 and 2 are done, and step 3 has started (microstrip Z0).

## Goal

Make declaring an FDTD simulation short and obvious. Remove the solver-neutral layers built for
solvers that don't exist yet. Fewer lines, fewer types, one way in.

Each solver gets its own scene and mesher. Shared code is limited to plain library functions
(shapes, SDFs, 1D grading). There is no shared scene format between solvers.

## The chain

```rust
use ec_fdtd_3d::{Aabb, ContinuousScene, Material, Measure, Mesher, ProbeReduction, Shape};

let w = 0.25 * MM;
let h = 0.4 * MM;

let mut scene = ContinuousScene::new();                 // metres, painter's order
let sub = scene.add(Material::fr4(), Shape::cuboid([0.0, 0.0, 0.0], [len, wid, h]));
scene.add(Material::pec(), Shape::sheet_xy(0.0, (0.0, len), (0.0, wid)));
let trace = scene.add(Material::pec(), Shape::sheet_xy(h, (0.0, len), (y0, y0 + w)));
scene.remove(Shape::cylinder(Axis3D::Z, [cx, cy, h / 2.0], r, h));
scene.label(trace, "trace");
let port  = scene.add_port(Aabb::new(v(x0, y0, 0.0), v(x0, y0 + w, h)), Axis3D::Z, 50.0);
let probe = scene.add_probe(region, Measure::Electric(Axis3D::Z, ProbeReduction::Mean));

let mesher = Mesher::new(10e9)                          // f_max
    .min_frequency(1e9)
    .min_cell(20e-6)
    .max_ratio(1.5)
    .pml(8)
    .min_cells(trace, Axis3D::Y, 4)                     // local refinement by shape id
    .min_cells(sub, Axis3D::Z, 4);

let (discrete, report) = mesher.mesh(&scene)?;          // cells + how they were made
println!("{}", report.trace(trace).unwrap());           // what the trace became, in cells
let mut sim = discrete.bake_simulation(stream)?;        // GPU
sim.step_n(1000);
let v = sim.probe(probe)?;                              // the same id works on the simulation
```

| Type | Holds | Made by |
|---|---|---|
| `ContinuousScene` | Shapes, materials, ports, loads, probes, far-field boxes, in metres | You |
| `Mesher` | Meshing settings (frequencies, cells per wavelength, min cell, max ratio, PML, padding, local refinement) | You, as a builder |
| `DiscreteScene` | Today's `Setup` (spacing, ε/σ/μ, PEC sheets, lumped elements), plus sources and probes in index space. Every entry carries the scene id that produced it | `Mesher::mesh`, or by hand |
| `MeshReport` | How the scene was discretised: a trace per id, why each grid line exists, snapping and grading warnings, a per-cell owner array | `Mesher::mesh`, alongside the `DiscreteScene` |
| `Simulation` | GPU state, with handles registered for every scene id | `DiscreteScene::bake_simulation` |

There is deliberately no one-call shortcut. Each step is visible, and you can inspect or edit
the `DiscreteScene` before baking. Building a `DiscreteScene` by hand remains supported, for
solver unit tests, imported voxel or array data, and Python.

## What goes, what shrinks, what stays

Current size: `em_geom` ~4.6k lines and `ec_fdtd_geom` ~2.2k lines (plus ~2.4k lines of tests).
Target: ~3.5–4k lines, all inside `ec_fdtd_3d`, and both crates deleted.

### Deleted

- **Locus:** `Coord`, `Extent`, `Locus` and their resolution. You place things in metres,
  computed from your own variables.
- **Solver-neutral features:** `Feature`, `FeatureKind`, `Port`/`Load`/`Excitation`/`Observable`,
  `Observe`, `FieldQuantity`, `Reduction`, `FarFieldSurface`. The scene uses `ec_fdtd_3d`'s own
  `FieldComponent`, `ProbeReduction`, `LumpedKind` and NTFF types instead.
- **The compile/attach layer:** `CompiledScene`, `CompiledFeature`, `LoweredFeature`, `Attached`,
  `AttachedFeature`, `PortRuntime`/`ExcitationRuntime`/`ObservableRuntime`, `ScaledProbe*`.
  `mesh` produces specs in index space, and `bake_simulation` registers them.
- **Mesh policy generics:** the `MeshPolicy` trait and `MeshConfig<P>`, with `GridConfig` and
  `TimeDomainMeshPolicy` merged into the concrete `Mesher`.
- **The id machinery:** `IdAllocator`, `Handle<T>` and `EntityId` become small id newtypes
  (`ShapeId`, `PortId`, `ProbeId`, …) that the scene hands out.
- **The two-stage raster:** solver-neutral `SceneRaster` plus `RasterisedScene` become a single
  rasteriser that writes straight into the `DiscreteScene`.
- **The material table:** no `MaterialId`/`add_material` step. Materials are passed inline and
  deduplicated internally.
- **Scattered provenance:** `derived_from`, `owned_cell_counts` and `LoweredFeature` are replaced by
  one `MeshReport` (traces, the owner array, anchor sources) and by ids recorded on the
  `DiscreteScene` entries.

### Compacted

- **`GridMap`** (`NodeBox`, `IndexBlock`, `Round`, `Snap`, ~565 lines) shrinks to a few grid
  methods: `cell_at`, `node_at`, `snap_box`.
- **`GeometryScene`** (~540 lines) becomes `ContinuousScene`: `add`, `remove`,
  `add_port`/`add_load`/`add_source`/`add_probe`/`add_far_field`, and optional labels.
- **The inspector** (picking, mesh lines, cell quantities) moves into `page_geometry`, its only
  user. The `Stage::{Csg, Feature, Lowered}` split collapses.

### Kept (moved into `ec_fdtd_3d`)

- **Shapes and SDFs:** `Cuboid`, `Sheet`, `Cylinder`, `Sphere`, `Frustum`, transforms and `Aabb`.
- **The mesher core:** 1D grading, anchors (each records the shape id that caused it, which is
  cheap and is what the grading rulers use), the PIT-007 thirds rule, cells per wavelength, and
  PML padding.
- **Subcell ε/σ/μ averaging and PEC sheet decomposition.**
- **GPU packing** for the CSG raymarcher and the Yee DDA viewer.
- **Circuit readback** (`CircuitArrays`, `PendingCircuit`).

## Phases

Each phase leaves the workspace building, with clippy clean on the touched crates, the wasm
build passing and the pitfall check passing. Each is committed only when you ask.

### 1. Rename `Setup` → `DiscreteScene`

**Done.** The type, Python class (`ec_fdtd.DiscreteScene`) and docs are renamed. Variable and
function names such as `setup` / `build_*_setup` are left as they are; they go away as callers
move to `Mesher::mesh` in later phases.

This is mechanical: `ec_fdtd_3d`, the scenarios (10 files), the Python bindings, `visualiser_ui`,
`page_*`, `visualise_running` and the old geometry crates.

Python's `Setup` is renamed outright, with no alias.

No behaviour changes.

### 2. Sources and probes inside `DiscreteScene`

**Done.** `DiscreteScene` has `sources`, `probes` (`ScaledProbeSpec`), `ports` (`LumpedPortSpec`)
and `far_fields`, each added with `add_*` returning a typed id (`SourceId`, `ProbeId`, `PortId`,
`FarFieldId`). The bake applies port resistors after the explicit lumped elements, registers
everything in declaration order, and `sim.source(id)` / `sim.probe(id)` / `sim.port(id)` /
`sim.far_field(id)` return the handles. A test in `ec_fdtd_geom` checks that `LumpedPortSpec`
lowers a port exactly like `CompiledScene` did. Python reaches them through
`ContinuousScene` (phase 8).

- Add index-space source, probe, port and far-field lists to `DiscreteScene`.
- `bake_simulation` registers them in order and stores an id → handle table in the `Simulation`,
  so `sim.probe(id)` and `sim.port(id)` work.
- Port V/I extraction moves from `PortRuntime` into a helper on `Simulation`.
- Hand-built `DiscreteScene`s that register probes after baking keep working.

### 3. New `scene` and `mesher` modules in `ec_fdtd_3d`, alongside the old crates

- Move shapes and SDFs, `Material`, the grading core and the time-domain rules.
- Write `ContinuousScene`, `Mesher` and `Mesher::mesh`, which runs grid generation, the merged
  rasteriser, feature snapping, and the `MeshReport` (traces, owner array, anchor sources, warnings).
- Port the golden tests from `em_geom`/`ec_fdtd_geom` (grid lines, raster, rasterise,
  PEC sheets).
- Add an equivalence test in `ec_fdtd_scenarios` (which depends on both old and new) to show
  that every page preset, built both ways, produces identical grid lines, ε/σ/μ arrays, PEC
  sheets and lumped elements. This is the safety net for deleting the old code.

**Done.** `ec_fdtd_3d::scene` holds `Shape`/`Aabb`, `Material` and `ContinuousScene` (`add`,
`remove`, `remove_from`, `add_port`/`add_passive_port`/`add_load`/`add_source`/`add_probe`/
`add_far_field`, `label`); `ec_fdtd_3d::mesher` holds `Mesher` (builder; `refine`, `max_step`,
`min_cells` by `Aabb` or `ShapeId`), `MeshGrid`, `NodeBox`, the rasteriser and `MeshReport`
(`trace(id)`, `owner(cell)`, anchor sources, owner arrays, `pec_sheet_sources`, `lumped_sources`,
warnings). Notes on what changed from the plan:

- Provenance of PEC sheets and lumped elements lives in `MeshReport` (index-aligned with the
  `DiscreteScene` lists) rather than on the entries, so `PecSheet`/`LumpedElement` and every
  hand-built scene are unchanged. Ports, sources, probes and far fields need nothing: their id
  *is* their index.
- `Mesher::new(f_max)` replaces `Mesher::default()`; there is no sensible default frequency.
- Feature regions snap to the nearest grid line (they are anchors, so normally exact). A snapped
  extent more than 10% off the declared one is a warning; zero length along a port, load,
  source or voltage direction is an error.
- Volumetric PEC is always lowered to PEC edges (the old copper-σ fallback is gone), and the
  PEC face flags for the Yee DDA view are not stored; phase 4 derives them from `pec_sheets`.
- `em_geom`'s grid golden hashes reproduce bit for bit in `ec_fdtd_3d/tests/mesher.rs`.
  `ec_fdtd_scenarios/tests/scene_equivalence.rs` builds the four page presets, a scene with every
  feature kind, and the two raster-golden scenes both ways under two page settings each, and
  checks identical grid lines, ε/σ/μ, dt, PML, PEC sheets, lumped elements (ports applied at
  bake vs inline, compared as a set), cell materials, cell owners, PEC sheet sources, ports,
  sources, probes and far fields.

### 4. Port the users

- `microstrip_z0`: rebuild it with `ContinuousScene`. Its exact-equivalence test against the
  hand-indexed version stays.
- `visualiser_ui` layers: CSG packing from `ContinuousScene`, Yee packing from `DiscreteScene`
  plus its grid lines.
- `page_geometry`:
  - presets become plain functions of their parameters, and the sliders rebuild the scene;
  - selection and gizmos use scene ids and `MeshReport::trace`;
  - the inspector, colour-by modes and circuit view are kept.

**Done.** Notes on what changed from the plan:

- `microstrip_z0` needs its exact hand-indexed uniform grid, so the mesher gained
  `MeshGrid::uniform(origin, cell, size, pml)` and `Mesher::mesh_onto(&scene, grid)` (the
  successor of `rasterise_onto`). Its equivalence test passes for all eight presets unchanged.
- The GPU packing for the two geometry views lives in `visualiser_ui::scene_pack`, not in
  `ec_fdtd_3d`: it is viewer code. `pack_yee_grid` derives the PEC face flags from
  `DiscreteScene::pec_sheets`; `scene_equivalence` checks they equal the old raster's flags.
- `MeshReport` gained `mixed_cells`, `cell_composition` and `dominant_fraction` for the
  inspector (also checked against the old raster in `scene_equivalence`), and `ContinuousScene`
  gained `shape_ids`, `feature_ids` and `contains`.
- The page's inspector moved into `page_geometry::inspect` (it only serves that page), and its
  presets into `page_geometry::presets`. The selection panel shows `MeshReport::trace` where it
  showed `CompiledScene::explain`.
- `circuit.rs` moved into `ec_fdtd_3d` now rather than in phase 5, since the page needs it.
- After this phase only `ec_fdtd_scenarios`'s `scene_equivalence` test (a dev-dependency) still
  uses `em_geom` and `ec_fdtd_geom`.

### 5. Delete `em_geom` and `ec_fdtd_geom`

- Remove both crates from the workspace `members`/`default-members` and from dependents.
- ~~Move `circuit.rs` into `ec_fdtd_3d`.~~ Done in phase 4.
- Delete `scene_equivalence` with them (it is the last user).
- Keep the `@pitfall(PIT-003)` and `@pitfall(PIT-007)` references valid in their new homes.
- Update CONTRIBUTING.md.

**Done.** Both crates and `scene_equivalence` are deleted; PIT-007 now points at
`ec_fdtd_3d::Mesher` and its tests in `ec_fdtd_3d/tests/mesher.rs`, and PIT-003 is referenced
from `ec_fdtd_3d/src/cpml.rs` and `visualiser_ui/src/scene_pack.rs`. The equivalence it proved
(phases 3–4) is in the git history; the grid golden hashes in `tests/mesher.rs` still pin the
old mesher's exact output.

### 6. Port the remaining hand-indexed scenarios

Done, on each scenario's own uniform grid rather than a graded mesh, so nothing needed
re-baselining.

- `ec_fdtd_scenarios/src/uniform_scene.rs` has `UniformScene`, a `ContinuousScene` plus a
  `MeshGrid::uniform` grid, the scenario's `PmlConfig` and an optional Courant number. Its helpers
  place cells, `z` sheets and edge regions on grid lines. `mesh()` runs `Mesher::mesh_onto` with
  the scenario's PML settings. Phase 7 removes it.
- Each geometry scenario declares its scene through `setups::single_ended_scene` /
  `differential_scene` or a `scene()` method on its spec:
  - `CoupledMicrostripSpec`
  - `SteppedMicrostripSpec`
  - `LumpedLoadSpec`
  - `PatchAntennaSpec`
  - `PlanarPhasedArraySpec`
  - `SlotAntennaSpec`

  The scene covers the shapes (labelled) and the lumped loads. Sources, voltage/current ports
  and NTFF boxes stay index-based and are added after baking, since their values and polarity
  are set per scenario.
- A temporary fingerprint test checked the port. It hashed what all 32 scenarios baked before and
  after, including every edge R/C and face L, and nothing changed. It was then removed, since it
  hashed GPU-computed floats and would break on other adapters. It is in the git history.
- These stay hand-built:
  - the dipole (no geometry)
  - the CPML lines (CPML check)
  - the lumped RC/LC (solver checks)
  - the 1D phased arrays (sources only)

**Open:** moved to phase 7.

### 7. Declare the scenarios physically and mesh them

Phase 6 kept the scenarios' specs in cells, so they still convert indices to metres and back.
Phase 7 declares everything in metres on the `ContinuousScene` and lets the `Mesher` build the
grid.

1. **Done: the scene API covers every physical declaration.**
   - Loads, ports, sources and probes take `impl Into<Aabb>`, and `Aabb::cuboid(min, max)`
     builds a region. A zero axis across the direction makes a sheet of parallel edges, two zero
     axes a single line of edges. Values are totals, divided over the series and parallel edges.
   - `add_resistor` / `add_capacitor` / `add_inductor` / `add_short` wrap `add_load`.
   - The direction stays explicit. A resistor or port spanning a trace's width has length on two
     axes, so inferring it would be ambiguous exactly where it matters.
   - `LinePort` (`add_line_port`, `SceneId::LinePort`, `Simulation::line_port`) is a
     transmission-line measurement plane declared by position, signal and reference shapes, and
     physical loop margins. The gap axis is the one along which the signal lies wholly on the
     positive side of the reference. It lowers to the same V line and averaged loop current as
     `MicrostripPortSpec`, for any propagation axis, and returns a `PortProbe`.
     `tests/microstrip_geometry.rs` checks it matches `MicrostripPortSpec` exactly on every
     microstrip preset, and records identical V/I histories when baked and driven.
   - `Mesher::pml_settings` carries CPML settings other than thickness (such as
     `epsilon_r_eff`) into the `DiscreteScene`, so nothing patches `d.pml` after meshing.
2. **Done: lumped_load is the template.**
   - `LumpedLoadSpec` is in metres (trace width, substrate height) plus `f_max_hz`. Its layout
     distances are named constants in metres.
   - `geometry()` declares the whole line in the scene and returns the ids the scenario
     drives and reads:
     - the substrate, ground and trace
     - the launch source with its matched `add_resistor`
     - the termination (`add_resistor` / `add_short`)
     - a `LinePort`
   - `mesher()` is `Mesher::new(f_max).cells_per_wavelength(10)`, which is 40 cells per
     wavelength across the band the reflection is read in. It has PML on every face, and air
     padding only in `z`. `compile()` meshes the scene on that graded grid.
   - The build looks up the source and port by id after baking. No index is written by hand.
   - The grid matches the old one in `x` and `y` (72 × 48, with the launch, port and load on
     the same cells). It is graded in `z`, with coarser air above the line: 29 cells instead
     of 34, and 100k cells in all instead of 117k. Every tolerance holds unchanged.
   - Porting it needed one mesher change. A structure that reaches a domain face now continues
     through the PML on that face: substrates, ground planes, and lines running into an
     absorber.
     - In the PML, the volume and sheet samples are clamped onto the outermost interior cell's
       centre. Clamping onto the face itself would miss shapes ending there, since a shape
       contains its `min` face but not its `max`.
     - Before this, a board declared only over the interior stopped at the PML. The infinite
       reference line then took 3700 steps to decay instead of 770.
     - `UniformScene` scenarios declared their shapes over the whole grid, so they do not
       change, and the golden hashes still match.
3. Port the rest one per commit:
   - **Done: microstrip Z0.**
     - `MicrostripSpec` is in metres: trace width, substrate height, and metal thickness
       (`0` means PEC sheets). It also carries the layout distances, `f_max_hz`,
       `resolution_m`, and the PML cells.
     - The presets take a target resolution, which sets `f_max` and the layout distances as
       before, so their physics is unchanged.
     - Both ports are `LinePort`s. `port_specs`, the index ranges and `grid_size` are gone.
     - Every preset keeps its old `x` and `y` grid exactly. Graded air in `z` saves about 4
       cells, which is 11–12 % of the cells (none for the air line). All tolerances hold.
     - The hand-indexed equivalence test is retired, since its indices no longer exist.
       `tests/microstrip_geometry.rs` now checks each `LinePort` against a hand-indexed
       `MicrostripPortSpec` on the graded grid, both statically and over a driven run.
     - Porting it exposed a rounding bug in the grader. Lengths built from metre coordinates
       carry rounding (`0.0052 - 0.0048 = 0.0004000000000000001`), and a bare `ceil` gave
       such an interval an extra, narrower cell. The neighbours then graded oddly. The grader
       now allows a 1e-9 relative slack (`cells_to_cover`). The `mixed_uniform` golden grid
       lost its six spurious cells (360 → 354 in `x`), and a regression test covers it.
   - **Done: Mesher tidy-up.** Declaring the two scenarios showed where the `Mesher` was
     awkward, so it gained:
     - `pml_axis(axis, cells)` and `padding_axis(axis, below, above)`, so per-axis PML and
       padding no longer need `FaceSpec` struct literals
     - `resolution(h)`: cells `h` wide in the scene's densest material. Elsewhere they are
       graded by refractive index, so every material keeps the same cells per wavelength.
       `resolved(scene)` shows the `cells_per_wavelength` it works out to.

     `f_max` is now only the pulse's bandwidth, and the cell size is said directly. Both
     scenarios mesh to the same grids as before, to within 2e-18 m.
   - **Done: the rest, in one batch.** Each spec is in metres plus `f_max_hz` and
     `resolution_m`. Each has `geometry()` (returning its ids), `mesher()` and `compile()`,
     like the template. Every source, load, port, probe and far-field box is declared in the
     scene.
     - Coupled pairs: the four ports are `LinePort`s. Their loop margin across is half the gap,
       capped at two cells, so the A and B loops still meet at the symmetry plane.
     - Stepped line: `build_thru` meshes the thru reference onto the DUT's own grid with
       `mesh_onto`, so the two runs share every cell, the time step and the port planes. The
       thru keeps the DUT's board width.
     - Patch: the matched launch is a resistor and a source on the same edges. The far field is
       a `FarFieldRegion::Inset` box.
     - Slot: the slot is carved out of a single plate sheet with `remove`. The plate used to be
       four sheets.
     - Planar array: the probe feeds are resistor plus source pairs. The near-field probes are
       `Measure::Electric` points. `page_phased_array_2d` builds from `compile()` too, and sets
       its leaky NTFF decay on the `DiscreteScene`'s far field before baking.
     - Single-ended and differential setups: `SingleEndedPairConfig` and
       `DifferentialPairConfig` share a `MicrostripBoard`. Their probes are
       `Measure::Voltage` across the substrate. `create_single_ended_pair` and
       `create_differential_pair` are gone. The dipole stays a bare `DiscreteScene`.
     - Feeds are centred physically. Several old layouts put an odd-width feed half a cell
       off centre (`(ny - w) / 2`), and centring it adds lines. In the stepped line that cost
       one `y` cell of 175 µm and about 9 % of `dt`.
     - All tolerances hold unchanged. The slot antenna's metrics match the uniform grid's
       exactly.
4. **Done: `UniformScene` is deleted.** `conductor` and `substrate` moved to
   `ec_fdtd_scenarios::materials`. `mesh_onto` stays, since the stepped line's thru reference
   uses it, and so does `MeshGrid::uniform`, its test companion.

5. **Done: the grader no longer shrinks cells below the target.** `subdivide_interval` used
   to take the fewest cells whose ratio-limited profile covers the interval, then scale every
   cell down to fit, the end cells included. The anchor check then tightened the neighbours,
   and the shrink cascaded: a 0.2 mm trace under 0.8 mm of air ended up with 88 µm cells at
   a 200 µm resolution. It now caps the profile's widest cells instead (`cap_to_length`), so
   the end cells keep their targets. `grading_never_shrinks_cells_below_the_resolution` pins
   it.

### 8. Python bindings

**Done.** `ec_fdtd` exposes the physical pipeline (`engine/ec_fdtd_py/src/scene.rs`):

- `Material` and `Shape` constructors, and `ContinuousScene` with `add`/`remove`/`remove_from`,
  `add_port`, `add_resistor`/`add_capacitor`/`add_inductor`/`add_short`, `add_source`,
  `add_probe(region, quantity, axis, reduction)`, `add_line_port` and `add_far_field` (a box,
  or an `int` inset). Every declaration returns a `SceneId` with a `kind` and an `index`.
  Regions are `((x0, y0, z0), (x1, y1, z1))` boxes in metres, or a `Shape`.
- `Mesher` mirrors the Rust builder; each method returns a new `Mesher`. `mesh` returns a
  `(DiscreteScene, MeshReport)`, `grid` a `MeshGrid`, and `mesh_onto` meshes onto a given grid.
- `MeshGrid` has `lines`, `spacing`, `min_spacing`, `pml`, `nearest_line`, `cell_at`. A
  `MeshReport` has `grid`, `warnings`, `trace(id)`, `cells_of(id)` and `snapped(id)`.
- `Simulation.source/probe/port/line_port/far_field(id)` return the baked handles. A wrong
  kind raises `TypeError`, and an id the baked scene never declared raises `KeyError`.
  `ScaledProbe.history()` and `LumpedPort.vi_history()` are in physical units.
- `DiscreteScene` reports its declared feature counts and grid spacing, and
  `set_far_field_decay` makes every declared NTFF box leaky before baking.

`tests/test_continuous_scene.py` covers the API. The two e2e RF smoke tests and all five
examples now declare their geometry physically. The phased-array demo meshes a free-space air
box on whole λ/20 cells and reproduces its old uniform grid and results exactly. The patch demo
gets the same 88×87×37 grid and passing metrics as the Rust scenario.

## Decisions

1. **Python: rename `Setup` to `DiscreteScene`.** This is a clean break, with no deprecated
   alias. `ContinuousScene` followed in phase 8.

2. **Ids are the user-facing key; handles are the runtime value.**
   - A **scene id** (`ShapeId`, `PortId`, `ProbeId`, …) names a declaration. It exists from
     `add()` onwards, and stays the same through meshing, re-meshing with different settings,
     and re-baking.
   - A **handle** (`ProbeHandle`, `SourceHandle`) is a runtime object that owns GPU buffers and
     history. It exists only after a bake, and only for that simulation.
   - With an id you can ask what X is at any stage: `scene.get(id)`, `report.trace(id)`, the
     `DiscreteScene` entries tagged with `id`, and `sim.probe(id)`, which returns the handle.
     A handle can only answer that question for the simulation stage.
   - `bake_simulation` keeps the id → handle table inside `Simulation`.

3. **Labels are optional:** `scene.label(id, "trace")`. Material display colour is optional too,
   with a default derived from the material.

4. **Local refinement lives in the `Mesher`, not in the shape declarations.**
   - The scene holds physics only.
   - The same scene can be meshed several ways, for example for convergence studies.
   - A refinement region doesn't have to be a shape, for example the gap between a trace and
     ground.
   - The API is `Mesher::refine(region, max_step)` and `Mesher::min_cells(region, axis, n)`,
     where the region is an `Aabb` in metres or a `ShapeId`. A `ShapeId` resolves to the
     shape's bounds at mesh time, which covers "at least 3 cells across this trace" without
     repeating its coordinates.

5. **Diagnostics go in a separate `MeshReport`:** `let (discrete, report) = mesher.mesh(&scene)?`.
   - `DiscreteScene` holds only what the bake needs.
   - A hand-built `DiscreteScene` has no mesher, so a report field on it would be empty for
     those.
   - The report holds:
     - snapping warnings, such as a feature's snapped size moving more than 10% from what was
       requested;
     - max-ratio and cells-per-wavelength violations;
     - the anchor sources for every grid line;
     - the per-id traces (item 6);
     - a per-cell owner array, for the owner colour mode and cell picking.

6. **Every id can be traced from continuous to discrete to the GPU.**
   - `report.trace(id)` returns:

     ```rust
     pub struct Trace {
         pub id: Id,
         pub declared_bounds: Aabb,             // metres, from the declaration
         pub cells: IndexBox,                   // cells it touches
         pub owned_cells: usize,                // cells it still owns after painter's order
         pub volume: Option<(f64, f64)>,        // shapes: declared vs discretised (fraction-weighted)
         pub snapped: Option<Aabb>,             // features: the box on grid lines
         pub elements: Vec<Element>,            // PecSheet(i) | Lumped(i) | Source(i) | Probe(i) | FarField(i)
         pub anchors: Vec<(Axis3D, usize)>,     // grid lines this declaration created
     }
     ```

   - Shapes that aren't boxes, such as a cylinder via (an added or subtracted cylinder), trace
     through the cells they own and their volume error, not through a box.
   - The other direction works too:
     - every `DiscreteScene` PEC sheet, lumped element, source and probe records its id;
     - `report.owner(cell)` answers "which declaration won this cell?";
     - re-sampling one cell gives its mixed-material composition, so a per-cell fraction table
       is not stored.
   - On the GPU:
     - a feature id goes to its handle through `sim.probe(id)` / `sim.port(id)`;
     - a shape id goes from its cells, to their edges and faces, to the R/C/L readback
       (`CircuitArrays`).

## Risks

- **The geometry page is the largest port,** at ~2.7k lines with four phases of debug UI built on
  `EntityId` and `Stage`. Phase 4 should go in two steps: the presets and views first, then the
  inspector.
- **`ec_fdtd_3d` gains the geometry modules.** Inside the crate they stay one-way:
  `scene`/`mesher` depend on the solver's types, and nothing in the solver depends on them.
- **The equivalence test in phase 3 is the guarantee** that deleting the old crates changes no
  results. Don't start phase 5 until it passes for every preset.
