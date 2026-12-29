# The Via Page

How `engine/page_via` shows one via with the results of two solvers: [2.5D](./via_25d_solver), which takes a fraction of a
second, and 3D FDTD, which takes many seconds. Each had a page of its own before, with its own copy of the design, so
comparing them meant copying the design over.

A comparison is needed. For the first via that the page shows, the worst $S_{11}$ is −9.4 dB in 2.5D and −16.2 dB in 3D.

## How the design is edited

The middle column has three tables, and a panel each for the return vias and the via fence. The signal via is part of
the table of the copper layers.

- **The traces have a row each**, with their width, the gap of a pair and the gap to the pour. Grey values of the Out
  trace follow the In trace. Editing a value makes it the trace's own, and ⟲ gives up its gaps again. The columns are
  only there for a pair and for poured layers. Which layers have a trace or pour is chosen in the next table.
- **The loss of the copper is below the traces**, where most of it is lost: a tick, and the roughness `Rz` of the foil.
  [2.5D](./via_25d_solver#loss-in-the-copper) has it for the traces, and [3D](../derivations/3d_ec_fdtd#copper-loss) for
  all copper. [They agree](../validation/vias#loss-of-the-copper). It makes a 3D run take 5 to 30 % longer.

- **Copper layers and dielectrics have a table each.** They share only their thickness. Layers have the numbers of the
  list on the left: copper is L0, L2 and so on, with the dielectrics between them. Selecting a layer in one place selects
  it in the other.
- **A dielectric has its εr and loss tangent**, both at 10 GHz. Picking a material sets both, and other numbers than
  those of a [material](#materials) are "Custom". An empty loss tangent means no loss. More than fits the εr can't be
  set, see `rf_math::max_loss_tangent`.
- **Each copper layer has its own antipad and pad, or those of the Default row** at the top of the table. Grey values
  follow that row. Editing a value makes it the layer's own, in full colour, and ⟲ gives it up again. The checkbox of
  the Default row is for unused pads: those on layers that the via passes without a trace.
- **Antipad and gap are the same thing.** The gap is from the copper of the via on that layer: the pad, or the barrel
  where there is no pad. Edit either.
- **A pair can have one slot instead of two round antipads.** Each layer has its shape in the
  table, or follows the Default row. A slot is as wide as the antipad of its layer, and return vias keep out of it.
- **A pad can't be left out** where a trace joins the via or the barrel ends. Its diameter can still be the layer's own.
- **The signal via has no panel of its own**, as its pads and antipads belong to the layers. Its drawing is beside their
  rows, with both vias of a pair, and the drill is set below them: diameter, pitch of a pair, ends and backdrills. The
  ends can also be dragged in the drawing.
- **Da and Dp in the drawing are of the layer in use**, or else of the first one that follows the Default row. They are
  left out in a narrow window; the titles of the columns have them too.
- **The drawings and diagrams aren't to scale.** They say what is there and what a symbol
  measures. The sizes are in the 3D preview: pointing at a field marks its size there, and editing it turns the camera
  to it.
- **Sizes that can't be made together are outlined**, with the reason on hover. The rules are in
  `ViaConfig::size_problems`, without the app.
- **All round sizes are diameters**, as on a drill list. The distance of the return vias is from centre to centre.

### Materials

The loss tangents are in `DielectricPreset::loss_tangent`, in `engine/pcb_stackup/src/model.rs`:

| Material | tan δ at about 10 GHz | From |
| --- | ---: | --- |
| FR-4 | 0.020 | Typical. It is about 0.015 to 0.025 |
| RO4350B | 0.0037 | [Data sheet](https://rogerscorp.com/advanced-electronics-solutions/ro4000-series-laminates/ro4350b-laminates) |
| RO4003C | 0.0027 | [Data sheet](https://www.rogerscorp.com/advanced-electronics-solutions/ro4000-series-laminates/ro4003c-laminates) |
| Megtron 6 | 0.004 | [Data sheet](https://industrial.panasonic.com/ww/products/pt/megtron/megtron6), at 12 GHz |
| Polyimide | 0.003 | [Data sheet](https://insulectro.com/wp-content/uploads/2025/04/Pyralux-AP-Laminate-Data-Sheet-2-25.pdf) of Pyralux AP |
| Solder mask | 0.020 | [Taiyo](https://www.taiyo-hd.co.jp/_cms/wp-content/uploads/2016/02/nepcon2015_8.pdf), for usual ones at 1 GHz |

- **The presets have the loss of FR-4 and of smooth copper**, and a layer that you add has that of its material.
- **A via that is compared with someone else's lossless results has none**, such as `ViaConfig::coax_4layer`. Nor has
  one of an imported board, as [its traces have none yet](../todo/pcb_import).

## The design in code

`ViaConfig` in `engine/via_design/src/config.rs` is the design that the page, both solvers, the optimiser, the importer of
boards and Python share.

- **`layers` has what single layers have of their own**: an antipad, its shape, a pad, or the diameter of the pad. All
  others follow `antipad_diameter_m`, `antipad_shape`, `unused_pads` and `pad_diameter_m`. Ask for `antipad_diameter_at` or `pad_diameter_at` of
  a layer instead of reading the fields.
- **`exit_trace_width`, `exit_trace_gap_m` and `pour.exit_trace_gap_m` are of the Out trace**, and `None` means as at
  the entry. Ask for `trace_width_at`, `trace_gap_at` or `coplanar_gap_at` of an end instead of reading the fields.
- **Tuning the In gap with its button tunes the Out gap too** as long as that follows. In the Optimiser each trace has a
  tick, and the one without stays as it is.
- **A layer's number is its index in `stackup.layers`**, also in `entry_layer`, `exit_layer` and the spans of drills.
- **What is set for a layer moves with it** when layers are added, moved or removed. The list of layers reports each of
  these as a `LayerEdit`, and `ViaConfig::follow_layers` applies it.
- **The diameter of an antipad is kept, not the gap.** With the gap, removing a pad would also shrink the antipad, so
  you couldn't see the effect of the pad alone.

## When a solver runs

| | 2.5D | 3D |
| --- | --- | --- |
| **Runs** | After every edit, in the background. If you edit faster than it solves, only the newest design is solved | When you ask. It goes on whichever tab shows |
| **Is made** | With the page | When it is first needed, so the page opens sooner, and 2.5D works where 3D can't |
| **Old results** | Are replaced | Stay, in grey, with what has changed since, and a button to restore that design |

2.5D has no button, although the [style guide](../guide/egui_style_guide#_5-explicit-run-dirty-state-feedback) prefers
one for a calculation. With two buttons, you would have to press both to compare. It takes 50 to 180 ms after an edit in a
browser, measured on a computer with 16 threads.

## Which design a result is of

- **Results are found by their design.** Going back to an older design by hand finds its 3D results again, also those of
  the optimiser. The last 32 are kept.
- **Each solver has its own settings.** Its cells don't outdate the other: `ViaConfig::with_3d_settings_of` says which are
  only for 3D.
- **The table and the plots never mix designs without saying so.** `Status` works out in one place whether each result
  fits the design, and the title bar shows it.

## The 2.5D Workbench

The circuit of the via is above the fields that its values come from. The [solver's page](./via_25d_solver) explains the
circuit.

- **A click on a part opens its field** and marks the heights that its value stands for. The panel at the top right
  shows how the value was worked out, which sizes move it, and [where it shows in the TDR](./via_tuning#where-a-part-shows).
  ← and → step through the parts, and `Esc` clears the selection.
- **The field across a trace is solved when it is first looked at**, as 2.5D only keeps its impedance and speed. The
  field from before stays until then. A trace on the bottom layer is solved turned over, and a chip says so.
- **A bend has no field.** Its value is from a formula, which the panel shows.
- **What the sizes do is measured when a part is first selected.** That solves the via again for each size, which takes
  about two seconds, so it doesn't run after every edit.
- **A part stays selected when the design changes**, if the new circuit has it too.

## The optimiser

- **The Optimiser has a choice of the solver**, as every run of it needs the same one. The Calculator has no such choice, as
  it would hide that the two disagree.
- **It has one form for both.** What is ticked, the ranges and the target stay when you choose the other
  solver, and each keeps its own runs. In 2.5D the form only leaves out the first guess and the finer-mesh check, which
  [the optimiser](./via_tuning#in-2-5d-and-in-3d) makes only for 3D.
- **The 🔍 button beside a size tunes that one alone**, for the impedance of the ports. It is always 2.5D, which takes about
  a second at most. For 3D, tick only that size in the Optimiser. Its runs are in the Optimiser under 2.5D, in place of
  those before.
- **One size changes the design at once, unless you edited it meanwhile.** Several wait in the Optimiser until you apply
  them. A line under the impedance says what the size was and is, and whether it can reach the target alone.
- **A dielectric constant has no button.** You pick a material, and can't have any number.
- **3D does one thing at a time.** The optimiser is a *job* of `FdtdDriver`: it runs other designs than the page's,
  can be paused between two of them, and ends with Reset. The one in 2.5D can run beside it.
- **A saved run can be looked at** in the Measurements and workbenches, in place of the design, until the design is edited.
  Only its results are saved, so the 3D fields stay those of the last run.

## In the code

| File in `engine/page_via/src/` | What it has |
| --- | --- |
| `lib.rs` | The page, its tabs, and what each shows |
| `calculator.rs` | The design, and the table with both results |
| `cuts.rs` | What 2.5D solves for the design as it is edited. Draws nothing |
| `workbench_25d.rs` | The 2.5D Workbench: which field shows, and the panel with the selected part |
| `circuit_strip.rs` | The circuit, which can be clicked and stepped through |
| `part_fields.rs` | The fields across the traces and what the sizes do, worked out when they are looked at. Draws nothing |
| `fdtd.rs`, `run_summary.rs` | What 3D runs for the design, and the checks of a run |
| `optimisers.rs` | Starts one run of either optimiser after the other. Draws nothing |
| `optimiser_tab.rs` | The Optimiser with its choice of the solver, the buttons for one size, and the runs that are looked at |
| `optimiser.rs` | The form of the Optimiser, its table and graphs |
| `optimiser_runs.rs` | The optimiser of one solver, with its runs. Draws nothing |

What this page shares with the [Transmission Line page](./line_page) is in `engine/design_runs`. It knows neither vias nor lines: each
page says how its solvers start, and when two designs give the same.

| File in `engine/design_runs/src/` | What it has |
| --- | --- |
| `following.rs` | The results of a quick solver that follow the design. Draws nothing |
| `fdtd.rs` | The 3D run, the results of those before, and jobs of several runs |
| `lazy_3d.rs` | Makes 3D once it is needed, and says why it couldn't |
| `status.rs` | Whether the results fit the design. Draws nothing |

The fields are in `engine/via_design/src/ui/`: `tables.rs` has the tables, `drawing.rs` the via beside the
copper layers, `layers.rs` the fields of the drill and the panels, `form.rs` the button that tunes a size, and `diagrams.rs`
the diagrams. The rows, cells and drawings themselves are [shared with the other page](./line_page#in-the-code). Tests
drive them without a window or a GPU.

The 3D Workbench has the shell of the other 3D pages, and the page draws the other tabs. Both show the same bar, through
`OtherParts` in `engine/visualiser_ui/src/ui/view_bar.rs`.

The rows and plots come from `ViaMeasurements` in `engine/via_design/src/measurements.rs`, which takes the results of
either solver and is tested without the app. `via_25d` and `via_3d` have the solvers and nothing of the page.
