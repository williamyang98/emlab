# The Transmission Line Page

How `engine/page_line` shows one line with the results of two solvers: 2D, which takes well under 0.1 s, or up to 0.3 s with hatched
planes, and 3D FDTD, which takes seconds.

It works like the [Via page](./via_page): when a solver runs, which design a result is of, and how the status is
worked out are the same, and shared in `engine/design_runs`. This page says what is different for lines.

## What each solver gives

| | 2D | 3D |
| --- | --- | --- |
| **Impedances, effective εr, delay, L and C** | One value for all frequencies | Over frequency. The table has the middle value |
| **Loss** of the dielectrics | Yes | Yes, over the frequencies of the run |
| **Loss** of the copper | Yes, except for a few shapes | Yes, over the frequencies of the run |
| **S-parameters** of any length | Yes | Over the frequencies of the run |
| **Stitching vias** along the guards | Only the ground that [links them on a hatched plane](#hatched-planes-in-3d). Guards are at ground everywhere | Yes. Without them, the guards float |
| **Broadside traces** | All | Right above each other, with one trace on each layer |
| **Hatched planes** right above and below the traces | [What they change](./planar_mom), on top of the result for solid ones | As openings in the copper |

- **The two aren't the same number.** The effective εr of a microstrip rises with frequency, so 3D reads a few percent
  higher. The Measurements show both over frequency.
- **What a solver can't do is said where its numbers would be**: "n/a" in the table, and the reason under it. 2D goes on
  working for a line that 3D can't do.
- **A setting that only one solver has doesn't outdate the other.** `LineConfig::is_same_in_2d` and
  `LineConfig::for_3d_only` say which those are. 2D works its loss out from the field that it has, so a new
  roughness solves nothing again. 3D simulates the loss, so there it does.

- **The 2D Workbench shows a cut across the line.** It takes the line as endless and the same all along, and says so.
- **A line with a hatched plane also has views from above**, which only show then. A cut can't show a hatch, so that one has
  solid planes and is marked. The strip on top has the steps from its impedance to that with the openings, and the views show
  the charge and the current [behind each step](./planar_mom#look-at-it). They are only solved while the workbench is open, in
  20 to 90 ms, so the Calculator and the search for a size stay as fast.

- **There is no column for a textbook formula.** Few lines have one: no guards, hatches or solder mask on top. 2D
  covers all of those, and is closer. The formula still gives a search its first size, and the 3D Workbench checks a run
  against it.

- **3D simulates a line with loss up to three times**: with all of its loss, with perfect copper, and without any. The
  loss is by how much more the wave fades from one to the next. One run alone isn't enough: the launch also sends waves
  beside the line, and those change how much arrives by up to 40 % of the loss of a microstrip. They are the same in all
  runs. Each takes as long as the first, and there are only as many as there are losses to tell apart. The impedance and
  εr are those of the run without loss, as in 2D. `PulsedRun::alongside` in `engine/ec_fdtd_3d` keeps them in step, so
  that a page only has to know about one.
- **The loss of the copper is measured as squares per metre**, like in 2D: how many squares of its surface the current
  flows through, one after the other. That hardly changes with frequency, so one number is good for any.
- **A run ends before the current in the copper does.** It fades ever more slowly, and cutting it off would show as waves
  in the loss over frequency, of up to 30 %. So `compute_port_spectrum_with_tail` in `engine/rf_math` adds what comes
  after the end, as a straight line.
- **Copper without thickness** has loss in 3D, but not in 2D. The page says so.

How far both are from formulas and measurements is in [Lines and Pairs](../validation/lines).

## S-parameters

- **They are of a line as long as you want, not of the simulated piece.** 3D only simulates some millimetres. Both solvers
  give the impedance, delay and loss of the line, and `LineLoss::s_parameters` in `engine/rf_math` makes the S-parameters from
  those. So the two can be compared, and a longer line takes no longer.
- **Both ports have the target impedance.** The S11 is then how far the design is from its target. A pair has those of its
  differential signal, `Sdd11` and `Sdd21`.
- **S11 and S21 have a plot each**, as one is tens of dB below the other. The worst values beside them are over the
  frequencies that both solvers have.

## How the design is edited

**The left column is the board**: the preset, the kind of line, the list of layers and the drawing of the line from the
side. **The middle column has the sizes**, in a table each for the traces, the copper layers, the hatched planes and the dielectrics.

- **All fields of the middle column line up**, in the tables as in the forms, whatever the width of the window. The tables
  share their columns (`layer_table::SharedColumns`), which end where those of the forms do. A button or a tick goes to the
  right of its field, so that it doesn't push the field out of line.
- **The traces have a row for each layer that has some.** Broadside traces have two. Both layers have the same sizes, so
  only the upper row has fields. The lower one has the offset of its traces from the upper ones.
- **The slope of the sides is one thing with two fields**: the width at the top, and the angle. The grey one follows from the
  other. Editing it makes it the one that stays when the width or the thickness changes. Guards get the same slope, as they
  are etched together.
- **The loss of the copper is below the traces**, as on the Via page: a tick, and the roughness `Rz` of the foil. The
  loss of the dielectrics is in their table.
- **The coplanar guards have a panel, while the line has some.** Its drawing is from above, as their vias can't be told
  from the side. They are switched on in the left column, since they make it another kind of line. "Flood" is beside the
  width that it replaces, and "Vias" beside their pitch.
- **Each copper layer has its own thickness**, in µm. At 0 it is a thin sheet, whose sides have no slope.
- **A plane beside the traces is solid or hatched**, picked in its row. It is a list and not a tick, as more patterns
  may come. Hatched planes get a panel of their own below, with the bars, gaps, angle and shift. The share of copper is
  only shown: a fine and a coarse hatch with the same share have different impedances, so it can't be what is set.
- **Hatched planes that can't work can't be set.** Two of them share their bars, and a pair stays centred:
  `LineConfig::fit_hatches`.
- **A layer has the same number everywhere**, and selecting it in one place selects it in the others.
- **The board is drawn once, large and in 3D**, as on the Via page. It is a short piece of the line. Pointing at a field marks its
  size there. Editing one turns the camera to it and fades the rest, and the camera goes back afterwards: to the end of the
  board for widths, gaps and heights, and to the top for hatches and the spacing of vias.
- **Copper is solid there, and dielectrics can be seen through.** Only a plane above the traces is see-through too, as it
  would hide them. The gear button makes it solid. The solder mask is faint, so that copper under it keeps its colour. On
  the Via page all planes are see-through, or they would hide the barrel. See `Look` in `engine/design_preview`.
- **Each size has a letter there, the same as in its column title.** Dielectric L1 has `H1` and `ER1`. The eye button shows
  numbers in place of letters. Thin layers are drawn thicker than they are, or they couldn't be seen.
- **A click on a layer in the drawing selects it.** Copper under solder mask is selected, not the mask.
- **Lines that only 2D can solve are drawn too**, such as broadside traces with an offset.
- **The presets are drawn as cross-sections**, as they are small, and the kinds of line differ most from the end.

## Finding a size

- **The 🔍 button beside a size finds it for the target impedance**, always in 2D. It solves about ten lines, so it changes
  the design at once. A line under the table says what the size was and is, or that it can't reach the target alone.
- **There is no optimiser**, as one size is enough for a target. The Via page has one because the parts of a via
  depend on each other.
- **Parameter Sweep, in the Measurements, shows what a size or εr does over its whole range**, also to the loss. It
  changes nothing in the design, so it isn't called a search. Its points are solved from coarse to fine, so the shape shows
  early, and kept when only the range changes. It also lists every value that reaches the target, as some curves pass it
  twice.
- **The bar and gap of a hatch are found for both hatched planes at once**, as the two have to fit each other. A pair stays
  centred on the bars or on the openings meanwhile. A hatch only raises the impedance above that of solid copper, so many
  targets are out of its reach.
- **A search on a hatched line can end a little beside its target**, and then says that it is the closest. The impedance jumps
  by up to 0.4 % where a hatch of another size gets other cells, which is less than what 2D is off by.

## Hatched planes in 3D

- **The ports are where there is copper below the trace.** A port measures the voltage from the plane, so over an opening
  the result is wrong: a first try gave 23 Ω, far too low. The hatch slides along the line until a bar passes below the
  middle of the trace at the first port, and the second port goes where that happens again.
- **The hatch between the ports is the same from both ends.** Waves come back from where the hatch ends, so voltage over
  current at one port isn't the impedance. Both ports together give it: `TwoPortNetworkResult::as_symmetric_section`.
- **The ends of the board are solid**, as the absorbing layers continue what is there.
- **Results stop where a period of the hatch is an eighth of a wavelength.** Above that, the plane doesn't act as a uniform
  one, and the line has no single impedance. Solid planes go to higher frequencies, where a microstrip reads up to 4 %
  more. So give both the same `f_max_hz` to compare them in 3D, and read them over the same frequencies with
  `TransmissionLineResults::modes_between`, or use 2D.
- **Openings are filled with what is on the far side of the plane**, as solder mask or adhesive flows in.
- **Vias of guards land on a strip of ground.** It runs along the plane below each row of vias, over the bars and openings. The
  vias are in its middle, and it starts below the edge of the guard that faces the trace, so the hatch below the trace stays as
  it is. 2D has the same strips (`LineConfig::plane_strips_m`). Without a fence there are none.

The code is in `engine/line_design/src/hatch.rs` and `engine/transmission_line_3d/src/hatch.rs`. How 2D does them is on [its own page](./planar_mom).

## The design in code

`LineConfig` in `engine/line_design` is the design that the page, both solvers and Python share. It knows its shape, what
is valid, the formulas and what a search can change. It builds and solves nothing.

- **`transmission_line_2d` and `transmission_line_3d` turn it into their own scenes**, and refuse what they can't do with a
  reason. The page shows that reason.
- **`settings_2d` and `settings_3d` have what only one of them uses.** The margins of a 3D run follow the size of its cells
  unless they are given: `Line3d::run_settings`.
- **`LineConfig::param_symbol` has the letter of a size** for the drawing, the search and the list of what changed. Copper and
  dielectrics have the number of their layer, so the letters stay right when layers are added.
- **Python has the same design.** `examples/demo_line_2d_3d.py` solves one line in both and prints what each gives, and
  `examples/demo_hatched_ground.py` compares solid and hatched planes. See [PCB designs](../python/designs).

## In the code

| File in `engine/page_line/src/` | What it has |
| --- | --- |
| `lib.rs` | The page, its tabs, and what each shows |
| `designer.rs` | The left column with the 3D drawing, both meshers, and which size is shown |
| `hatch_view.rs`, `hatch_steps.rs`, `hatch_canvas.rs` | The 2D Workbench of a hatched line: its panels, the numbers of its steps, and the view from above |
| `designer/tables.rs` | The tables of the traces, copper layers, hatched planes and dielectrics, and the search buttons |
| `designer/guard.rs` | The panel of the guards, with their drawing |
| `calculator.rs` | The table with both results, and the buttons of a 3D run |
| `measurements.rs`, `size_curve.rs` | The plots, and the solves behind the curve of one size. The second draws nothing |
| `s_parameters.rs` | The S-parameters of both solvers |
| `size_search.rs` | Finds one size for a target. Draws nothing |
| `quick.rs`, `fdtd.rs` | How 2D and 3D start, for `design_runs`. `fdtd.rs` also has the checks of a run |
| `goals.rs` | The targets, and what a curve can show |

What the forms of both pages are made of is in `engine/visualiser_ui/src/ui/`:

| File | What it has |
| --- | --- |
| `layer_table.rs` | The rows and columns of a table, titles with units, the cells with numbers, and the whole table of the dielectrics |
| `cells.rs` | The cells of the panels under the tables, and the loss of the copper |
| `sketch.rs` | The small drawings with letters |
| `spotlight.rs` | Which size is being edited or pointed at |

The large drawing has two parts:

- **What is drawn** is `Line3d::preview` in `engine/transmission_line_3d/src/preview.rs`, which draws nothing itself. Its
  board is made by the same code as that of a 3D run, so the two can't differ. A hatch is one repeating pattern there
  instead of an opening at a time, so a fine one is as fast to draw.
- **How it is drawn** is in `engine/design_preview`, which the Via page also uses. See
  [the viewers](./pcb_visualisation#three-3d-viewers).

The presets are drawn by `paint_stackup_diagram` in `engine/pcb_stackup/src/ui.rs`.

Tests in `designer/tests.rs` drive the controls without a window or a GPU, and `tests/page.rs` the whole page.
