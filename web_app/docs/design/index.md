# Design Documents

How the larger pieces of the code work: their parts, the rules they follow and why, without the line-by-line detail.

In source code, what a page describes carries an annotation with the name of the page, and of the section if only one is about that code:

```rust
//! @design(solver/via_25d)
//! @design(solver/via_25d#loss-in-the-copper)
```

The section is the same as in the URL of the page. Read it before changing that code, and update it in the same commit when the behaviour it describes changes.

`python -m proofs.run_tests -n designs` checks that each page and section exists, and that each page is listed here and has code that points to it. If the
text of a heading is likely to change, such as one with a number, give it a name of its own: `## 3. Go down the barrel {#go-down-the-barrel}`.

A page names the functions, types and constants that matter, so that they can be searched for, but not their line numbers. Values that are only tuning stay in the code, next to the reason for them.

Pages of the app have no docs of their own, as they explain themselves. [Designing a Page](../guide/designing_a_page) says how.

## Solvers

In `solver/`: which algorithm finds the fields, currents or temperatures, why that one, and how far to trust it. What the equations of 3D FDTD and
2D electrostatics come from is in the [derivations](../derivations/3d_ec_fdtd).

| Page | Code | Summary |
| --- | --- | --- |
| [via_25d](./solver/via_25d) | `engine/via_25d/src/` | What the 2.5D via solver makes of each part of a via, and which solve it comes from, as a walk through one via |
| [planar_mom](./solver/planar_mom) | `engine/planar_mom/src/` | How a line over hatched planes gets its 2D results: one period of the hatch seen from above, what its openings change, and how that compares with 3D |
| [transmission_line](./solver/transmission_line) | `engine/transmission_line_2d/src/`, `engine/transmission_line_3d/src/` | What 2D and 3D give for the same line, and how 3D measures its loss and hatched planes |
| [electrothermal_25d](./solver/electrothermal_25d) | `engine/electrothermal_25d/src/`, `engine/multigrid/src/`, `engine/sparse_cholesky/src/` | How current and heat in sheets of copper become two networks of resistors, and how these are solved: directly, or by multigrid |

## Analyses

In `analysis/`: how the solvers are put to use to answer a question about a board or a design.

| Page | Code | Summary |
| --- | --- | --- |
| [trace_impedance](./analysis/trace_impedance) | `engine/pcb_import/src/` | How the impedance along a trace of an imported board is found, as a walk along one trace |
| [board_power](./analysis/board_power) | `engine/board_power/src/`, `engine/page_pcb/src/power/` | What happens when current flows through an imported board: voltage drop, current in the vias, power and temperature |
| [via_tuning](./analysis/via_tuning) | `engine/via_25d/src/effects.rs`, `engine/via_design/src/optimiser.rs` | What each size of a via does to its TDR, and how to reach a flat one: by hand, or with the optimiser |

## The app

| Page | Code | Summary |
| --- | --- | --- |
| [pcb_visualisation](./pcb_visualisation) | `engine/ec_fdtd_3d/src/scene/`, `engine/visualiser_ui/src/`, `engine/page_pcb/src/preview3d/` | Architecture of PCB & 3D scene visualisation: `ShapeMeta` layer/net colouring, visual axis scaling, 4× MSAA `SceneComposer`, view-space depth bias, 3D workbench `Search`/`Mesh`/`Layers` docks, and progressive net→role→shape selection |
| [web_workers](./web_workers) | `engine/job_pool`, `engine/workbench_app/job_worker.ts` | How heavy work runs on threads or in Web Workers behind one handle, with errors as results |
| [assistant](./assistant) | `engine/app_assistant/src/` | How a new user can ask their own AI model for help with the desktop app, over MCP: what the model reads, how it leads the user or suggests values, and how to try it with an agent |
