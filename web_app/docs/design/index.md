# Design Documents

How the larger pieces of the code work: their parts, the rules they follow and why, without the line-by-line detail.

In source code, the modules a page describes carry an inline annotation such as `// @design(via_tuning)` (automatically verified by `python -m proofs.run_tests -n designs`). Read the page before changing that code, and update it in the same commit when the behaviour it describes changes.

A page names the functions, types and constants that matter, so that they can be searched for, but not their line numbers. Values that are only tuning stay in the code, next to the reason for them.

Pages of the app have no docs of their own, as they explain themselves. [Designing a Page](../guide/designing_a_page) says how.

## Index

| Page | Code | Summary |
| --- | --- | --- |
| [via_25d_solver](./via_25d_solver) | `engine/via_25d/src/` | What the 2.5D via solver makes of each part of a via, and which solve it comes from, as a walk through one via |
| [via_tuning](./via_tuning) | `engine/via_25d/src/effects.rs`, `engine/via_design/src/optimiser.rs` | What each size of a via does to its TDR, and how to reach a flat one: by hand, or with the optimiser |
| [line_solvers](./line_solvers) | `engine/transmission_line_2d/src/`, `engine/transmission_line_3d/src/` | What 2D and 3D give for the same line, and how 3D measures its loss and hatched planes |
| [planar_mom](./planar_mom) | `engine/planar_mom/src/` | How a line over hatched planes gets its 2D results: one period of the hatch seen from above, what its openings change, and how that compares with 3D |
| [trace_impedance](./trace_impedance) | `engine/pcb_import/src/` | How the impedance along a trace of an imported board is found, as a walk along one trace |
| [electrothermal_25d](./electrothermal_25d) | `engine/electrothermal_25d/src/`, `engine/multigrid/src/`, `engine/sparse_cholesky/src/` | How current and heat in sheets of copper become two networks of resistors, and how these are solved: directly, or by multigrid |
| [board_power](./board_power) | `engine/board_power/src/`, `engine/page_pcb/src/power/` | What happens when current flows through an imported board: voltage drop, current in the vias, power and temperature |
| [pcb_visualisation](./pcb_visualisation) | `engine/ec_fdtd_3d/src/scene/`, `engine/visualiser_ui/src/`, `engine/page_pcb/src/preview3d/` | Architecture of PCB & 3D scene visualisation: `ShapeMeta` layer/net colouring, visual axis scaling, 4× MSAA `SceneComposer`, view-space depth bias, 3D workbench `Search`/`Mesh`/`Layers` docks, and progressive net→role→shape selection |
| [web_workers](./web_workers) | `engine/job_pool`, `engine/workbench_app/job_worker.ts` | How heavy work runs on threads or in Web Workers behind one handle, with errors as results |
| [assistant](./assistant) | `engine/app_assistant/src/` | How a new user can ask their own AI model for help with the desktop app, over MCP: what the model reads, how it leads the user or suggests values, and how to try it with an agent |
