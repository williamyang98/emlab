# Design Documents

How the larger pieces of the code work: their parts, the rules they follow and why, without the line-by-line detail.

In source code, the modules a page describes carry an inline annotation such as `// @design(via_3d_optimiser)` (automatically verified by `python -m proofs.run_tests -n designs`). Read the page before changing that code, and update it in the same commit when the behaviour it describes changes.

A page names the functions, types and constants that matter, so that they can be searched for, but not their line numbers. Values that are only tuning stay in the code, next to the reason for them.

## Index

| Page | Code | Summary |
| --- | --- | --- |
| [via_25d_solver](./via_25d_solver) | `engine/via_25d/src/` | What the 2.5D via solver makes of each part of a via, and which solve it comes from, as a walk through one via |
| [via_3d_optimiser](./via_3d_optimiser) | `engine/via_3d/src/optimiser.rs`, `engine/via_design/src/optimise.rs` | How the 3D via optimiser tunes the traces and the via body together from the TDR curve |
| [via_page](./via_page) | `engine/page_via/src/` | How the Via page compares two solvers on one design: when each runs, and which design a result is of |
| [trace_impedance](./trace_impedance) | `engine/pcb_import/src/` | How the impedance along a trace of an imported board is found, as a walk along one trace |
| [pcb_visualisation](./pcb_visualisation) | `engine/ec_fdtd_3d/src/scene/`, `engine/visualiser_ui/src/`, `engine/pcb_import/src/preview3d/` | Architecture of PCB & 3D scene visualisation: `ShapeMeta` layer/net colouring, visual axis scaling, 4× MSAA `SceneComposer`, view-space depth bias, 3D workbench `Search`/`Mesh`/`Layers` docks, and progressive net→role→shape selection |
| [web_workers](./web_workers) | `engine/job_pool`, `engine/workbench_app/job_worker.ts` | How heavy work runs on threads or in Web Workers behind one handle, with errors as results |
