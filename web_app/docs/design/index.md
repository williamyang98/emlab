# Design Documents

How the larger pieces of the code work: their parts, the rules they follow and why, without the line-by-line detail.

In source code, the modules a page describes carry an inline annotation such as `// @design(via_3d_optimiser)` (automatically verified by `python -m proofs.run_tests -n designs`). Read the page before changing that code, and update it in the same commit when the behaviour it describes changes.

A page names the functions, types and constants that matter, so that they can be searched for, but not their line numbers. Values that are only tuning stay in the code, next to the reason for them.

## Index

| Page | Code | Summary |
| --- | --- | --- |
| [via_25d_solver](./via_25d_solver) | `engine/via_25d/src/` | How the 2.5D via solver combines 2D electrostatic slices, excess-capacitance de-embedding, parallel-plate $Z_{\text{pp}}$, and ABCD cascades |
| [via_3d_optimiser](./via_3d_optimiser) | `engine/via_3d/src/optimiser.rs` | How the 3D via optimiser tunes the traces and the via body together from the TDR curve |
| [pcb_visualisation](./pcb_visualisation) | `engine/ec_fdtd_3d/src/scene/`, `engine/visualiser_ui/src/` | Planned cleanup for PCB net/layer/colour metadata, Yee/CSG highlighting without greedy PEC strip clutter, and visual axis scaling |
