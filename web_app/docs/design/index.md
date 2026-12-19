# Design Documents

How the larger pieces of the code work: their parts, the rules they follow and why, without the line-by-line detail.

In source code, the modules a page describes carry an inline annotation such as `// @design(via_3d_optimiser)` (automatically verified by `python -m proofs.run_tests -n designs`). Read the page before changing that code, and update it in the same commit when the behaviour it describes changes.

A page names the functions, types and constants that matter, so that they can be searched for, but not their line numbers. Values that are only tuning stay in the code, next to the reason for them.

## Index

| Page | Code | Summary |
| --- | --- | --- |
| [via_3d_optimiser](./via_3d_optimiser) | `engine/via_3d/src/optimiser.rs` | How the 3D via optimiser tunes the traces and the via body together from the TDR curve |
