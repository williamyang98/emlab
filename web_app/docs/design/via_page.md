# The Via Page

How `engine/page_via` shows one via with the results of two solvers: [2.5D](./via_25d_solver), which takes a fraction of a
second, and 3D FDTD, which takes many seconds. Each had a page of its own before, with its own copy of the design, so
comparing them meant copying the design over.

A comparison is needed. For the first via that the page shows, the worst $S_{11}$ is −8.5 dB in 2.5D and −17.1 dB in 3D.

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

- **Results are found by their design.** Going back to an older design by hand finds its 3D results again, also those of a
  search or the optimiser. The last 32 are kept.
- **Each solver has its own settings.** Its cells don't outdate the other: `ViaConfig::with_3d_settings_of` says which are
  only for 3D.
- **The table and the plots never mix designs without saying so.** `Status` works out in one place whether each result
  fits the design, and the title bar shows it.

## Searches and optimisers

- **Each has a choice of the solver**, as every run of a search needs the same one. The Calculator has no such choice, as
  it would hide that the two disagree.
- **The Optimiser has one form for both.** What is ticked, the ranges and the target stay when you choose the other
  solver, and each keeps its own runs. In 2.5D the form only leaves out the first guess and the finer-mesh check, which
  [the optimiser](./via_optimiser) makes only for 3D.
- **3D does one thing at a time.** A search or optimiser is a *job* of `FdtdDriver`: it runs other designs than the page's,
  can be paused between two of them, and ends with Reset. A 2.5D search can run beside it.
- **A search makes its best run the design, unless you edited it meanwhile.** The optimiser waits until you apply a result.
- **A saved run can be looked at** in the Measurements and workbenches, in place of the design, until the design is edited.
  Only its results are saved, so the 3D fields stay those of the last run.

## In the code

| File in `engine/page_via/src/` | What it has |
| --- | --- |
| `lib.rs` | The page, its tabs, and what each shows |
| `calculator.rs` | The design, and the table with both results |
| `status.rs` | Whether the results fit the design. Draws nothing |
| `cuts.rs` | The 2.5D results that follow the design. Draws nothing |
| `fdtd.rs`, `run_summary.rs` | The 3D run, the results of those before, and the checks of a run |
| `searches.rs` | Starts one run of a search or optimiser after the other. Draws nothing |
| `search_tabs.rs` | Both tabs, and the runs that are looked at |
| `optimiser.rs` | The form of the Optimiser, its table and graphs |
| `optimiser_runs.rs` | The optimiser of one solver, with its runs. Draws nothing |

The 3D Workbench has the shell of the other 3D pages, and the page draws the other tabs. Both show the same bar, through
`OtherParts` in `engine/visualiser_ui/src/ui/view_bar.rs`.

The rows and plots come from `ViaMeasurements` in `engine/via_design/src/measurements.rs`, which takes the results of
either solver and is tested without the app. `via_25d` and `via_3d` have the solvers and nothing of the page.
