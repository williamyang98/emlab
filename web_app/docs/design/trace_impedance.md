# Trace Impedance of an Imported Board

How `engine/pcb_import/src/profile.rs`, `slicer.rs` and `path.rs` find the impedance along a trace, or a pair, of an imported board in well under a second. Code that this page describes carries `@design(trace_impedance)`.

## From a net to a profile

1. **Path** (`extract_trace_path`). The net's traces and plated holes form a graph. The path is the shortest one between its ports, or between its leftmost and rightmost ends if it has none. Branches are left out, with a caveat. The second net of a pair is turned round if its ends were picked in the opposite order (`run_beside`), and the two have to change layers at the same places.
2. **Cuts** (`TraceAnalysis`). The board is cut across the trace every `sample_step_m`, and each cut is solved as an infinitely long line with `electrostatic_2d`. Cuts that look the same (`SliceSignature`) are solved once.
3. **Vias**. Each is measured on the board and solved with the [2.5D via solver](./via_25d_solver), without its feed lines (`via_only_abcd`). The drilled layers and a backdrill are kept (`set_drill`), since they decide how long the stub is. The return vias become an even ring at their mean distance.
4. **Cascade** (`synthesize_profile`). Traces and vias are multiplied together as ABCD matrices, which gives the S-parameters and the TDR curve. `PulseResponse` does that for the Via 2.5D page too, so the same path gives the same curve. The pulse is 20 dB down at `f_max_hz`, 20 GHz here, so a via looks shallower than on that page with its default of 40 GHz.

`TraceProfileResults::sections` then joins neighbouring cuts of about the same impedance, which is the list on the page.

`TraceAnalysis::run` does it all in one go. The page calls `poll` once per frame instead: it solves one new cut at a time, and vias in the background.

## Rules for a cut

- **Only the trace at the cut's centre is driven.** A serpentine or U-turn crosses the cut again, but the wave is elsewhere on that leg. Driving both legs would make them one wide line of half the impedance. Other legs, and the traces of other nets, are held at 0 V.
- **The window has to hold the return current.** Over a gap in the plane it runs in the plane's edges, far beside the trace. The default `half_width_m` of 4 mm is enough for the 4 mm wide gap in the demo board, where 2 mm reads 10 % too high.
- **Cells are 8 times finer at the corners of the copper**, where the field peaks. That gives about 0.5 % at the default resolution, for less time than finer cells everywhere.

## Rules along the trace

- **No cuts inside the antipad of a via on the path** (`Run::clear_of_vias`). They would show a trace over a hole, which reads far too high, and the via's own model has the pad and antipad already. The nearest cut outside stands for that stretch.
- **Where the cross-section changes is searched for** between two cuts that differ, by comparing signatures without solving. So the edge of a plane gap is found to 1/16 of the step. A change that is gradual, such as a pair that fans out, is put in the middle.
- **A cut that can't be solved doesn't end the analysis.** The ones next to it stand for it, and a caveat says how many there were.

## What it leaves out

Losses, coupling along the way to other traces, and the ends of the trace: see the [to-do list](../todo/pcb_import). What applies to the board at hand is in `TraceProfileResults::caveats`, which the page shows.
