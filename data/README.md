# Boards and curves to test with

What the tests compare our solvers with. How close they are, and which cases are still missing, is in
`web_app/docs/validation/`. The files are grouped by where the expected result comes from.

| Folder | The board | Compared with | Contents |
| --- | --- | --- | --- |
| `boards/` | Real layouts | Their own KiCad files, formulas or our 3D solver | `olimex_esp32_poe_m2`: ESP32 board with USB and Ethernet pairs. `via_2_layer_differential`: a pair with vias, from KiCad |
| `simulated/` | Made up | Saved 3D curves, of our solver or someone else's | `trace_3d`: ours, for `engine/board_scenarios/src/traces.rs`, which also says how to make them again. `impedora_vias`: twelve vias by Impedora. `cst_meshed_plane`: a trace over a hatched plane, from a paper |
| `measured/` | Real layouts | Measurements by others | `antmicro_si_board`: S-parameters of an open stub. `okayama_flex_board`: impedance of a pair over a hatched plane, from a thesis. `ti_inverted_f` and `ti_meandered_inverted_f`: S11 of two 2.4 GHz antennas, from application reports |
| `raw/` | | | Downloads. Ignored by git, and no test needs it. |

Boards that we make up in code have no files here.

## Adding a measured board

1. **Check the licence first.** It has to let us share the files again. Converting a file doesn't change its licence. That
   rules out the IEEE 802.3 channels (only for work on the standard) and the SI/PI database of the TUHH (no sharing).
2. **Check that there is a layout, a stackup and a measurement**, all of the same board. Without a layout there is nothing
   to solve.
3. Add the source to `fetch.py`, with its commit and hash, and run `python data/fetch.py`.
4. Write a `convert.py` beside the cases. Keep Gerber files as they are. If there are only drawings, make a KiCad board
   from a table of their dimensions. Measurements become Touchstone files, with nothing smoothed or taken out: a
   correction belongs in the test, where it can be seen.
5. Commit the converted files with the licence and a README like that of `measured/antmicro_si_board`.

The README has to spare others from reading the paper:

- What was measured, with a drawing, and where the measurement starts and ends
- For each row of the stackup, if it is **measured**, **nominal** or **assumed by us**
- What we know, what we only conclude, and what we don't know
- What the case can test, and what it can't
- The original link, commit and licence, and what we changed

How much a solver may differ is up to the test, not the data.

Simulations by others need the same, in `simulated/`: `impedora_vias` is an example.

## Quoting numbers from a paper

Most papers can't be shared again, but their dimensions and results can be quoted with their source. Then only the numbers
are here, in a JSON file, and never the PDF, its figures or its text. `simulated/cst_meshed_plane` and
`measured/okayama_flex_board` are examples, and so are `measured/ti_inverted_f` and `measured/ti_meandered_inverted_f`. On top of what every README has, theirs say:

- The authors, title, year and link, and the figure or table that each number is from
- Which numbers were printed, and which we **read off a figure**, and how exactly it can be read
- Which numbers are not in the paper but **worked out by us** from it, with the script that does it

The test shows the source beside its results.
