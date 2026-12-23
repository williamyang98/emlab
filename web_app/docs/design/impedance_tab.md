# The Impedance Tab

What the Impedance tab of the PCB import page shows, and how its views work together. How the numbers are found is in [2.5D Trace Impedance](./trace_impedance).

**One place on the trace is selected, and every view shows that place.** It can be chosen on the board, on the timeline or in the plot, and the others follow.

| View | Shows | Code in `page/` |
| --- | --- | --- |
| [Board](#the-board) | Where it is | `overlay.rs`, `labels.rs`, `ports.rs` |
| [Timeline](#the-timeline) | What comes before and after it | `timeline.rs` |
| [Plot](#the-plot) | How it compares with the target | `plots.rs` |
| [Field](#the-field) | Why it has that impedance | `field_view.rs`, `details.rs` |

## The colours

They mean the same in every view:

- **Green, red or blue:** a cut that is on target, above it or below it.
- **Pink:** a via.
- **Grey:** not solved yet.

## The board

Everything is drawn where it was calculated, in 2D and 3D.

- **The path is one line from port 1 to port 2**, with a dot for each cut. At a via it goes to the via's middle and down to the other layer, with a dot halfway.
- **A via's outline is the region that its model stands for.** In 3D it is a see-through volume, with the stub in another colour.
- **Vias of other nets only stand out where they were used**: the return vias of the selected via, and the ground vias beside the selected gap.
- **Each section has a label** with its impedance furthest from the target. Where labels would overlap, those off target go first. Once a place is selected only its own label is left, until a click beside the trace, or Esc.

What a click does, the first that fits:

| Click on | Result |
| --- | --- |
| A pad | It becomes a port: first port 1, then port 2, then it starts again. Its net is chosen too, with the partner if it is one of a pair |
| A dot or via of a result | That place is selected |
| Other copper of a net | The net is chosen, and its longest way is taken |

## The timeline

- **It has every cut and via in the order of the path.** Click it, drag along it, or step with the left and right arrow keys.
- **It lines up with the plot below**, unless that is zoomed.
- **A via opens into its parts**, in a row below the bar. They are parts of one model that share a few fields, and not cuts of their own.

## The plot

- **Dashed steps** are the impedance of each place, in the colours of the timeline. A gap has its detour in it.
- **The solid line** is the TDR curve, which needs the whole trace.

They differ at anything short, because the pulse is longer than that. [Stop 6](./trace_impedance#_6-join-it-all) has an example.

## The field

The 2D Cross-Section tab shows the electric field at the selected place. The analysis only keeps the impedance of a cut, so its field is solved again in the background. While dragging, the last field stays until the next one is there. The fields of a via are kept with the result. Its antipad's field is only there to look at, as the model doesn't use it.

## While it is solving

1. **The whole path appears in grey** as soon as Calculate is clicked: a dot for each cut, a circle for each via, and a square for each pad, branch and gap.
2. **Results come in from port 1 on.** Each place gets its colour on the board, the timeline and the plot, and can be selected.
3. **The TDR curve and the S-parameters come last.** Until then, the legend counts the pads, branches and gaps that they wait for.

A cut over a gap first has its impedance without the detour, and changes when the gap is solved.

The page stays responsive because the solving is in the background:

| What | Starts | Runs on |
| --- | --- | --- |
| Cuts and vias | One after the other, along the path | The field solver's worker |
| Pads | At once, up to 4 together | Threads (`background.rs`) |
| Branches and gaps | After the path, up to 4 together | Threads (`background.rs`) |

The browser has no such threads. There, pads, branches and gaps come after the path one at a time, and each blocks the page for up to half a second.

## More than one trace

- **One result is kept for each net or pair**, until another board is loaded. The others are faint on the board, and a click on one switches to it.
- **A result is marked as outdated** if the stackup or the settings change after it. It isn't removed.

The code for this is in `results.rs`.
