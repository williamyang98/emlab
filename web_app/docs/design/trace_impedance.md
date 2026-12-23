# 2.5D Trace Impedance

How `engine/pcb_import` finds the impedance along a trace, or a pair, of an imported board without simulating it in 3D. It cuts the board across the trace every half millimetre, solves each cut in 2D, puts in a 2.5D model for each via, and multiplies them all together. Code that this page describes carries `@design(trace_impedance)`.

This page is about how it works and what it takes a board to be. How close that is to a 3D simulation, and the corrections that it needed to get there, are in [2.5D Trace Impedance Against 3D](./trace_impedance_accuracy).

## From a net to a profile

```text
net or pair ─► path ─┬─► cuts ─► 2D solutions ─────────┐
                     ├─► vias ─► 2.5D via model ───────┼─► cascade
                     └─► branches, pads, plane gaps ───┘      │
                                                              ▼
                                       TDR curve, S-parameters, sections
```

1. **Path** (`path.rs`, `extract_trace_path`). The net's copper forms a graph (`NetGraph`): traces, also where one ends on the side of another, and the pads, pours and plated holes that join them. The path is the shortest one between [two ends](#where-a-path-ends).
2. **Cuts** (`slicer.rs`, `profile.rs`). The board is cut across the trace every `sample_step_m`, and each cut is solved as an infinitely long line with `electrostatic_2d`.
3. **Vias**. Each is measured on the board and solved with the [2.5D via solver](./via_25d_solver), without its feed lines (`via_only_abcd`).
4. **What a cut can't show**. [Branches and pads](./trace_impedance_accuracy#branches-and-pads-are-open-stubs), the [coupling at a via](./trace_impedance_accuracy#the-two-sides-of-a-pair-couple-at-a-via) and the [return current's way round a gap](./trace_impedance_accuracy#the-return-current-goes-round-a-gap) are solved from the shape of the copper.
5. **Cascade** (`synthesize_profile`). All of these are ABCD matrices, multiplied in the order of the path. That gives the S-parameters and the TDR curve. `PulseResponse` does it for the Via 2.5D page too, so the same path gives the same curve. The pulse is 20 dB down at `f_max_hz`, 20 GHz here, so a via looks shallower than on that page with its default of 40 GHz.

`TraceProfileResults::sections` then joins neighbouring cuts of about the same impedance, which are the labels on the board.

None of this needs the UI. `TraceAnalysis::run` does it all in one go, for tests and Python. The page calls `poll` once per frame instead, which solves the path one place at a time in the background, and up to 4 pads at the same time. `waiting`, `beside` and `partial` say what is still to come and what is there so far.

### How long it takes

The demo board takes 0.2 s, and the pairs of the real board 10 to 20 s. What keeps it down:

- **Cuts that look the same are solved once** (`SliceSignature`, `SliceCache`). This is why the demo is fast. On a real board, what is beside the trace changes all the time, and each cut of a pair takes about 0.16 s.
- **Where the cross-section changes is searched for without solving**, by comparing signatures between two cuts that differ. So an edge is found to 1/16 of the step, and the step can stay long. A change that is gradual, such as a pair that fans out, is put in the middle.
- **Cells are 8 times finer at the corners of the copper only**, where the field peaks. That gives about 0.5 % at the default resolution, for less time than finer cells everywhere.

Branches and pads are about 40 % of the time for the USB pair, and can be turned off (`CrossSectionConfig::branches`).

## Where a path ends

- **`CrossSectionConfig::ends` names the ends**, by pin (`U4.29`) or by part (`U4`), and `net_pins` lists what there is.
- **Without that they are the net's ports**, or else the two pins that are furthest apart. Parts with more than two pins come first, because a resistor or capacitor is more often beside the signal's way than at its end.
- **The second net of a pair goes between the same parts.** It is turned round if its ends were picked in the opposite order (`run_beside`), and the two have to change layers at the same places.
- **`TraceProfileResults::coverage`** says which pins the path connects and how long its branches are, and a caveat repeats it.

## What counts as ground

- **Ground is a list of nets** (`ReferenceNets`). `CrossSectionConfig::reference_nets` names them. By default these are the nets named like ground, and those named like a supply that have a plane, because capacitors tie a supply to ground at these frequencies. A caveat says when that is assumed. They are at 0 V, their vias are return vias, and they make a layer a plane to a via.
- **Planes of other nets float.** Their copper stays, at the voltage where it has no net charge (`TemParameters::with_floating`), and it carries no return current.
- **A net has a plane if its pours on one layer have at least 25 mm² together**, since many boards draw pads and teardrops as pours too.
- **All other copper is held at 0 V** by what drives it.

## How a cut is made

- **Only the trace at the cut's centre is driven.** A serpentine or U-turn crosses the cut again, but the wave is elsewhere on that leg. Driving both legs would make them one wide line of half the impedance. Other legs, and the traces of other nets, are held at 0 V.
- **A pair is cut straight across** (`TraceSpan::pair_at`). The cut goes through the points of the two traces that are level with each other: the line through them is perpendicular to their mean direction, and its middle is the pair's centre line. The closest point on the other trace is not level near a bend, because it stays at the corner. Near a bend two places can be level, and the right one is about as far along both traces.
- **Slanted traces keep their drawn width** (`intersect_trace_cut`). Where a pair fans out, the cut can't be square to both traces. Each trace is then as wide as it is drawn, around the point where the cut crosses its centre line, and the ground beside it is as far away as it is square to the trace. The round end of a stroke doesn't count at a bend.
- **The window has to hold the field and the return current**, see [why it is that large](./trace_impedance_accuracy#the-cuts-have-to-be-given-enough).
- **A cut that can't be solved doesn't end the analysis.** The ones next to it stand for it, and a caveat says how many there were.

## How a via is measured

- **It is as long as it is drilled** (`set_drill`), blind, buried or drilled back, since that decides how long the stub is.
- **A layer counts as a plane if there is ground around this via on it** (`stackup_at`), whatever traces it has elsewhere. `measure_ground_radius_m` gives the clearance there. On the layers where the path leaves the via, that is the clearance of the pour, and the gap beside the traces is measured too.
- **The return vias are where they are on the board**, relative to the via (`return_via_ring`, `RingAngles::Placed`): up to eight for each barrel, closest first, all with the mean of their drill sizes. An even ring instead has no room for them if a trace is in the way.
- **A via with no ground via near it gets one at 2.5 mm** (`MAX_RETURN_VIA_DISTANCE_M`), because the via model needs one, and ground vias further away than that aren't counted. It is the best case, since the real return is further away, so a caveat says that the via's impedance is higher than shown.
- **A via needs two layers of ground.** If fewer have some within 2 mm of it, those with ground anywhere on the board count too, and a caveat says so.
- **There are no cuts inside its antipad** (`Run::clear_of_vias`). They would show a trace over a hole, which reads far too high, and the via's own model has the pad and antipad already. The nearest cut outside stands for that stretch.

## What the page shows

- **Everything is drawn where it was calculated** (`page/overlay.rs`), in 2D and 3D: the path in the colour of its impedance, the region that each via's model stands for (`ViaJumpResult::zone_radius_m`), and gaps on their planes. In 3D a via's region is a see-through volume between the two trace layers, and what is drilled beyond them, the stub, has another colour.
- **Vias of other nets only stand out with the place that they were used for** (`section_vias`), in its colour on the timeline: the return vias of the selected via, and the ground vias beside the selected gap. A cross-section uses none.
- **A gap is a section of its own**, however short: a cut is moved to its middle if none was over it. Its impedance, colour and label have the detour (`PlaneGapResult::z0_ohms`), and so has `share_within`.
- **Each section has a label** with its impedance furthest from the target (`page/labels.rs`). A label that would cover another one is hidden until there is room, sections off target being placed first. The labels of the selected section and of the worst one always show. Once a place is picked, on the board or on the timeline, only its own label is left, with the impedance at that point. A click beside the trace, or Esc, brings the others back.
- **The path is one line from port 1 to port 2** (`path_lines` in `page/overlay.rs`). At a via it goes along the trace to the via's middle, and down to the other layer. The via has a point there, halfway down, which can be clicked like that of a cut.
- **A click on a pad picks a port** (`page/ports.rs`). The first is port 1, the second port 2, and with both picked it starts again. A net with two pins needs one click. It also picks the net, and its partner if the names are those of a pair, whose ports are on the positive net. A pad comes before a cut or via that is under the pointer too. A click on other copper of a net picks only the net, and the ends of its longest way are found. Pads without a part and pin in the files can't be ports.
- **A calculation shows itself as it goes.** The path is known before anything is solved, so it is on the board at once in grey: a dot for each cut (`TraceAnalysis::waiting`), and a circle for each via. From port 1 on, each place gets its colour when its result comes, on the board, on the timeline and in the plot (`TraceAnalysis::partial`). What is there can already be selected. The TDR and the S-parameters need the whole cascade, so they come last, after the pads, branches and gaps (`TraceAnalysis::beside`). Those that aren't solved yet have a grey square on the board, and the legend counts them. A cut over a gap has the impedance without the detour until its gap is solved.
- **Solving never holds up the page for long.** Cuts and vias run on the field solver's worker, and stubs, gaps and the coupling of a via pair on a thread (`background.rs`). The browser has no such thread, so those still block it, for up to half a second each. Meshing stays on the page's thread. Pads need nothing from the path, so they start with it. Branches and gaps use its cross-sections, so they start when it is solved, several at once. They all get the same cross-sections, so the order in which they finish doesn't change a result.
- **The timeline steps through everything that was solved** (`page/timeline.rs`): each cut and each via, from port 1 to port 2, in the order of the cascade. The board, the plots and the details follow it. It can be clicked and dragged, and the left and right arrow keys step. A via gets a least width, so that it can be hit on a long trace. The bar has the distance axis of the plot below it, unless that is zoomed.
- **A via opens into the parts of its cascade** (`via_parts.rs`), in the order that the signal passes them. They are circuit elements that share a few field solutions, and not slices of their own:

  | Part | From |
  | --- | --- |
  | Barrel, one for each dielectric | The field from above, which is the same for each |
  | Pad or inner copper, and stub | The field from the side. The heights whose charge counts as that of the layer (`layer_z_bins`) are marked |
  | Bend | A formula |
  | Coupling between the sides of a pair | The pads and traces of a layer, without a field of the via |

  The antipad's field isn't used by the cascade, and is only there to look at. The fields are kept with the results (`TraceProfileResults::via_fields`).
- **2D Cross-Section shows the field at the timeline's place** (`page/field_view.rs`). Only the impedance of a cut is kept, so its field is solved again, in the background. While dragging, one cut is solved at a time and the last field stays until the next is there. Cuts that look the same share one.
- **The plot has the TDR as its main line, over the impedance of each section** as dashed steps in the colours of the timeline (`page/plots.rs`). A gap in a plane has its impedance with the detour there too.
- **A via has one impedance for its whole cascade** (`ViaJumpResult::z0_ohms`), on the board, on the timeline and in the plot: $\sqrt{L / C}$ of all its parts, read from the ABCD matrix at a low frequency (`ViaNetworkModel::inductance_and_capacitance`). The barrel alone (`core_z_ohms`) is too high, 139 instead of 88 Ω on the KiCad test board, because the pads and planes add capacitance. At 3 GHz a line of this impedance reflects like the full cascade to within 0.012 on all of the built-in vias, and the barrel alone is up to 0.24 off. The TDR goes less far than this number, because the pulse is longer than the via.
- **One result is kept for each net or pair** (`page/results.rs`), until another board is loaded. The panels show that of the chosen nets, and nothing if it isn't calculated yet. On the board the paths of the others are faint, without their vias, gaps and labels, and a click on one switches to it. A changed stackup or sample step marks results as outdated instead of removing them. The target belongs to a trace, so changing it affects only that trace.

## What it leaves out

Losses, coupling along the way to other traces, and parts on the trace: see the [to-do list](../todo/pcb_import). What applies to the board at hand is in `TraceProfileResults::caveats`, which the page shows.
