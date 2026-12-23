# Trace Impedance of an Imported Board

How `engine/pcb_import/src/profile.rs`, `slicer.rs` and `path.rs` find the impedance along a trace, or a pair, of an imported board in well under a second. Code that this page describes carries `@design(trace_impedance)`.

## From a net to a profile

1. **Path** (`extract_trace_path`). The net's copper forms a graph (`NetGraph`): traces, also where one ends on the side of another, and the pads, pours and plated holes that join them. The path is the shortest one between two ends. `CrossSectionConfig::ends` names them, by pin (`U4.29`) or by part (`U4`), and `net_pins` lists what there is. Without that they are the net's ports, or else the two pins that are furthest apart, where parts with more than two pins come first because a resistor or capacitor is more often beside the signal's way than at its end. The second net of a pair goes between the same parts. `TraceProfileResults::coverage` says which pins the path connects and which branches it leaves out, and a caveat repeats it. The second net of a pair is turned round if its ends were picked in the opposite order (`run_beside`), and the two have to change layers at the same places.
2. **Cuts** (`TraceAnalysis`). The board is cut across the trace every `sample_step_m`, and each cut is solved as an infinitely long line with `electrostatic_2d`. Cuts that look the same (`SliceSignature`) are solved once.
3. **Vias**. Each is measured on the board and solved with the [2.5D via solver](./via_25d_solver), without its feed lines (`via_only_abcd`). The drilled layers and a backdrill are kept (`set_drill`), since they decide how long the stub is. A layer counts as a plane if there is ground around this via on it (`stackup_at`), whatever traces it has elsewhere, and `measure_ground_radius_m` gives the clearance there. On the layers where the path leaves the via, that is the clearance of the pour, and the gap beside the traces is measured too. The return vias are modelled where they are on the board, relative to the via (`return_via_ring`, `RingAngles::Placed`): up to eight for each barrel, closest first, all with the mean of their drill sizes.
4. **Cascade** (`synthesize_profile`). Traces and vias are multiplied together as ABCD matrices, which gives the S-parameters and the TDR curve. `PulseResponse` does that for the Via 2.5D page too, so the same path gives the same curve. The pulse is 20 dB down at `f_max_hz`, 20 GHz here, so a via looks shallower than on that page with its default of 40 GHz.

`TraceProfileResults::sections` then joins neighbouring cuts of about the same impedance, which is the list on the page.

`TraceAnalysis::run` does it all in one go. The page calls `poll` once per frame instead: it solves one new cut at a time, and vias in the background.

## Rules for a cut

- **Only the trace at the cut's centre is driven.** A serpentine or U-turn crosses the cut again, but the wave is elsewhere on that leg. Driving both legs would make them one wide line of half the impedance. Other legs, and the traces of other nets, are held at 0 V.
- **Ground is a list of nets** (`ReferenceNets`). `CrossSectionConfig::reference_nets` names them. By default these are the nets named like ground, and those named like a supply that have a plane, because capacitors tie a supply to ground at these frequencies. A caveat says when that is assumed. They are at 0 V, their vias are return vias, and they make a layer a plane to a via.
- **Planes of other nets float.** Their copper stays, at the voltage where it has no net charge (`TemParameters::with_floating`), and it carries no return current. A net has a plane if its pours on one layer have at least 25 mm² together, since many boards draw pads and teardrops as pours too. All other copper is held at 0 V by what drives it.
- **The window has to hold the return current.** Over a gap in the plane it runs in the plane's edges, far beside the trace. The default `half_width_m` of 4 mm is enough for the 4 mm wide gap in the demo board, where 2 mm reads 10 % too high.
- **Cells are 8 times finer at the corners of the copper**, where the field peaks. That gives about 0.5 % at the default resolution, for less time than finer cells everywhere.

## Rules along the trace

- **A pair is cut straight across** (`TraceSpan::pair_at`). The cut goes through the points of the two traces that are level with each other: the line through them is perpendicular to their mean direction, and its middle is the pair's centre line. The closest point on the other trace is not level near a bend, because it stays at the corner. Near a bend two places can be level, and the right one is about as far along both traces.
- **Slanted traces keep their drawn width** (`intersect_trace_cut`). Where a pair fans out, the cut can't be square to both traces. Each trace is then as wide as it is drawn, around the point where the cut crosses its centre line, and the ground beside it is as far away as it is square to the trace. The round end of a stroke doesn't count at a bend. Pads, and traces that are drawn as polygons, are taken as the cut finds them.
- **A via with no ground via near it gets one at 2.5 mm** (`MAX_RETURN_VIA_DISTANCE_M`), because the via model needs one, and ground vias further away than that aren't counted. It is the best case, since the real return is further away, so a caveat says that the via's impedance is higher than shown.
- **A via needs two layers of ground.** If fewer have some within 2 mm of it, those with ground anywhere on the board count too, and a caveat says so.
- **No cuts inside the antipad of a via on the path** (`Run::clear_of_vias`). They would show a trace over a hole, which reads far too high, and the via's own model has the pad and antipad already. The nearest cut outside stands for that stretch. The page draws this region around the vias, and rings the return vias that the model counts (`ViaJumpResult::zone_radius_m`, `return_vias`). In 3D it is a see-through volume between the two trace layers, and what is drilled beyond them, the stub, has another colour (`page/overlay.rs`).
- **Each section has a label** with its impedance furthest from the target (`page/labels.rs`). A label that would cover another one is hidden until there is room, sections off target being placed first. The labels of the selected section and of the worst one always show; the worst is chosen among the traces only, because a via's number is that of its barrel alone.
- **One result is kept for each net or pair** (`page/results.rs`), until another board is loaded. The board shows all of them, and the panels one. A changed stackup or sample step marks results as outdated instead of removing them. The target belongs to a trace, so changing it affects only that trace.
- **Where the cross-section changes is searched for** between two cuts that differ, by comparing signatures without solving. So the edge of a plane gap is found to 1/16 of the step. A change that is gradual, such as a pair that fans out, is put in the middle.
- **A cut that can't be solved doesn't end the analysis.** The ones next to it stand for it, and a caveat says how many there were.

## What it leaves out

Losses, coupling along the way to other traces, and the ends of the trace: see the [to-do list](../todo/pcb_import). What applies to the board at hand is in `TraceProfileResults::caveats`, which the page shows.
