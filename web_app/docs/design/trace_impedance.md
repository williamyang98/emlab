# Trace Impedance of an Imported Board

How `engine/pcb_import/src/profile.rs`, `slicer.rs` and `path.rs` find the impedance along a trace, or a pair, of an imported board in well under a second. Code that this page describes carries `@design(trace_impedance)`.

## From a net to a profile

1. **Path** (`extract_trace_path`). The net's copper forms a graph (`NetGraph`): traces, also where one ends on the side of another, and the pads, pours and plated holes that join them. The path is the shortest one between two ends. `CrossSectionConfig::ends` names them, by pin (`U4.29`) or by part (`U4`), and `net_pins` lists what there is. Without that they are the net's ports, or else the two pins that are furthest apart, where parts with more than two pins come first because a resistor or capacitor is more often beside the signal's way than at its end. The second net of a pair goes between the same parts. `TraceProfileResults::coverage` says which pins the path connects and how long its branches are, and a caveat repeats it. The second net of a pair is turned round if its ends were picked in the opposite order (`run_beside`), and the two have to change layers at the same places.
2. **Cuts** (`TraceAnalysis`). The board is cut across the trace every `sample_step_m`, and each cut is solved as an infinitely long line with `electrostatic_2d`. Cuts that look the same (`SliceSignature`) are solved once.
3. **Vias**. Each is measured on the board and solved with the [2.5D via solver](./via_25d_solver), without its feed lines (`via_only_abcd`). The drilled layers and a backdrill are kept (`set_drill`), since they decide how long the stub is. A layer counts as a plane if there is ground around this via on it (`stackup_at`), whatever traces it has elsewhere, and `measure_ground_radius_m` gives the clearance there. On the layers where the path leaves the via, that is the clearance of the pour, and the gap beside the traces is measured too. Pads that the via has on the planes, inside their antipads, count too (`plane_pads`): KiCad draws one on every layer, and they lower the dip by 5 to 7 Ω on a real board. The return vias are modelled where they are on the board, relative to the via (`return_via_ring`, `RingAngles::Placed`): up to eight for each barrel, closest first, all with the mean of their drill sizes.
4. **Cascade** (`synthesize_profile`). Traces and vias are multiplied together as ABCD matrices, which gives the S-parameters and the TDR curve. `PulseResponse` does that for the Via 2.5D page too, so the same path gives the same curve. The pulse is 20 dB down at `f_max_hz`, 20 GHz here, so a via looks shallower than on that page with its default of 40 GHz.

`TraceProfileResults::sections` then joins neighbouring cuts of about the same impedance, which is the list on the page.

`TraceAnalysis::run` does it all in one go. The page calls `poll` once per frame instead: it solves one new cut at a time, and vias in the background.

## Rules for a cut

- **Only the trace at the cut's centre is driven.** A serpentine or U-turn crosses the cut again, but the wave is elsewhere on that leg. Driving both legs would make them one wide line of half the impedance. Other legs, and the traces of other nets, are held at 0 V.
- **Ground is a list of nets** (`ReferenceNets`). `CrossSectionConfig::reference_nets` names them. By default these are the nets named like ground, and those named like a supply that have a plane, because capacitors tie a supply to ground at these frequencies. A caveat says when that is assumed. They are at 0 V, their vias are return vias, and they make a layer a plane to a via.
- **Planes of other nets float.** Their copper stays, at the voltage where it has no net charge (`TemParameters::with_floating`), and it carries no return current. A net has a plane if its pours on one layer have at least 25 mm² together, since many boards draw pads and teardrops as pours too. All other copper is held at 0 V by what drives it.
- **The window has to hold the return current.** Over a gap in the plane it runs in the plane's edges, far beside the trace. The default `half_width_m` of 6 mm is within 1 % for the 4 mm wide gap in the demo board. The air above and below (`air_margin_m`, 3 mm) has to hold the field too: 0.8 mm reads 3 % too high for a trace 0.48 mm above its plane, and 7 % over the gap.
- **Copper layers are filled beside the copper** (`PcbStackup::copper_fill_index`): inner ones with the dielectric that flows into them, outer ones with the solder mask. The 3D scene and the via model use the same rule.
- **Cells are 8 times finer at the corners of the copper**, where the field peaks. That gives about 0.5 % at the default resolution, for less time than finer cells everywhere.

## Rules along the trace

- **A pair is cut straight across** (`TraceSpan::pair_at`). The cut goes through the points of the two traces that are level with each other: the line through them is perpendicular to their mean direction, and its middle is the pair's centre line. The closest point on the other trace is not level near a bend, because it stays at the corner. Near a bend two places can be level, and the right one is about as far along both traces.
- **Slanted traces keep their drawn width** (`intersect_trace_cut`). Where a pair fans out, the cut can't be square to both traces. Each trace is then as wide as it is drawn, around the point where the cut crosses its centre line, and the ground beside it is as far away as it is square to the trace. The round end of a stroke doesn't count at a bend. A pad where the cut crosses no trace is taken as the cut finds it.
- **A via with no ground via near it gets one at 2.5 mm** (`MAX_RETURN_VIA_DISTANCE_M`), because the via model needs one, and ground vias further away than that aren't counted. It is the best case, since the real return is further away, so a caveat says that the via's impedance is higher than shown.
- **A via needs two layers of ground.** If fewer have some within 2 mm of it, those with ground anywhere on the board count too, and a caveat says so.
- **No cuts inside the antipad of a via on the path** (`Run::clear_of_vias`). They would show a trace over a hole, which reads far too high, and the via's own model has the pad and antipad already. The nearest cut outside stands for that stretch. The page draws this region around the vias, and rings the return vias that the model counts (`ViaJumpResult::zone_radius_m`, `return_vias`). In 3D it is a see-through volume between the two trace layers, and what is drilled beyond them, the stub, has another colour (`page/overlay.rs`).
- **Each section has a label** with its impedance furthest from the target (`page/labels.rs`). A label that would cover another one is hidden until there is room, sections off target being placed first. The labels of the selected section and of the worst one always show; the worst is chosen among the traces only, because a via's number is that of its barrel alone.
- **One result is kept for each net or pair** (`page/results.rs`), until another board is loaded. The board shows all of them, and the panels one. A changed stackup or sample step marks results as outdated instead of removing them. The target belongs to a trace, so changing it affects only that trace.
- **Where the cross-section changes is searched for** between two cuts that differ, by comparing signatures without solving. So the edge of a plane gap is found to 1/16 of the step. A change that is gradual, such as a pair that fans out, is put in the middle.
- **Branches and pads are stubs** (`stubs.rs`), unless `CrossSectionConfig::branches` is off. `TracePath::branches` holds what leads away from the path. Each is a tree of lines, solved by a cut across each piece, with the capacitance of its pads and vias, and open at its ends. `TracePath::pads` holds the pads and teardrops that the path goes over. `TraceProfileResults::stubs` lists them all.
  - A pad has the capacitance that it adds to the traces around it. `patches.rs` finds it by cutting the copper into charged patches over the plane, so it includes the coupling to the other trace of a pair. A cut can't do that: it takes the copper to go on forever.
  - Where the trace runs along a pad, its inductance falls too, because the current spreads out. It spreads to each side by no more than half the way that it has in the pad.
  - Cuts leave out the pads that the trace goes over. They used to see them only if a sample happened to be there.
  - A stub on one trace of a pair loads the differential mode with a quarter of its admittance: it sees half of the voltage, and half of its current is differential.
- **The two sides of a pair couple at a via** (`StubSolver::via_coupling_f`). The via model has the capacitance of each pad with the ground only. That from each pad to the other pad, and to the other trace that passes by, is solved with `patches.rs` too, on the entry and the exit layer, and goes between the traces at both ends of the via. What the traces alone have is taken off, since the cuts count it. The plane below hardly matters: with one at any height from 0.6 to 3 mm, the largest errors below change by 1 % at most.
- **The return current goes round a gap in the plane** (`plane_gaps.rs`). A cut takes the gap to go on forever, and the planes below to be connected to the one with the gap, so it reads too low. `find_gaps` looks for gaps that a trace goes over, except for the antipads of its own vias. What the detour adds is the flux through the gap. It is solved like a pad, with magnetic charges in the gap that make up for the current that the plane would have had there.
  - Ground vias near the gap let part of the current past it on the next plane. Their currents are those with the lowest energy.
  - The current needs time to the ends of the gap and back, so the gap is a line in series with the trace that is shorted at its ends, not just an inductor. Vias make it shorter.
  - It also loses energy into the board. A resistance beside it stands for that, of the wave impedance in the dielectric (180 Ω for FR-4). This is the only value that isn't derived: it was chosen because it helps for all six gaps that were simulated, and anything from 100 to 400 Ω gives much the same.
  - Only for single traces. The two of a pair return each other's current, and over six gaps the cuts alone were within 5 % of 3D, against 12 % with a detour.
  - The samples are the cuts, without the detour. `PlaneGapResult::z0_ohms` is the impedance with it: that of a line as long as the gap with the same inductance and capacitance. `sections()`, `share_within` and the page use it over a gap, 138 Ω instead of 115 Ω in the demo. The bump in the TDR curve is lower than either, as a pulse is longer than the gap.
  - The page draws the gap on its plane, in 2D and 3D. It is a section of its own in the list, however short: a cut is moved to its middle if none was over it. Clicking on it selects that section.
  - A gap that goes on for more than 6 mm beside the trace isn't solved, and a caveat says where it is.
  - The samples of the cuts don't have the detour. The TDR curve and the S-parameters do.
- **A cut that can't be solved doesn't end the analysis.** The ones next to it stand for it, and a caveat says how many there were.

## Checking it in 3D

`TraceSetup` says what is tested: the paths of one or two nets, the stretch of them (`range_m`) and the impedance of the ports. `TraceAnalysis::new` profiles it, and `Trace3dScene` builds the same thing for the FDTD solver, so both read one configuration. `Trace3dResults::compare` then compares the two TDR curves, which come from the same pulse.

The curves of eight simulations are saved in `engine/pcb_import/tests/fixtures/simulated_3d`, so the tests that compare profiles with them need no GPU and take seconds. Each file has a fingerprint of the 3D scene and grid settings. If the board, the ports or the grid change, the test says that the curve is out of date. It can't notice a change of the FDTD solver itself: run the ignored `gpu_` tests in `tests/trace_3d.rs` after one, which simulate again and compare. With `SAVE_3D=1` they save the new curves instead.

- **A port goes from the trace to its closest ground**, straight up or down, at both ends of the stretch. `between_ports` moves the ends to where that is possible: on bare trace, with ground for 0.3 mm all round. A port over the edge of a plane is half connected, which once looked like a 30 % error of the profile.
- **With or without branches and pads.** `CrossSectionConfig::branches` counts for both. With it, the tested nets keep all their copper in 3D, except for the path beyond the ports, or each port would drive a second line. Without it, they are bare traces with their vias. Other signals stay if they come within 1.5 mm. They and the planes go on into the absorbing boundary, so they are endless.
- **Only copper connects the planes.** The profile takes a supply plane as ground. In 3D it isn't tied to it, as the board's capacitors aren't there.
- **The rise time at each end isn't compared**, because the ports only exist in 3D. A trace has to be longer than that, about 6 mm.
- **The board goes on for 4 mm around the traces** (`margin_m`), or the return current has no way round a gap in the plane.
- **Grid lines lie on the edges of gaps in the plane**, under the trace and at the far ends (`PlaneGap::outermost`). Without the first, the bump varied by 7 % between cell sizes. Without the second, it was up to 4 Ω too low, as the way round the gap was too short.

A slanted trace has stairs in 3D. At the default cells of 0.05 mm, they change the impedance by less than 3 %. The 3D result is a little low, by 3 % for a single trace.

How far the profile is from 3D at worst, along the saved curves:

| Case | Bare traces | With branches and pads |
| --- | --- | --- |
| Straight line | 3.2 % | |
| Olimex `/D±`, USB | 3.1 % | 4.0 % |
| Olimex `/TD±`, Ethernet | 5.7 % | 6.6 % |
| Gap in the plane, 2 × 4 mm | 5.1 % | |
| Gap of 2 × 8 mm with ground vias beside it | 8.3 % | |
| Pair over a gap of 2 × 4 mm | 3.8 % | |

## What it leaves out

Losses, coupling along the way to other traces, and the ends of the trace: see the [to-do list](../todo/pcb_import). What applies to the board at hand is in `TraceProfileResults::caveats`, which the page shows.
