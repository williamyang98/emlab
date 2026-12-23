# 2.5D Trace Impedance Against 3D

What it took to bring the [2.5D trace impedance](./trace_impedance) of a real board within 10 % of a 3D FDTD simulation: how the two are compared, what the cuts and the via model miss, what stands for it, and what was tried and dropped. Code that this page describes carries `@design(trace_impedance_accuracy)`.

## Where it stands

The largest difference between the two TDR curves, anywhere along the trace:

| Case | Bare traces | With branches and pads |
| --- | --- | --- |
| Straight line | 3.2 % | |
| Olimex `/D±`, USB, one via | 3.1 % | 4.0 % |
| Olimex `/TD±`, Ethernet, bends and one via | 5.7 % | 6.6 % |
| Gap in the plane, 2 × 4 mm | 5.1 % | |
| Gap of 2 × 8 mm with ground vias beside it | 8.3 % | |
| Pair over a gap of 2 × 4 mm | 3.8 % | |

The tests allow 10 %, which is also the usual tolerance of a board maker. For the two Olimex pairs, the profile takes 10 to 20 s without a GPU, and the simulation up to 3 minutes with one.

Most of the early errors were in what the model was given, not in the method: too little air, the wrong material beside the copper, pads that were left out. The rest came from three things that a cut can't show, because it takes everything to go on forever along the trace.

| What was missing | What it did | Difference from 3D, before and after |
| --- | --- | --- |
| Air above and below the board | 3 % too high, 7 % over a gap | |
| Pads of a via on the planes | Dip at the via 5 to 7 Ω too shallow | |
| Branches, and pads on the way | Dips were missing | USB 7.7 to 3.8 %, Ethernet 20.6 to 9.7 % |
| Coupling between the sides of a pair at a via | Too high at the via | Bare Ethernet 11.5 to 5.7 %, bare USB 5.8 to 3.1 % |
| Detour of the return current round a gap | Bump too low and too short | Peak 10.2 % too low, now 5.1 % at worst along the curve |

The before and after values are from when each was added, so they don't add up to the first table.

Everything in the profile is worked out from the shape of the board, except for one value: the [loss of a gap](#the-return-current-goes-round-a-gap).

## How the two are compared

**By their TDR curves, with the same rise time.** Impedances can't be compared directly: a 3D simulation has no impedance at a point, and what the profile gives for a via is one number for all of its parts. Both curves come from a pulse that is 20 dB down at `f_max_hz`. A slower pulse would hide differences, and one of another shape would make some.

**From one configuration.** `TraceSetup` says what is tested: the paths of one or two nets, the stretch of them (`range_m`) and the impedance of the ports. `TraceAnalysis::new` profiles it and `Trace3dScene` builds it for the FDTD solver. `Trace3dResults::compare` gives a `TdrDifference`, whose `worst` is what the table above lists.

**On a board that nobody made for the test.** The Olimex ESP32-PoE, revision M2, has four layers, branches, through-hole pins, vias without ground vias near them, and planes that aren't all ground. What is expected of it comes from its KiCad file or from the 3D solver, never from an earlier result of ours. A net either has a full profile, or its results say what was left out.

What has to be the same in both:

- **A port goes from the trace to its closest ground**, straight up or down, at both ends of the stretch. `between_ports` moves the ends to where that is possible: on bare trace, with ground for 0.3 mm all round.
- **Branches count in both or in neither** (`CrossSectionConfig::branches`). With them, the tested nets keep all their copper in 3D, except for the path beyond the ports, or each port would drive a second line. Without them, they are bare traces with their vias.
- **Neighbours stay if they come within 1.5 mm.** They and the planes go on into the absorbing boundary, so they are endless.
- **The rise time at each end isn't compared**, because the ports only exist in 3D. A trace has to be longer than that, about 6 mm.
- **Only copper connects the planes in 3D.** The profile takes a supply plane as ground, because of the board's capacitors, which the simulation doesn't have.

## What the cuts and the via model miss

### The cuts have to be given enough

These cost nothing but were wrong at first, and none of the 2D solver's own tests could show it.

- **Air** (`air_margin_m`, 3 mm). 0.8 mm reads 3 % too high for a trace 0.48 mm above its plane, and 7 % over a gap.
- **Width** (`half_width_m`, 6 mm). Over a gap the return current runs in the plane's edges, far beside the trace. This is within 1 % for the 4 mm wide gap in the demo board.
- **What is beside the copper** (`PcbStackup::copper_fill_index`). Copper layers were filled with air there. Inner ones have the dielectric that flows into them, outer ones the solder mask. The 3D scene and the via model use the same rule.
- **Pads that a via has on the planes**, inside their antipads (`plane_pads`). KiCad draws one on every layer. The via model left them out.

### Branches and pads are open stubs

`stubs.rs`. `TracePath::branches` holds what leads away from the path, and `TracePath::pads` the pads and teardrops that it goes over. `TraceProfileResults::stubs` lists them all.

- **A branch** is a tree of lines, solved by a cut across each piece, with the capacitance of its pads and vias, and open at its ends.
- **A pad** has the capacitance that it adds to the traces around it. `patches.rs` cuts the copper into charged patches over the plane, so that includes the coupling to the other trace of a pair. A cut would take the pad to go on forever.
- **Along a pad the inductance falls too**, because the current spreads out. It spreads to each side by no more than half the way that it has in the pad.
- **Cuts leave out the pads on the path.** They used to see them only if a sample happened to be there. That made the bare Ethernet pair look good by luck: the cuts had pads that the 3D model didn't.
- **On one trace of a pair, a stub loads the differential mode with a quarter of its admittance.** It sees half of the voltage, and half of its current is differential. Two alike, one on each trace, then make up a half, as between two traces in series.

### The two sides of a pair couple at a via

`StubSolver::via_coupling_f`. The via model has the capacitance of each pad with the ground only. On the Ethernet pair, each trace passes 0.15 mm from the via pad of the other.

- The capacitance from each pad to the other pad, and to the other trace that passes by, is solved with `patches.rs` too. It is done for the entry and the exit layer, and goes between the traces at both ends of the via: 13 fF each for the USB pair, 21 and 31 fF for Ethernet.
- What the traces alone have is taken off, since the cuts count it.
- The solver needs a plane below, and in the antipad it isn't clear where that is. It hardly matters: at any height from 0.6 to 3 mm, the largest errors change by 1 % at most.

### One impedance for a whole via

`ViaNetworkModel::inductance_and_capacitance`. The board, the timeline and the plot need one number for a via, and it is $\sqrt{L / C}$ of all its parts, read from the cascade at a low frequency. The cascade itself doesn't use it.

- At 3 GHz, a line of this impedance reflects like the full cascade to within 0.012 on all of the built-in vias.
- The barrel alone (`core_z_ohms`) is up to 0.24 off. On the KiCad test board it has 139 Ω, where the whole via has 88 Ω, because the pads and planes add capacitance.

### The return current goes round a gap

`plane_gaps.rs`. A cut takes a gap to go on forever, and the planes below to be connected to the one with the gap. So it lets the current return straight below, on the next plane, and reads too low. In truth, the current goes to the ends of the gap and back.

- **The inductance is the flux through the gap.** The plane is a perfect conductor. So the field is that of magnetic charges in the gap which make up for the current that the plane would have had there, the counterpart of the charged patches of a pad. For the demo's gap the line over it has 1.27 nH more than over a whole plane, where the cuts have 0.70 nH more.
- **It is a line, not an inductor.** The current needs time to get to the ends of the gap and back. So the gap is in series with the trace as a line that is shorted at its ends, with a loss beside it:

  $$Z_{\text{gap}} = \left(\,j\,\frac{L}{\tau}\tan(\omega\tau)\right) \parallel \frac{\eta_0}{\sqrt{\varepsilon_r}}$$

  $L$ is the inductance above, and $\tau$ the time to the ends, with both ends in parallel (`Detour::impedance`).
- **The loss is the value that was chosen, not derived.** Energy also leaves into the board between the planes. The wave impedance in the dielectric, 180 Ω for FR-4, stands for that. It helps for all six gaps that were simulated, and anything from 100 to 400 Ω gives much the same.
- **Ground vias near the gap let part of the current past it** on the next plane. Their currents are those with the lowest energy. They also end the gap earlier, so $\tau$ is scaled by as much as the inductance falls. Without that, the gap with vias was 22.7 % off.
- **The antipad of the trace's own via isn't a gap**, also if the via has a pad on that plane. The via model has it.
- **Pairs have no detour.** The two traces return each other's current. Over six gaps, the cuts alone were within 5 % of 3D, and with a detour up to 12 % off. What is left of it seems to be made up for by the capacitance to the edges of the gap.
- **A gap that goes on for more than 6 mm beside the trace isn't solved**, and a caveat says where it is.

The cuts in `samples` don't have the detour. The TDR curve and the S-parameters do, and so does `PlaneGapResult::z0_ohms`: the impedance of a line as long as the gap with the same inductance and capacitance. In the demo the cut says 115 Ω, `z0_ohms` 138 Ω, and the TDR curve peaks at 88.5 Ω. The last is lower because the pulse is longer than the gap.

## The 3D result can be wrong too

The largest difference that ever showed up, about 30 %, was a mistake in 3D. What to look out for:

- **A port over the edge of a plane** is only half connected. That was the 30 %. `between_ports` keeps away from edges.
- **A grid that doesn't line up with a gap.** Without lines on its edges under the trace, the bump varied by 7 % between cell sizes. Without lines at its far ends (`PlaneGap::outermost`), it was up to 4 Ω too low, as the way round the gap was too short.
- **Too little board.** It goes on for 4 mm around the traces (`margin_m`), or the return current has no way round a gap.
- **Stairs in slanted traces.** At the default cells of 0.05 mm, they change the impedance by less than 3 %.
- **It reads a little low**, by 3 % for a single trace, so part of each difference above is on the side of 3D.

Two checks find most of these: late in the curve, the impedance has to settle at that of the load, and the result has to stop changing as the cells shrink. When it doesn't agree, taking parts off the board one by one finds the cause sooner than finer cells do.

## Saved curves

The curves of eight simulations are saved in `engine/pcb_import/tests/fixtures/simulated_3d`, so the tests that compare profiles with them need no GPU and take under a minute.

- **Each file has a fingerprint** of the 3D scene and grid settings. If the board, the ports or the grid change, the test says that the curve is out of date.
- **It can't notice a change of the FDTD solver itself.** Run the ignored `gpu_` tests in `tests/trace_3d.rs` after one, which simulate again and compare within 1 %.
- **With `SAVE_3D=1` they save the new curves** instead. Do that only once the checks above hold.

## What was tried and dropped

| Tried | Why not |
| --- | --- |
| A plain inductor for a gap | No delay: over six gaps the bump peaked up to 10 ps too early, and the curve was up to 22 % too high |
| A shorted line for a gap, without a loss | The bump comes at the right time, but the curve was still up to 18 % too high |
| The detour for pairs too | Worse for all six gaps: 6.5 to 11.8 % off, against 2.5 to 5.0 % |
| Letting the cuts see the pads on the path | It depends on where a sample happens to be, and takes a pad as endless |
| Comparing the via's impedance | It has no equal in 3D |

The two rows about models of a gap are from before the 3D grid had lines at a gap's far ends, when it read up to 4 Ω too low. So part of those errors was on the side of 3D.

What isn't as close as it could be yet is in the to-do lists for the [real board](../todo/real_board) and the [import page](../todo/pcb_import).
