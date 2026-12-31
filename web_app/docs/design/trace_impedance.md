# 2.5D Trace Impedance

How the impedance along a trace of an imported board is found without simulating it in 3D. This page follows one trace from port 1 to port 2, with a stop for everything that a signal meets on the way.

The trace is `SIG1` of the built-in demo board: 22.5 mm long, meant to be 50 Ω, over a gap in its ground plane and then through a via to the other side. The bar is the timeline that the app shows for it. Click a number to go to its stop.

<svg viewBox="0 0 760 300" role="img" aria-label="The demo trace as a timeline with six numbered stops, and its impedance and TDR curve below" style="width:100%;max-width:860px;font-family:inherit;font-size:12px">
<rect x="60.0" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="73.9" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="87.8" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="101.8" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="115.7" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="129.6" y="44" width="14.2" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="144.8" y="44" width="11.6" height="16" fill="#e0484d" fill-opacity="0.65"/>
<rect x="157.4" y="44" width="12.9" height="16" fill="#e0484d" fill-opacity="0.65"/>
<rect x="171.3" y="44" width="12.9" height="16" fill="#e0484d" fill-opacity="0.65"/>
<rect x="185.3" y="44" width="16.0" height="16" fill="#e0484d" fill-opacity="0.65"/>
<rect x="202.2" y="44" width="9.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="213.1" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="227.0" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="240.9" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="254.9" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="268.8" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="282.7" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="296.6" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="310.5" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="324.5" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="338.4" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="352.3" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="366.2" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="380.1" y="44" width="12.9" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="394.0" y="44" width="29.3" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="472.8" y="44" width="29.0" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="502.8" y="44" width="13.1" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="516.9" y="44" width="13.1" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="531.0" y="44" width="13.1" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="545.0" y="44" width="13.1" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="559.1" y="44" width="13.1" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="573.2" y="44" width="13.1" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="587.3" y="44" width="13.1" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="601.4" y="44" width="13.1" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="615.5" y="44" width="13.1" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="629.6" y="44" width="13.1" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="643.7" y="44" width="13.1" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="657.7" y="44" width="13.1" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="671.8" y="44" width="13.1" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="685.9" y="44" width="13.1" height="16" fill="#22a35a" fill-opacity="0.65"/>
<rect x="424.4" y="44" width="47.4" height="16" fill="#d6409f"/>
<text x="52" y="56" text-anchor="end" style="fill:var(--vp-c-text-2)">Port 1</text><text x="708" y="56" style="fill:var(--vp-c-text-2)">Port 2</text>
<line x1="60" x2="700" y1="235.7" y2="235.7" style="stroke:var(--vp-c-divider)"/><text x="52" y="239.7" text-anchor="end" style="fill:var(--vp-c-text-2)">50 Ω</text>
<line x1="60" x2="700" y1="164.3" y2="164.3" style="stroke:var(--vp-c-divider)"/><text x="52" y="168.3" text-anchor="end" style="fill:var(--vp-c-text-2)">100 Ω</text>
<text x="60.0" y="268" text-anchor="middle" style="fill:var(--vp-c-text-2)">0</text>
<text x="202.0" y="268" text-anchor="middle" style="fill:var(--vp-c-text-2)">5</text>
<text x="344.0" y="268" text-anchor="middle" style="fill:var(--vp-c-text-2)">10</text>
<text x="486.0" y="268" text-anchor="middle" style="fill:var(--vp-c-text-2)">15</text>
<text x="628.1" y="268" text-anchor="middle" style="fill:var(--vp-c-text-2)">20 mm</text>
<polyline points="60.0,234.4 144.8,234.4" fill="none" stroke="#22a35a" stroke-width="2" stroke-dasharray="6 4"/>
<polyline points="144.8,234.4 144.8,109.6 202.2,109.6 202.2,234.4" fill="none" stroke="#e0484d" stroke-width="2" stroke-dasharray="6 4"/>
<polyline points="202.2,234.4 424.4,234.4" fill="none" stroke="#22a35a" stroke-width="2" stroke-dasharray="6 4"/>
<polyline points="424.4,238.0 472.8,238.0" fill="none" stroke="#d6409f" stroke-width="2" stroke-dasharray="6 4"/>
<polyline points="472.8,234.4 700.0,234.4" fill="none" stroke="#22a35a" stroke-width="2" stroke-dasharray="6 4"/>
<polyline points="60.5,234.2 64.6,233.8 68.8,233.5 73.0,233.0 77.2,232.5 81.3,231.9 85.5,231.2 89.7,230.3 93.9,229.4 98.0,228.2 102.2,227.0 106.4,225.5 110.6,223.9 114.7,222.1 118.9,220.1 123.1,218.0 127.2,215.6 131.4,213.1 135.6,210.4 139.8,207.6 143.9,204.7 147.9,201.7 151.6,198.7 155.2,195.8 158.9,193.0 162.6,190.3 166.3,187.8 169.9,185.6 173.6,183.8 177.3,182.3 181.0,181.3 184.6,180.8 188.3,180.7 192.0,181.1 195.7,181.9 199.3,183.1 202.9,184.6 207.1,186.5 211.3,188.6 215.4,190.9 219.6,193.3 223.8,195.8 228.0,198.3 232.1,200.8 236.3,203.2 240.5,205.6 244.7,207.8 248.8,210.0 253.0,212.0 257.2,213.9 261.4,215.7 265.5,217.3 269.7,218.8 273.9,220.1 278.1,221.4 282.2,222.5 286.4,223.6 290.6,224.5 294.7,225.4 298.9,226.2 303.1,226.9 307.3,227.6 311.4,228.2 315.6,228.8 319.8,229.4 324.0,229.8 328.1,230.3 332.3,230.7 336.5,231.1 340.7,231.5 344.8,231.9 349.0,232.2 353.2,232.5 357.4,232.8 361.5,233.0 365.7,233.3 369.9,233.5 374.1,233.7 378.2,233.9 382.4,234.0 386.6,234.2 390.8,234.3 394.9,234.4 399.1,234.5 403.3,234.5 407.5,234.6 411.6,234.7 415.8,234.7 420.0,234.8 424.2,234.8 427.7,234.9 431.3,234.9 434.8,235.0 438.4,235.0 441.9,235.1 445.5,235.1 449.1,235.2 452.6,235.2 456.2,235.3 459.7,235.3 463.3,235.3 466.8,235.4 470.4,235.4 474.1,235.4 478.3,235.4 482.5,235.4 486.6,235.4 490.8,235.3 495.0,235.3 499.2,235.3 503.3,235.3 507.5,235.3 511.7,235.3 515.9,235.3 520.0,235.2 524.2,235.2 528.4,235.2 532.6,235.2 536.7,235.2 540.9,235.2 545.1,235.2 549.3,235.2 553.4,235.1 557.6,235.1 561.8,235.1 565.9,235.0 570.1,235.0 574.3,235.0 578.5,234.9 582.6,234.9 586.8,234.9 591.0,234.9 595.2,234.8 599.3,234.8 603.5,234.8 607.7,234.8 611.9,234.8 616.0,234.8 620.2,234.8 624.4,234.7 628.6,234.7 632.7,234.7 636.9,234.7 641.1,234.7 645.3,234.7 649.4,234.7 653.6,234.7 657.8,234.7 662.0,234.7 666.1,234.7 670.3,234.7 674.5,234.7 678.7,234.7 682.8,234.8 687.0,234.8 691.2,234.8 695.4,234.8 699.5,234.9" fill="none" style="stroke:var(--vp-c-brand-1)" stroke-width="2.5"/>
<a href="#_1-find-the-path" style="text-decoration:none" aria-label="1. Find the path"><title>1. Find the path</title><circle cx="64.0" cy="24" r="11" style="fill:var(--vp-c-brand-1)"/><text x="64.0" y="28" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">1</text></a>
<a href="#_2-cut-across-the-trace" style="text-decoration:none" aria-label="2. Cut across the trace"><title>2. Cut across the trace</title><circle cx="106.6" cy="24" r="11" style="fill:var(--vp-c-brand-1)"/><text x="106.6" y="28" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">2</text></a>
<a href="#_3-cross-a-gap" style="text-decoration:none" aria-label="3. Cross a gap"><title>3. Cross a gap</title><circle cx="173.5" cy="24" r="11" style="fill:var(--vp-c-brand-1)"/><text x="173.5" y="28" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">3</text></a>
<a href="#_4-go-through-a-via" style="text-decoration:none" aria-label="4. Go through a via"><title>4. Go through a via</title><circle cx="448.6" cy="24" r="11" style="fill:var(--vp-c-brand-1)"/><text x="448.6" y="28" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">4</text></a>
<a href="#_5-pass-pads-and-branches" style="text-decoration:none" aria-label="5. Pass pads and branches"><title>5. Pass pads and branches</title><circle cx="696.0" cy="24" r="11" style="fill:var(--vp-c-brand-1)"/><text x="696.0" y="28" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">5</text></a>
<a href="#_6-join-it-all" style="text-decoration:none" aria-label="6. Join it all"><title>6. Join it all</title><circle cx="219.3" cy="181" r="11" style="fill:var(--vp-c-brand-1)"/><text x="219.3" y="185" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">6</text></a>
<line x1="250" x2="274" y1="290" y2="290" stroke="#22a35a" stroke-width="2" stroke-dasharray="6 4"/><text x="280" y="294" style="fill:var(--vp-c-text-2)">impedance of each place</text><line x1="440" x2="464" y1="290" y2="290" style="stroke:var(--vp-c-brand-1)" stroke-width="2.5"/><text x="470" y="294" style="fill:var(--vp-c-text-2)">what a pulse sees (TDR)</text>
</svg>

| Stop | What it finds | Here |
| --- | --- | --- |
| [1. Find the path](#_1-find-the-path) | Which copper the signal goes along | 22.5 mm, one via |
| [2. Cut across the trace](#_2-cut-across-the-trace) | The impedance at one place | 51.0 Ω |
| [3. Cross a gap](#_3-cross-a-gap) | The detour of the return current | 138 Ω |
| [4. Go through a via](#_4-go-through-a-via) | The impedance of the way down | 48.4 Ω |
| [5. Pass pads and branches](#_5-pass-pads-and-branches) | What else loads the trace | None here |
| [6. Join it all](#_6-join-it-all) | What a pulse sees | 88.6 Ω at the gap |

Everything is measured against **ground**, which is a list of nets (`ReferenceNets`). By default it has the nets named like ground, and those named like a supply that have a plane, since capacitors tie them to ground at these frequencies. Planes of other nets float and carry no return current.

Each crate does one part, and knows nothing about those below it:

| Crate | From | To |
| --- | --- | --- |
| `engine/pcb_import` | Files | `PcbBoard`: the stackup, copper, drills and nets |
| `engine/pcb_features` | The board, and which trace | `TraceFeatures`: the lines, vias, pads, branches and gaps on the way, without a solver |
| `engine/pcb_impedance` | The features | `TracePlan`, then `TraceProfileResults`: the impedance of each place, and the TDR curve |
| `engine/pcb_3d` | The board, and which trace | The TDR curve of the whole trace in 3D, to compare with |

The features can be changed before they are solved, and saved as JSON. Without one of its `stubs`, a trace is solved as if that pad weren't there.

## 1. Find the path

The copper of a net is a graph: traces, joined by pads, pours and plated holes. The path is the shortest way through it between two ends. For a pair, the second trace goes between the same parts as the first.

**Here:** from (0, 0) along the top, down the via, and along the bottom to the other port. That gives 40 places to cut and one via to solve.

**Good to know**
- `TraceConfig::ends` names the ends, by pin (`U4.29`) or by part (`U4`). Without it, they are the net's ports, or else the two pins that are furthest apart.
- `TraceProfileResults::coverage` says which pins the path connects, and how much of the net it leaves out.
- `Patterns` says which nets are a pair, and the page and Python (`PcbBoard.patterns()`) take it from there. Two traces are side by side if they are parallel on one layer, at most 0.5 mm or three widths apart, with no other copper between them.
  - If the names match, such as `USB_DP` and `USB_DN`, a quarter of the shorter net has to be beside the other one.
  - If they don't, it takes half of both nets, 5 mm or more, and the same width. Neither may be beside a third signal, as on a bus. Ground and supplies don't count.
  - Two nets that nearly are a pair have the reason why they aren't.
- `Route` has all that the signal meets, in its order: vias, bends, changes of width, pads, branches and openings. `TraceFeatures` is made from it. In Python, `print(setup.route())` lists it.
  - The two ways of a pair are found alone and then compared, which gives the skew, and which trace is longer in a bend. Bends and skew are listed, but not solved.
- `Structures` says which elements of the board each line, via, pad, branch and gap of `TraceFeatures` was made from, and what no structure has, with the reason. Each piece of copper is in one structure only. In Python, `print(setup.structures())` lists it as a tree.
- The ports are the ends of the path. `TraceSetup::move_port` puts one anywhere else on the trace where it fits, and `TraceSetup::port_places` lists all places, with the reason where none does.
  - The 3D simulation needs bare trace, without a pad or a teardrop, and with ground right above or below it. That ground has to go on all round, for 0.3 mm and for the width of the trace.
  - A profile may also start where no port of the 3D simulation fits, as at a pin.

**In the code:** `Route` is in `route.rs`, `Structures` in `structures.rs`, `TracePort` in `ports.rs`, and `Patterns` in `patterns.rs`. `Elements` in `elements.rs` has the pieces of the board, and `openings.rs` finds the openings in its planes. `extract_trace_path` in `path.rs` finds the way, on the graph of `net_graph.rs`. Ground is in `reference.rs`. All are in `engine/pcb_features/src`.

## 2. Cut across the trace

Every half millimetre, the board is cut straight across the trace. The copper and dielectrics in that cut are solved in 2D, as if they went on forever along the trace. That gives the impedance at that place.

A cut only goes as far to each side as the field does. With ground right above or below the trace, that is a few times the height of the trace over it, and copper further away is left out. Without, the return current can run far away, and the cut goes 6 mm to each side:

| Closest copper layer | Single trace | Pair |
| --- | --- | --- |
| Ground all the way across the trace | 10 heights, at least 3 mm | 5 heights, at least 1 mm |
| Anything else | 6 mm | 6 mm |

A pair needs less, as the fields of its two traces cancel a little way off. On a real board, these cuts are within 0.11 % of those of 6 mm, and those of pairs are solved in less than half the time.

**Here:** every cut away from the gap has 51.0 Ω. Most of them look exactly the same, so only a few of the 40 have to be solved.

**Good to know**
- Only the trace at the middle of the cut is driven. Other traces are at 0 V, also another leg of the same net. That is right to about 5 % over a close plane. Where a single trace has no ground above or below, it reads 15 to 25 % too low: the return current is in the trace beside it, whose voltage isn't 0. Such stretches have a caveat, and are in `TraceProfileResults::borrowed_grounds`. A pair doesn't have this problem.
- A pair is cut where its two traces are level with each other, also in a bend.
- Copper that moves by less than 0.05 mm, more than 0.5 mm away from the trace, counts as the same cut.
- Where two neighbouring cuts differ, the place where it changes is found to 1/16 of the step, by comparing them without solving.
- No cuts are made inside a via's antipad. The trace is over a hole there, and the via's own model has it.

**In the code:** `measure_cut` in `cut.rs` measures the copper. `Planner::segments` in `plan.rs` places the cuts, and `CutScene` in `cross_section.rs` solves one.

## 3. Cross a gap

Where the plane below the trace has a gap, the return current has to go round it. A cut can't show that, because it takes the gap to go on forever. So the detour is worked out from the shape of the gap, and added to the cuts over it.

**Here:** the gap is 2 mm along the trace and 4 mm across. The cut alone says 115 Ω, and the detour adds 1.26 nH. Together that is 138 Ω.

**Good to know**
- Only a single trace has a detour. The two traces of a pair return each other's current.
- Ground vias beside the gap let part of the current past it, on the next plane.
- An opening that a hole of the signal goes through is no gap, but the antipad of that hole, and the model of the via has it.
- A gap that goes on for more than 6 mm beside the trace isn't solved. A caveat says where it is.

**In the code:** `plane_gaps.rs` in `pcb_features` finds the gaps. The one in `pcb_impedance` solves them, and says what was tried and dropped.

## 4. Go through a via

A via is measured on the board, with its drill, pads, antipads and the ground vias around it, and solved with the [2.5D via solver](./via_25d_solver). The solver gives a chain of parts, in the order that the signal passes them:

| Part | It is | Found from |
| --- | --- | --- |
| Pad, or the edge of a plane | A capacitance | The field from the side |
| Bend from the trace into the barrel | An inductance | A formula |
| Barrel, one for each dielectric | A short line | The field from above |
| Stub, drilled beyond the trace | A capacitance | The field from the side |
| Coupling between the two sides of a pair | A capacitance | The pads and traces of the layer |

**Here:** the barrel alone is 63.7 Ω. The pads and the two planes that it goes through add capacitance, and bring the whole via down to 48.6 Ω.

**Good to know**
- The impedance of a via is $\sqrt{L / C}$ of all its parts together (`ViaJumpResult::z0_ohms`).
- A layer is a plane to the via if there is ground around it there, whatever else is on that layer.
- The return current moves from the closest planes above and below the one trace to those of the other (`ViaFeature::return_layers`). Only the ground vias within 4 mm that join these planes count, alone or several that meet at a plane in between. Its own pad in the opening of a plane isn't enough.
  - A ground pour beside the trace stands for the plane next to it. In 3D, a ground via through a supply that it doesn't touch is as good as any other if it joins such a pour, from about 6 mm across.
  - The other ground vias are in `ViaFeature::other_ground_vias`, and `print(setup.structures())` says that they don't join the planes. In the demo board, with ground vias that only go from the top to the first plane, the via is as high as without any, in 3D as well (62.4 Ω, and 51.8 Ω with the right ones).
- Without a ground via that counts, the planes carry the return current alone, as a [wave that runs outwards](./via_25d_solver#_3-go-down-the-barrel), and a caveat names them. On small boards, the profile is then about as close to 3D as with ground vias: 2.2 % (RMS), and at most 62.8 Ω where 3D has 62.4 Ω. The planes are taken to have no end, so there are no resonances between them.
- On a dense board it is less exact. Seven vias of the Olimex board, most of them between ground and a supply plane, are 5 to 14 % from 3D (RMS).
- Each layer has its own antipad and pad, with their sizes on the board. Both vias of a pair have the same model, so it gets the mean of their antipads, and the pads of the first.
- A plane has [one slot round both vias](./via_25d_solver#a-slot-round-both-vias) of a pair if its opening is about as wide between the vias as beside them. Two round antipads that overlap are narrower there. Each layer of the model has the shape that it has on the board.
- The ground between the vias of a pair keeps their pads apart, as far as it isn't open there. The coupling is worked out over each plane as if it were closed, and over the next one behind it. The share that gets through a plane is $s^2$, where $s$ is how much of it is open within a pitch of the middle: the field goes through and back again. Solving the pads together with the outline of the plane gives nearly the same. In the demo board, with the antipads 0.04 mm apart, 13 % of the coupling gets through, and 35 % with a slot. The rule says 21 % and 26 %.
- It also needs two layers of ground. If fewer reach the via, it takes ground that is further off, and then ground beside the traces that isn't there. A caveat says which.

**In the code:** `ViaFeature` in `via.rs` is what the board has, and `ViaPlanner` in `via_plan.rs` makes the model of it. `StubSolver::via_coupling_f` in `stubs.rs`, `parts_of_jump` in `cascade.rs`, and
`ViaNetworkModel::via_parts` in `engine/via_25d/src/circuit.rs`.

## 5. Pass pads and branches

A pad is wider than its trace, and so adds capacitance where the trace goes over it. A branch that leads away from the path is an open stub, with all of its pads and vias, but without the part at its end. Both draw current from the trace at one place, and have no length along it.

**Here:** there are none. On the Ethernet pair of a real board they matter: counting them halved the difference from the 3D simulation.

**Good to know**
- `TraceProfileResults::stubs` lists them all, with their place along the trace.
- A pad needs no pin name, and may be in the middle of a straight trace. It counts if the trace goes over it for 0.05 mm or more. If it only touches the edge, `Structures` says so.
- A teardrop is a load too, from a KiCad file or from Gerber files, and both give the same result. A teardrop of a ground net is a part of its pour.
- Pads and teardrops overlap. They are solved one after the other, pads first, and each only has what it adds to those before it. So copper that is drawn twice counts once.
- The ground below a pad is the closest one, which may be beside it at the rim of an opening. Copper of other nets counts as 0 V if it is within 0.4 mm on the same layer.
- The barrel of a via in a branch, its pads and the openings around them are solved together, as if all were round. The part that the signal goes through is a short line. A pin or a via at the end of a branch counts in the same way. Adding up a part for the barrel and one for each pad gave a quarter too much.
- `TraceConfig::branches` turns them off, for the bare trace.

**How close it is:** on small made-up boards, the capacitance is within 2 % of 3D for pads and teardrops, and 4 to 10 % above it for most vias and pins. It is up to 19 % too much if a via has a wide opening, or only one plane. On a board with two layers, with ground beside the via only, it is 283 fF where 3D has 194 fF.

**In the code:** `stubs.rs` in `pcb_features` finds them. The one in `pcb_impedance` solves them, with `patches.rs` for pads and `barrel.rs` for holes.

## 6. Join it all

Every cut, gap, via, pad and branch is now a small matrix (ABCD). Multiplied in the order of the path, they give the S-parameters of the whole trace. From those comes the TDR curve: what a short pulse from port 1 sees on its way.

**Here:** the pulse sees 88.6 Ω at the gap, although the impedance there is 138 Ω. The gap is shorter than the pulse, so the curve doesn't get all the way up. For the same reason, the via hardly shows.

**Good to know**
- The pulse is 20 dB down at `f_max_hz`, 20 GHz by default. A higher value makes it shorter, and shows more.
- `TraceProfileResults::sections` joins neighbouring cuts whose impedances are within 5 % of each other. These are the labels on the board.
- `TraceProfileResults::caveats` lists what was assumed or left out for this board.

**In the code:** `TracePlan::cascade` in `cascade.rs`, and `PulseResponse`, which the 2.5D via solver uses too.

## Running it

It goes in three steps: split the trace into pieces, solve each of them on its own, and join the results.

| Step | What it does |
| --- | --- |
| Plan | `TracePlan` has the pieces, made from the `TraceFeatures` without solving a field. `segments`, in the order of the signal: each is a `CrossSectionPlan` (stop 2) or a `ViaJumpPlan` (stop 4). `lumped`: the gaps, pads and branches (stops 3 and 5) |
| Solve | Each piece gets its impedance, or its capacitance or inductance, from its own fields. A piece doesn't change what another one is |
| Cascade | Everything gets its place along the path, and `TraceProfileResults` has the TDR curve (stop 6). No field is solved, so this takes milliseconds |

A plan says what the solver is going to see: the layer, position and direction of each cut, the copper in it and the closest ground above and below, and for each via its layers and the ground vias around it. So most mistakes can be found there, in a fraction of a second. In Python:

```python
from em_lab import pcb_import

board = pcb_import.PcbBoard.demo_4layer_single_ended()
plan = pcb_import.plan_trace(board, "SIG1")
for segment in plan.segments:
    match segment:
        case pcb_import.CrossSectionPlan():
            print(segment.pos, segment.layer, segment.ground_above, segment.ground_below)
        case pcb_import.ViaJumpPlan():
            print(segment.center, segment.entry_layer, segment.exit_layer, len(segment.return_vias))
```

The pieces can be changed before they are joined. That shows what a fix would do to the whole trace, and only the changed piece is solved again:

```python
segments = [segment.solve() for segment in plan.segments]
lumped = [item.solve() for item in plan.lumped]
result = plan.cascade(segments + lumped)

without_gap = plan.cascade(segments)  # what is not in the list of lumped elements is left out
at_50_ohm = [s.replace(z0_ohms=50) if isinstance(s, pcb_import.SolvedCrossSection) else s for s in segments]
only_the_via = plan.cascade(at_50_ohm)

via = plan.via_jumps[0]
design = via.model.via.replace(drill_diameter_m=0.2e-3)
thinner = via.solve(via.model.replace(via=design))
thinner_drill = plan.cascade([thinner if s.piece == via else s for s in segments] + lumped)
```

In Rust these are `TracePlan::solve_segment`, `solve_via`, `solve_lumped` and `cascade`. `plan.solve()` solves and joins everything, and `pcb_import.analyze_trace(board, "SIG1")` also makes the plan. `TraceAnalysis` does the same for the app and the tests, in one of two ways:

- **All at once**, for tests and Python: `TraceAnalysis::run`. No UI is needed.
- **Bit by bit**, for the app: `TraceAnalysis::poll`, once per frame. `partial` has the results so far, and `waiting` and `beside` what is still to come. The plan is made in the background too.

Either way, the pieces are solved at the same time, on threads or in Web Workers: see [Job Pool & Web Workers](./web_workers). They can be done in any order, but the results are always the same, and the app shows them from port 1 onwards.

This is the app with 35 of the 41 places left to solve. What is solved has its colour, and what is grey is still to come. Cuts that look the same are only solved once, so here the rest arrives almost at once. The TDR curve needs everything, so it comes last.

<img class="light-only" src="/screenshots/impedance_tab_light.png" alt="The Impedance tab while it solves the demo trace: the first few cuts have their colour on the board, the timeline and the impedance plot, and the others are grey">
<img class="dark-only" src="/screenshots/impedance_tab_dark.png" alt="The Impedance tab while it solves the demo trace: the first few cuts have their colour on the board, the timeline and the impedance plot, and the others are grey">

Both give the same results. The demo trace takes a fraction of a second. On a real board the surroundings change all the time, so few cuts look the same: its USB pair takes about 1.2 s in the native app, and longer in the browser, which has fewer workers.

### Ignore what hardly matters

`TraceConfig::tolerance` leaves out what changes the impedance by less than that, all at one place together. **It is 0 by default, and then everything is solved.** It shows what matters on a trace, but it doesn't save time: a trace takes about 1.8 times as long, as each cut is solved with and without what is ignored.

| | How it gets its score |
| --- | --- |
| Copper beside the trace | From the charge on it while the traces carry a signal, relative to theirs. The impedance changes by about 1.5 times the square of that. So one solve scores all copper in a cut |
| Pads, branches and gaps | The dip or peak that the pulse sees, from the capacitance or inductance. Those so close that the pulse sees them at once are added up |

- **The score of copper is an estimate**, and was 0.7 to 3.1 times the real change on small boards where that was between 0.07 and 144 %. So the cut is solved again without everything that is small. If that changes it by too much, less is left out.
- **Copper gets half of the tolerance, and pads, branches and gaps the other half**, as both can be at one place.
- **The traces themselves and vias are never ignored.** The 3D simulation ignores nothing.
- **It is only about the impedance.** What is left out can still matter for crosstalk, or for the common mode of a pair.

With a tolerance of 1 %, on the Olimex board:

| Trace | Pieces of copper in the cuts | Pads, branches and gaps | Largest change of the TDR curve |
| --- | --- | --- | --- |
| `/TD+` and `/TD-` | 203 → 52 | 20 → 13 | 0.38 % |
| `/RD+` | 156 → 36 | 8 → 4 | 0.59 % |
| `/GPIO5\SPI_CS` | 432 → 127 | 14 → 12 | 0.86 % |

Without some of the copper, the signal is also up to 0.5 % faster, which the table leaves out. Where the curve is steep, it can then change by a little more at one time: 1.11 % for `/GPIO5\SPI_CS`.

What is ignored stays in `TraceFeatures::ignored`, with the reason. In Python:

```python
plan = pcb_import.plan_trace(board, "SIG1", pcb_import.TraceConfig(tolerance=0.01))
for one in plan.simplify().ignored:
    print(one.range_m, one.name, one.reason)  # GND on In2.Cu, behind the plane on In1.Cu, below 0.01 %
```

**In the code:** `score.rs` in `pcb_impedance` makes the scores and chooses. `ignored.rs` in `pcb_features` has the list and its reasons.

## How far to trust it

Its TDR curve stays within 10 % of a 3D FDTD simulation of the same copper, on made-up boards and on a real one. [Traces on imported boards](../validation/traces) has the numbers, and the one measurement there is so far.

It leaves out losses and coupling along the way to other traces, which are on the [to-do list of the import](../todo/pcb_import). Parts on the trace are on that of the [real board](../todo/real_board).
