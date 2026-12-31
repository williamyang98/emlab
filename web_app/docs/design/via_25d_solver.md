# 2.5D Via Solver

How `engine/via_25d` finds what a via does to a signal without simulating it in 3D. This page follows the signal through one via, with a stop for everything that it meets on the way.

The via is the preset "6-layer, through via with stub". The signal comes in on the top layer and leaves on the inner signal layer. The rest of the barrel hangs below as a stub.

On the left is the via, and on the right the circuit that the solver makes of it. **The number says where you are, and the colour says which calculation it comes from.** Click a number to go to its stop.

<svg viewBox="0 0 760 500" role="img" aria-label="A via cut open from the side with numbered stops, and next to it the circuit that the solver makes of it, part by part at the same height" style="width:100%;max-width:860px;font-family:inherit;font-size:12px">
<text x="205" y="14" text-anchor="middle" style="fill:var(--vp-c-text-1)">The via, cut open</text>
<text x="560" y="14" text-anchor="middle" style="fill:var(--vp-c-text-1)">What the solver makes of it</text>
<rect x="80" y="60" width="250" height="378" fill="#8a8f98" fill-opacity="0.12"/>
<rect x="80" y="138" width="75" height="8" fill="#8a8f98" fill-opacity="0.7"/>
<rect x="255" y="138" width="75" height="8" fill="#8a8f98" fill-opacity="0.7"/>
<rect x="147" y="138" width="8" height="8" fill="#d6409f"/>
<rect x="255" y="138" width="8" height="8" fill="#d6409f"/>
<rect x="80" y="284" width="75" height="8" fill="#8a8f98" fill-opacity="0.7"/>
<rect x="255" y="284" width="75" height="8" fill="#8a8f98" fill-opacity="0.7"/>
<rect x="147" y="284" width="8" height="8" fill="#d6409f"/>
<rect x="255" y="284" width="8" height="8" fill="#d6409f"/>
<rect x="80" y="362" width="75" height="8" fill="#8a8f98" fill-opacity="0.7"/>
<rect x="255" y="362" width="75" height="8" fill="#8a8f98" fill-opacity="0.7"/>
<rect x="147" y="362" width="8" height="8" fill="#d6409f"/>
<rect x="255" y="362" width="8" height="8" fill="#d6409f"/>
<rect x="255" y="60" width="75" height="8" fill="#8a8f98" fill-opacity="0.7"/>
<rect x="80" y="216" width="75" height="8" fill="#8a8f98" fill-opacity="0.7"/>
<rect x="80" y="60" width="95" height="8" fill="#3b82f6"/>
<rect x="235" y="216" width="95" height="8" fill="#3b82f6"/>
<rect x="190" y="60" width="30" height="378" fill="#22a35a" fill-opacity="0.75"/>
<rect x="175" y="60" width="15" height="8" fill="#d6409f"/>
<rect x="220" y="60" width="15" height="8" fill="#d6409f"/>
<rect x="175" y="216" width="15" height="8" fill="#d6409f"/>
<rect x="220" y="216" width="15" height="8" fill="#d6409f"/>
<rect x="175" y="430" width="15" height="8" fill="#d6409f"/>
<rect x="220" y="430" width="15" height="8" fill="#d6409f"/>
<path d="M167 52 H197 Q205 52 205 60 V84" fill="none" stroke="#d08700" stroke-width="2.5"/>
<path d="M205 196 V212 Q205 220 213 220 H233" fill="none" stroke="#d08700" stroke-width="2.5"/>
<text x="72" y="68.0" text-anchor="end" style="fill:var(--vp-c-text-2)">Top</text>
<text x="72" y="146.0" text-anchor="end" style="fill:var(--vp-c-text-2)">Ground</text>
<text x="72" y="224.0" text-anchor="end" style="fill:var(--vp-c-text-2)">Inner</text>
<text x="72" y="292.0" text-anchor="end" style="fill:var(--vp-c-text-2)">Ground</text>
<text x="72" y="370.0" text-anchor="end" style="fill:var(--vp-c-text-2)">Ground</text>
<text x="72" y="438.0" text-anchor="end" style="fill:var(--vp-c-text-2)">Bottom</text>
<line x1="570" y1="64.0" x2="570" y2="434.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="456" y1="64.0" x2="570" y2="64.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<circle cx="452" cy="64.0" r="4" style="fill:var(--vp-c-text-2)"/>
<rect x="476" y="57.0" width="64" height="14" fill="#3b82f6" rx="3"/>
<text x="508" y="88.0" text-anchor="middle" style="fill:var(--vp-c-text-2)">50.0 Ω, 7 mm</text>
<text x="442" y="68.0" text-anchor="end" style="fill:var(--vp-c-text-2)">Port 1</text>
<line x1="570" y1="220.0" x2="684" y2="220.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<circle cx="688" cy="220.0" r="4" style="fill:var(--vp-c-text-2)"/>
<rect x="600" y="213.0" width="64" height="14" fill="#3b82f6" rx="3"/>
<text x="632" y="244.0" text-anchor="middle" style="fill:var(--vp-c-text-2)">50.1 Ω, 7 mm</text>
<text x="698" y="224.0" style="fill:var(--vp-c-text-2)">Port 2</text>
<line x1="570" y1="64.0" x2="614" y2="64.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="614" y1="56.0" x2="614" y2="72.0" stroke="#d6409f" stroke-width="3"/>
<line x1="620" y1="56.0" x2="620" y2="72.0" stroke="#d6409f" stroke-width="3"/>
<line x1="620" y1="64.0" x2="632" y2="64.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="632" y1="57.0" x2="632" y2="71.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="635" y1="59.5" x2="635" y2="68.5" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="638" y1="62.0" x2="638" y2="66.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<text x="646" y="68.0" style="fill:var(--vp-c-text-2)">49.3 fF</text>
<line x1="570" y1="76" x2="570" y2="96" style="stroke:var(--vp-c-text-2)" stroke-width="0"/>
<rect x="566" y="76" width="12" height="20" style="fill:var(--vp-c-bg)"/>
<path d="M570 76 a5 5 0 0 1 0 10 a5 5 0 0 1 0 10" fill="none" stroke="#d08700" stroke-width="2.5"/>
<text x="584" y="90" style="fill:var(--vp-c-text-2)">15 pH</text>
<rect x="563" y="102" width="14" height="30" fill="#22a35a" rx="3"/>
<text x="584" y="121.0" style="fill:var(--vp-c-text-2)">71 Ω, 0.2 mm</text>
<line x1="570" y1="142.0" x2="526" y2="142.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="526" y1="134.0" x2="526" y2="150.0" stroke="#d6409f" stroke-width="3"/>
<line x1="520" y1="134.0" x2="520" y2="150.0" stroke="#d6409f" stroke-width="3"/>
<line x1="520" y1="142.0" x2="508" y2="142.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="508" y1="135.0" x2="508" y2="149.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="505" y1="137.5" x2="505" y2="146.5" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="502" y1="140.0" x2="502" y2="144.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<text x="494" y="146.0" text-anchor="end" style="fill:var(--vp-c-text-2)">2.8 fF</text>
<rect x="563" y="150" width="14" height="30" fill="#22a35a" rx="3"/>
<text x="584" y="169.0" style="fill:var(--vp-c-text-2)">71 Ω, 0.2 mm, and what leaks</text>
<line x1="570" y1="186" x2="570" y2="206" style="stroke:var(--vp-c-text-2)" stroke-width="0"/>
<rect x="566" y="186" width="12" height="20" style="fill:var(--vp-c-bg)"/>
<path d="M570 186 a5 5 0 0 1 0 10 a5 5 0 0 1 0 10" fill="none" stroke="#d08700" stroke-width="2.5"/>
<text x="584" y="200" style="fill:var(--vp-c-text-2)">15 pH</text>
<line x1="570" y1="220.0" x2="526" y2="220.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="526" y1="212.0" x2="526" y2="228.0" stroke="#d6409f" stroke-width="3"/>
<line x1="520" y1="212.0" x2="520" y2="228.0" stroke="#d6409f" stroke-width="3"/>
<line x1="520" y1="220.0" x2="508" y2="220.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="508" y1="213.0" x2="508" y2="227.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="505" y1="215.5" x2="505" y2="224.5" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="502" y1="218.0" x2="502" y2="222.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<text x="494" y="224.0" text-anchor="end" style="fill:var(--vp-c-text-2)">79.4 fF</text>
<rect x="563" y="236" width="14" height="36" fill="#22a35a" rx="3"/>
<text x="584" y="258.0" style="fill:var(--vp-c-text-2)"></text>
<text x="584" y="268" style="fill:var(--vp-c-text-2)">71 Ω, 0.2 mm</text>
<line x1="570" y1="288.0" x2="526" y2="288.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="526" y1="280.0" x2="526" y2="296.0" stroke="#d6409f" stroke-width="3"/>
<line x1="520" y1="280.0" x2="520" y2="296.0" stroke="#d6409f" stroke-width="3"/>
<line x1="520" y1="288.0" x2="508" y2="288.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="508" y1="281.0" x2="508" y2="295.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="505" y1="283.5" x2="505" y2="292.5" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="502" y1="286.0" x2="502" y2="290.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<text x="494" y="292.0" text-anchor="end" style="fill:var(--vp-c-text-2)">19.7 fF</text>
<rect x="563" y="300" width="14" height="54" fill="#22a35a" rx="3"/>
<text x="584" y="331.0" style="fill:var(--vp-c-text-2)">71 Ω, 1.2 mm</text>
<line x1="570" y1="366.0" x2="526" y2="366.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="526" y1="358.0" x2="526" y2="374.0" stroke="#d6409f" stroke-width="3"/>
<line x1="520" y1="358.0" x2="520" y2="374.0" stroke="#d6409f" stroke-width="3"/>
<line x1="520" y1="366.0" x2="508" y2="366.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="508" y1="359.0" x2="508" y2="373.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="505" y1="361.5" x2="505" y2="370.5" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="502" y1="364.0" x2="502" y2="368.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<text x="494" y="370.0" text-anchor="end" style="fill:var(--vp-c-text-2)">18.0 fF</text>
<rect x="563" y="378" width="14" height="44" fill="#22a35a" rx="3"/>
<text x="584" y="404.0" style="fill:var(--vp-c-text-2)">71 Ω, 0.2 mm</text>
<line x1="570" y1="434.0" x2="526" y2="434.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="526" y1="426.0" x2="526" y2="442.0" stroke="#d6409f" stroke-width="3"/>
<line x1="520" y1="426.0" x2="520" y2="442.0" stroke="#d6409f" stroke-width="3"/>
<line x1="520" y1="434.0" x2="508" y2="434.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="508" y1="427.0" x2="508" y2="441.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="505" y1="429.5" x2="505" y2="438.5" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<line x1="502" y1="432.0" x2="502" y2="436.0" style="stroke:var(--vp-c-text-2)" stroke-width="1.5"/>
<text x="494" y="438.0" text-anchor="end" style="fill:var(--vp-c-text-2)">45.1 fF</text>
<text x="584" y="438.0" style="fill:var(--vp-c-text-2)">open end</text>
<line x1="336" y1="64.0" x2="396" y2="64.0" style="stroke:var(--vp-c-text-2)" stroke-width="1" stroke-dasharray="2 5" opacity="0.5"/>
<line x1="336" y1="142.0" x2="408" y2="142.0" style="stroke:var(--vp-c-text-2)" stroke-width="1" stroke-dasharray="2 5" opacity="0.5"/>
<line x1="336" y1="220.0" x2="408" y2="220.0" style="stroke:var(--vp-c-text-2)" stroke-width="1" stroke-dasharray="2 5" opacity="0.5"/>
<line x1="336" y1="288.0" x2="408" y2="288.0" style="stroke:var(--vp-c-text-2)" stroke-width="1" stroke-dasharray="2 5" opacity="0.5"/>
<line x1="336" y1="366.0" x2="408" y2="366.0" style="stroke:var(--vp-c-text-2)" stroke-width="1" stroke-dasharray="2 5" opacity="0.5"/>
<line x1="336" y1="434.0" x2="408" y2="434.0" style="stroke:var(--vp-c-text-2)" stroke-width="1" stroke-dasharray="2 5" opacity="0.5"/>
<a href="#_1-arrive-on-the-trace" style="text-decoration:none" aria-label="1. Arrive on the trace"><title>1. Arrive on the trace</title><circle cx="118" cy="42" r="11" style="fill:var(--vp-c-brand-1)"/><text x="118" y="46" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">1</text></a>
<a href="#_2-turn-into-the-via" style="text-decoration:none" aria-label="2. Turn into the via"><title>2. Turn into the via</title><circle cx="193" cy="34" r="11" style="fill:var(--vp-c-brand-1)"/><text x="193" y="38" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">2</text></a>
<a href="#_3-go-down-the-barrel" style="text-decoration:none" aria-label="3. Go down the barrel"><title>3. Go down the barrel</title><circle cx="239" cy="103" r="11" style="fill:var(--vp-c-brand-1)"/><text x="239" y="107" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">3</text></a>
<a href="#_4-pass-a-plane" style="text-decoration:none" aria-label="4. Pass a plane"><title>4. Pass a plane</title><circle cx="285" cy="124" r="11" style="fill:var(--vp-c-brand-1)"/><text x="285" y="128" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">4</text></a>
<a href="#_5-leave-past-the-stub" style="text-decoration:none" aria-label="5. Leave, past the stub"><title>5. Leave, past the stub</title><circle cx="239" cy="327" r="11" style="fill:var(--vp-c-brand-1)"/><text x="239" y="331" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">5</text></a>
<a href="#_1-arrive-on-the-trace" style="text-decoration:none" aria-label="1. Arrive on the trace"><title>1. Arrive on the trace</title><circle cx="508" cy="38" r="11" style="fill:var(--vp-c-brand-1)"/><text x="508" y="42" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">1</text></a>
<a href="#_2-turn-into-the-via" style="text-decoration:none" aria-label="2. Turn into the via"><title>2. Turn into the via</title><circle cx="570" cy="38" r="11" style="fill:var(--vp-c-brand-1)"/><text x="570" y="42" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">2</text></a>
<a href="#_3-go-down-the-barrel" style="text-decoration:none" aria-label="3. Go down the barrel"><title>3. Go down the barrel</title><circle cx="544" cy="117" r="11" style="fill:var(--vp-c-brand-1)"/><text x="544" y="121" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">3</text></a>
<a href="#_4-pass-a-plane" style="text-decoration:none" aria-label="4. Pass a plane"><title>4. Pass a plane</title><circle cx="438" cy="142.0" r="11" style="fill:var(--vp-c-brand-1)"/><text x="438" y="146.0" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">4</text></a>
<a href="#_5-leave-past-the-stub" style="text-decoration:none" aria-label="5. Leave, past the stub"><title>5. Leave, past the stub</title><circle cx="544" cy="327" r="11" style="fill:var(--vp-c-brand-1)"/><text x="544" y="331" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">5</text></a>
<a href="#_6-join-it-all" style="text-decoration:none" aria-label="6. Join it all"><title>6. Join it all</title><circle cx="658" cy="13" r="11" style="fill:var(--vp-c-brand-1)"/><text x="658" y="17" text-anchor="middle" font-weight="600" style="fill:var(--vp-c-bg)">6</text></a>
<rect x="80" y="468" width="12" height="12" fill="#3b82f6" rx="2"/>
<text x="98" y="478" style="fill:var(--vp-c-text-2)">trace solve</text>
<rect x="198" y="468" width="12" height="12" fill="#d6409f" rx="2"/>
<text x="216" y="478" style="fill:var(--vp-c-text-2)">side solve</text>
<rect x="310" y="468" width="12" height="12" fill="#22a35a" rx="2"/>
<text x="328" y="478" style="fill:var(--vp-c-text-2)">core solve</text>
<rect x="422" y="468" width="12" height="12" fill="#d08700" rx="2"/>
<text x="440" y="478" style="fill:var(--vp-c-text-2)">a formula</text>
<text x="534" y="478" style="fill:var(--vp-c-text-2)">Heights are not to scale.</text>
</svg>

| Stop | Becomes | Comes from | Here |
| --- | --- | --- | --- |
| [1. Arrive on the trace](#_1-arrive-on-the-trace) | A line | Trace solve | 50.0 Ω |
| [2. Turn into the via](#_2-turn-into-the-via) | A capacitance and an inductance | Side solve, and a formula | 49.3 fF, 15 pH |
| [3. Go down the barrel](#_3-go-down-the-barrel) | A short line for each dielectric | Core solve | 71 Ω |
| [4. Pass a plane](#_4-pass-a-plane) | A capacitance | Side solve, the same one | 2.8 fF |
| [5. Leave, past the stub](#_5-leave-past-the-stub) | A branch with an open end | Core and side solve, nothing new | A notch at 16 GHz |
| [6. Join it all](#_6-join-it-all) | S-parameters and TDR | All of the above | 28.9 Ω at the lowest |

## What is solved, and what is reused

The fifteen parts of this circuit come from four field solves and one formula. All the solves are 2D and electrostatic.

| Calculation | How often | What it gives |
| --- | --- | --- |
| **Trace solve**, a cut across the trace | Once for each trace. Kept, and only solved again when its cross-section changes | Impedance and speed of the trace |
| **Core solve**, the barrel and its return vias from above | Once | Impedance of **every** piece of barrel, also in the stub |
| **Side solve**, the barrel from the side, turned around its axis | Once | Capacitance of **every** pad and plane edge, also in the stub |
| **Bend formula** | Once for each bend | Inductance of the turn |

A pair with [a slot round both vias](#a-slot-round-both-vias) needs a few more: they find the round antipad that acts like the slot. The app also shows the slot from above, as the Antipad view.

## 1. Arrive on the trace

The trace is a line with the impedance and the speed that a cut across it gives. The trace on the other side is the same, with its own cut.

**Here:** both traces are 7 mm long. Their widths were chosen to make them 50 Ω, and they come out at 50.0 Ω on the top and 50.1 Ω on the inner layer.

**Good to know**
- The solve is kept for as long as the program runs. Changing the via doesn't solve the traces again.
- The via pages share it.

**In the code:** `solve_feed_2d` in `engine/via_design/src/feed2d.rs`, and `FeedSegment` in `cascade.rs`.

## 2. Turn into the via

The pad is wide and close to the plane below it, which makes it a **capacitance** to ground. It comes from the [side solve](#how-one-side-solve-gives-every-capacitance).

The current also has to turn from the trace into the barrel, which makes an **inductance**. No 2D cut can show this turn, so it is a formula, with the height $h$ of the trace above its plane, but not more than the radius of the pad:

$$
L_{\text{bend}} = \frac{1}{4} \cdot \frac{\mu_0}{2\pi} \, h \left(1 + \ln\frac{r_{\text{antipad}}}{r_{\text{pad}}}\right)
$$

**Here:** 49.3 fF for the pad and 15 pH for the bend. On the inner layer the signal meets the same two in reverse order: the bend, then the pad with 79.4 fF. That pad has a plane on both sides, so it has more.

**Good to know**
- The quarter in the formula is an estimate. Only a part of the loop belongs to the bend, and the barrel has the rest.
- In a pair, the inductance is twice as large and the capacitance half, because the two barrels are in series.

**In the code:** `BendInductance` in `cascade.rs`.

## 3. Go down the barrel

Between two copper layers, the barrel and the return vias around it are like a cable. The core solve looks at them from above and gives the impedance $Z_{\text{core}}$ in one dielectric. For any other dielectric $\varepsilon_r$, it only has to be scaled:

$$
Z(\varepsilon_r) = Z_{\text{core}} \sqrt{\frac{\varepsilon_{r,\text{core}}}{\varepsilon_r}},
\qquad
v(\varepsilon_r) = \frac{c_0}{\sqrt{\varepsilon_r}}
$$

**Here:** 71 Ω. The board is FR-4 all through, so every piece of the barrel has the same impedance, and only the lengths differ.

The pieces **between a trace and its plane** are an exception. There the current of a single via returns on that plane, not in the return vias. So their inductance is at most that of a cable whose shield is 2.5 antipad radii away. It is less than that of the core if the return vias are far away or the antipad is small.

Between two ground planes, a bit of the signal also **leaks out sideways**, as a wave between the planes. The return vias hold it back, but two of them can't hold all of it. This adds an impedance in the middle of that piece of barrel. Here that is the second piece, with a resistance of 0.4 Ω at 10 GHz and 26 Ω at 40 GHz.

::: details How the leak is worked out
This is the physics-based via model of Zhang & Fan and Rimolo–Donadio. It has no field solve: it is all closed-form.

**1. A wave between two planes.** For two vias at distance $r_{ij}$ between planes at distance $h$, with $k = \omega \sqrt{\varepsilon_r} / c_0$:

$$
Z_{ij}(f) = \frac{\omega \mu_0 h}{4} H_0^{(2)}(k r_{ij}),
\qquad
H_0^{(2)}(x) = J_0(x) - j Y_0(x)
$$

**2. The return vias are shorts.** With $V_G = 0$ at all of them, only the signal barrel is left:

$$
Z_{\text{pp}}(f) = Z_{SS}(f) - Z_{SG}(f) \, Z_{GG}(f)^{-1} \, Z_{GS}(f)
$$

**3. Don't count the inductance twice.** The barrel's line already has the inductance of the loop. It is worked out from $L_{ij} = -\frac{\mu_0 h}{2\pi}\ln r_{ij}$, with the currents of the return vias adding up to $\sum I_g = -I_s$, and taken off:

$$
\Delta Z_{\text{pp}}(f) = Z_{\text{pp}}(f) - j\omega L_{\text{pp},0}
$$

What is left goes to zero at low frequencies, and its resistance is never negative. It goes between two halves of the piece of barrel.

**4. Without return vias**, only $Z_{SS}$ is left. The return current then crosses from one plane to the other as a wave that runs outwards. That is less of an obstacle than a return via 2.5 mm away: at 20 GHz in FR-4, the wave has the inductance of a cable with a shield 1.3 mm away.

It has no inductance at low frequency that could be taken off, as it goes on rising the slower the signal is. So the line gets that at a quarter of `f_max_hz`, and $\Delta Z_{\text{pp}}$ is what is left. Return vias that have more inductance than that are treated alike. This only says how much of the wave is shown as part of the line, and hardly changes the results.
:::

**Good to know**
- The leak is only added for a single via, and only where the return vias go through both planes. The two barrels of a pair carry opposite currents, so hardly anything leaks.
- `no_return_vias` says that there are none. The core solve still needs some to have a field, but from 1 to 4 mm away it hardly matters where they are: 13 vias are then 2.1 to 2.4 % from 3D (RMS). Imported boards use this.
- Copper layers have no length of their own in the circuit. What they add is their capacitance.

**In the code:** `mesh_top_core` in `slices.rs`, `make_barrel_el` and `RETURN_ON_PLANE` in `cascade.rs`, and `parallel_plate.rs`.

## 4. Pass a plane

The barrel goes through a hole in the plane, the antipad. The edge of the plane is closer to the barrel than the return vias are, and pulls some extra field to it. That is another **capacitance**, from the same side solve as the pads.

**Here:** 2.8 fF, against 49.3 fF for the pad above it. The antipad is large enough that the plane hardly matters.

**Good to know**
- A pad on a layer that the signal only passes (`unused_pads`, or `pad` in `layers`) counts here too.
- A smaller antipad adds capacitance, and lowers the impedance.

**In the code:** `extract_layer_capacitances` in `cascade.rs`.

### Why the antipad is cut from the side

A cut through the plane from above looks like the natural choice, but it takes the plane for endlessly thick. Its capacitance is per metre, so it would have to be multiplied by the thickness of the copper. A plane is much thinner than its antipad is wide, so most of the field goes from the barrel to the top and bottom of the plane near the edge. Only the side solve shows that. For a plane of 35 µm in the preset "4-layer, through-hole":

| Antipad | Added by the plane, side solve | From above, times 35 µm |
| --- | ---: | ---: |
| 0.6 mm | 74.9 fF | 12.4 fF |
| 0.8 mm | 51.6 fF | 8.7 fF |
| 1.0 mm | 39.2 fF | 7.1 fF |

The field straight across the antipad is already in the side solve, so the two must not be added up.

### The other via of a pair

The side solve turns one barrel around its axis. A round antipad is the same all the way round, so nothing is lost there. But the other via of a pair is never in the picture. It is only part of an average: the [cylinder](#how-one-side-solve-gives-every-capacitance) around the barrel gives it half of the impedance that the pair has among its return vias.

Inside a plane that is right as long as there is copper between the two antipads. It is a full ring round each barrel, and hides the other one. Once the antipads are wider than the pitch, they merge. From above, with vias of 0.3 mm that are 1.0 mm apart:

| Antipad | One via alone | One via of a pair | Difference |
| --- | ---: | ---: | ---: |
| 0.6 mm | 353 pF/m | 353 pF/m | none |
| 1.0 mm | 203 pF/m | 203 pF/m | none |
| 1.2 mm | 177 pF/m | 181 pF/m | +2 % |
| 1.4 mm | 159 pF/m | 168 pF/m | +6 % |

Above and below the plane the two vias do see each other, and there is only the average for that. [Vias](../validation/vias#wide-antipads-of-a-pair) compares the result with 3D.

### A slot round both vias

A pair can have one slot round both vias instead of a circle round each, on every layer or on some. The side solve can't show that, because it is the same all the way round one barrel. So the slot is replaced by **round antipads that hold as much charge**:

1. Solve the plane from above with the slot, and take the charge on a barrel.
2. Do the same with circles, and change their size until the charge is the same. This takes two to four solves.
3. Use that size for the side solve and the bends. Every layer with a slot has its own, and the others keep their circles.

The view from above takes the plane for endlessly thick, so its capacitance can't be used itself. But that is as wrong for the slot as for the circles, and the size where they match also fits 3D:

| Slot, vias 1.0 mm apart | Same as circles of, from above | Same as circles of, in 3D |
| --- | ---: | ---: |
| 0.8 mm | 0.87 mm | 0.87 mm |
| 0.9 mm | 0.96 mm | 0.96 mm |
| 1.0 mm | 1.05 mm | 1.05 mm |

The slot then does a little less than in 3D, and only half as much if the vias are 1.4 mm apart. So does a larger round antipad there. [Vias](../validation/vias) has the numbers.

**In the code:** `with_round_antipads` in `slices.rs`.

### How one side solve gives every capacitance

The barrel is put at 1 V, and everything around it at 0 V. The charge on the barrel is then its capacitance. Two steps turn that into one value for each layer.

**1. Share out the charge by height.** Each copper layer gets the charge on the barrel and its pads up to half-way to the next copper layer.

**2. Take off the plain barrel.** The barrel's lines from stop 3 already have the capacitance of a barrel without pads or planes. It would count twice, so it is taken off:

$$
\Delta C_k = \max\!\left(0,\; C_k - \sum_{d} \frac{2\pi \varepsilon_0 \varepsilon_{r,d}}{\ln(r_{\text{cyl}} / r_{\text{barrel}})} \, \Delta z_d\right)
$$

with the sum over the dielectrics in the share of layer $k$. What is left is what the pads and planes add:

| Layer | All the charge | Plain barrel | Left over | Used at |
| --- | ---: | ---: | ---: | --- |
| Top, pad | 62.2 fF | 12.9 fF | **49.3 fF** | Stop 2 |
| Ground | 28.6 fF | 25.8 fF | **2.8 fF** | Stop 4 |
| Inner, pad | 105.2 fF | 25.8 fF | **79.4 fF** | Stop 2 |
| Ground | 110.0 fF | 90.3 fF | **19.7 fF** | Stop 5 |
| Ground | 108.3 fF | 90.3 fF | **18.0 fF** | Stop 5 |
| Bottom, pad | 58.0 fF | 12.9 fF | **45.1 fF** | Stop 5 |

The side solve is round, but the return vias are separate posts. So they are replaced by a cylinder of radius $r_{\text{cyl}}$, which gives the barrel the same impedance as the posts do:

$$
r_{\text{cyl}} = r_{\text{barrel}} \exp\!\left(\frac{2\pi \varepsilon_0 \varepsilon_r}{C'}\right),
\qquad
C' = \frac{\sqrt{\varepsilon_r}}{c_0 \, Z}
$$

- $Z$ is the impedance of one barrel among its return vias, half of the differential impedance for a pair. The core solve finds the same thing, but the radius is needed before it has run, so it comes from a quicker calculation of its own (`coax_z0_2d`).
- That calculation needs a signal that goes through at least two planes. Here it goes through one, so $r_{\text{cyl}}$ is simply the radius of the ring of return vias, 1 mm.
- The cylinder always stays outside the pads, and outside the antipads of the planes. A pour that starts further out than the cylinder is hidden behind it.

## 5. Leave, past the stub

The signal leaves on the inner layer, but the barrel goes on to the bottom of the board. That stub is a branch with an open end, made of the same parts as before: pieces of barrel from the **core solve** and capacitances from the **side solve**. Nothing new is solved for it.

Its parts are multiplied from the inner layer down to the open end. That gives the admittance that hangs on the signal's path:

$$
Y_{\text{stub}}(f) = \frac{C_{\text{stub}}(f)}{A_{\text{stub}}(f)}
$$

Where the stub is a quarter of a wavelength long, it shorts the signal.

**Here:** the stub is 1.6 mm long. The bare barrel would short the signal at 22 GHz, but its capacitances bring that down to 16 GHz. Near there, $S_{21}$ falls to −25 dB. With all but 0.2 mm of the stub drilled away, it is −1.3 dB, most of which is [the loss of the FR-4](#loss-in-the-dielectric).

**Good to know**
- When the signal comes in below the top of the barrel, there is a stub above it too.
- The leak between planes isn't added in a stub.
- Drilling a stub away (`backdrill_top`, `backdrill_bottom`) takes its parts out of the circuit, and puts air in the side solve.

**In the code:** `StubCascade` in `cascade.rs`.

## 6. Join it all

Each part is now a small matrix (ABCD). There are only three kinds:

| Part | Matrix |
| --- | --- |
| Line: trace or barrel, with $\theta = 2\pi f \ell / v$ | $\begin{pmatrix} \cos\theta & j Z \sin\theta \\ j \sin\theta / Z & \cos\theta \end{pmatrix}$ |
| Across the path: capacitance ($Y = j\omega C$) or stub ($Y_{\text{stub}}$) | $\begin{pmatrix} 1 & 0 \\ Y & 1 \end{pmatrix}$ |
| Along the path: inductance ($Z = j\omega L$) or leak ($\Delta Z_{\text{pp}}$) | $\begin{pmatrix} 1 & Z \\ 0 & 1 \end{pmatrix}$ |

Multiplied in the order that the signal meets them, they give the whole via at one frequency:

$$
M = M_{\text{trace}} \; M_{\text{pad}} \, M_{\text{bend}} \; M_{\text{barrel}} \, M_{\text{plane}} \, M_{\text{barrel}} \; M_{\text{bend}} \, M_{\text{pad}} \; M_{\text{stub}} \; M_{\text{trace}}
$$

$S_{11}$ and $S_{21}$ follow directly from $M$. The **TDR** curve comes from $S_{11}$: a short pulse is sent into port 1, and what comes back is added up to $\rho(t)$, which gives

$$
Z(t) = Z_{\text{port}} \, \frac{1 + \rho(t)}{1 - \rho(t)}
$$

**Here:** the curve goes down to 29.2 Ω at the via, although the barrel is 71 Ω. The capacitances of the pads and the stub pull it down. With the stub drilled away as at stop 5, it is 42.1 Ω.

**Good to know**
- The pulse is the same as in the 3D solver, and the results have the same types. The two can be laid over each other.
- `via_only_abcd` leaves out the traces. The [2.5D trace impedance](./trace_impedance) puts it in the middle of a longer trace.

**In the code:** `ViaNetworkModel` and `PulseResponse` in `cascade.rs`.

## Loss in the dielectric

The FR-4 of this via has a loss tangent of 0.02. The solver works one frequency at a time, so with loss each part only gets a complex value. $s(f)$ is [the material](../derivations/3d_ec_fdtd#dielectric-loss), the same one as in 3D:

| Part | With loss |
| --- | --- |
| Barrel in one dielectric | $Z$ divided by $\sqrt{1 + \tan\delta \cdot s}$, and the wave number times it. Exact |
| Trace | The same, with the loss tangent that the trace as a whole has, as part of its field is in air |
| Pad and edge of a plane | $C$ gets $C_{\text{loss}} \cdot s$ on top |
| Stub | Made of the parts above |
| Bend | None: it is an inductance |
| Leak between the planes | None. The return vias are about 1 mm away, too close for much loss. 3D [agrees](../validation/vias#loss-of-the-dielectric) |

**What a trace or pad has as a whole** is how much its capacitance grows with the $\varepsilon_r$ of each dielectric around it, times the loss tangent of that dielectric. That is right for any mix of dielectrics, solder mask and air. The solved fields already have the answer, so nothing is solved a second time:

- **A trace** needs one number. It is the loss tangent of each material, by its share $W_i$ of the energy in the field: $\tan\delta = \sum W_i \tan\delta_i / \sum W_i$.
- **The side solve** needs one for each copper layer, so where on the barrel the loss is. It keeps the factors of its matrix, and with those it takes one more pass.

**Good to know**
- A via with loss takes 1.11 times as long. Without loss, the results are the same as if there were no loss in the solver at all.
- The values in the circuit, such as the capacitance of a pad, are those without loss.

**In the code:** `solve_feed_2d` for the traces, `slices.rs` for the side solve, and `rf_math::dielectric` for $s(f)$.

## Loss in the copper

At high frequency the current only flows in a thin skin of the copper: 0.66 µm deep at 10 GHz, and half as deep at four times the frequency. So the resistance grows with the square root of the frequency. The setting is `ViaConfig::copper_roughness_m`: `None` is perfect copper, 0 is smooth copper, and anything else is how rough it is. The presets have smooth copper.

A trace then has a series impedance per metre, on top of its inductance. It is that of a square of the surface, times the number of squares that follow each other in a metre of the line:

| Part | What | From |
| --- | --- | --- |
| A square of smooth copper | $Z_s = (1 + j) \sqrt{\pi f \mu_0 / \sigma}$: 26 mΩ of resistance at 10 GHz, and as much reactance | The $\sigma$ of the trace's layer in the stackup |
| Rough copper | $Z_s \cdot \left(1 + 7.33 \, \frac{z}{1 + z}\right)$, with $z = (1 + j) \cdot 0.06 \, R_z / \delta$ for a skin of $\delta$ | The $R_z$ in the data sheet of the foil |
| Squares in a metre | $\frac{1}{\mu_0} \cdot \frac{dL}{dn}$: how much the inductance grows when all copper recedes by $n$ (Wheeler's rule) | The field that the trace was solved with |

- **Nothing is solved a second time.** To first order the field stays when the copper recedes, so only its energy has to be worked out on a grid that is stretched a little. The field is the one without dielectric, which the inductance is from anyway.
- **Slanted sides work the same way.** The sides of etched copper cut through the cells. The grid lines through the two ends of a side move with its corners, and those between them in proportion, so the side is where it should be again. Other shapes, such as round copper beside a trace, have no result.
- **The two traces of a pair needn't be alike.** The field is that of as much current on one as comes back on the other.
- **The ground beside and under the trace counts too**, as its copper recedes with that of the trace. It has the same roughness.
- **Rough copper** is Huray's model with the "cannonballs" of [Simonovich](https://blog.lamsimenterprises.com/2019/03/29/cannonball-huray-model-demystified/), which only needs $R_z$. Its usual form has just the loss. Ours has the inductance that must go with it, or the TDR would answer before the pulse arrives. The loss is the same. At most, rough copper loses 8.3 times as much as smooth copper.

**Here:** smooth copper takes 0.09 dB of $S_{21}$ at 10 GHz and 0.14 dB at 20 GHz from the 14 mm of traces of the 4-layer preset. With an $R_z$ of 3 µm it is 0.15 and 0.28 dB. The FR-4 takes 0.46 and 0.98 dB.

**Good to know**
- **Only the traces have it.** The barrel, pads and planes are short and wide. The barrel of a 1.6 mm board has about 0.07 Ω at 20 GHz, which is 0.006 dB.
- **It holds above about 50 MHz**, where the skin is much thinner than the copper. Copper without thickness has no loss.
- **In 3D, all copper has it**, also the barrel, pads and planes, with the conductivity of the layer of the entry trace. It [loses about as much](../validation/vias#loss-of-the-copper), and makes a run take 5 to 30 % longer. Copper without thickness has a loss there too.
- The resistance also lifts the TDR along a trace: by about 0.6 Ω for a pair of 100 Ω.

**In the code:** `rf_math::copper` for the surface, `copper_loss.rs` in `engine/electrostatic_2d/src/` for the squares, and `TraceCopper` in `cascade.rs`. The [Transmission Line page](../validation/lines#loss) and Python work out the dB/m of a line from the same squares, with `rf_math::LineLoss`.

## Looking at the circuit

The 2.5D Workbench of the Via page shows it above the fields. Click a part to see how its value was
worked out, which is from `Via25dResults::working` in `working.rs`.

`ViaNetworkModel::circuit` in `circuit.rs` gives the circuit as a list, from port 1 to port 2. Each part says what it
is, its value, its layer, and which field that comes from. With that go the numbers behind it: a capacitance has all
the charge and the plain barrel from stop 4, with the heights that it was counted over, and the stub has its own parts
inside.

The page for [imported boards](./trace_impedance) shows these parts, and Python has them as
[`results.circuit`](../python/designs.md#the-circuit-of-a-via).

Which size of the via moves which part, and where that shows in the TDR, is in [Tuning a Via](./via_tuning).

## Running it

`run_sync` solves everything on one thread, for tests and Python. This via takes 0.06 s, once its traces are kept.

The app uses `Via25dConfig::start`, which gives the same results from [jobs in the background](./web_workers): the core and the side at the same time, with the picture of a slot if there is one, and the traces that aren't kept. If the width of a trace is still to be found for a target impedance, the cuts wait for it, because return vias keep clear of the traces. A via of an [imported trace](./trace_impedance) has its widths from the board, so nothing waits.

That is fast enough to try many designs. The [via optimiser](./via_tuning#the-optimiser) needs 1–2 seconds in 2.5D to bring the TDR curve as close to the target as it gets. In 3D it starts from such a fit.

## How far to trust it

Over most vias, its TDR curve is within 1.3 to 2.8 Ω of a 3D FDTD simulation (RMS), and takes 0.04 to 0.3 s instead of 7 to 46 s. [Vias](../validation/vias) has the numbers for each preset.

The app shows a caveat for the first three of these:

- **No ground planes inside the board.** The return current goes through the pour and the return vias, which a cut can't show. A single via on a 2-layer board can be off by 6 Ω.
- **Two return vias or fewer.** The leak is worked out for planes that never end. The edges of the board and the fence of vias around it would reflect some of it, so the loss is too high on boards with a fence.
- **Above the cutoff of the core** (`core_cutoff_hz`). Other waves between the planes take over there.
- **The delay is too long.** The trace goes to the middle of the via, and the pad has its full capacitance on top. So the stretch over the pad counts twice. The inductance is up to 40 % and the capacitance up to 63 % too high, against [someone else's 3D solver](../validation/vias#the-whole-via-someone-else-s-3d). The impedance is still within 10 %, unless the holes in the planes are much wider than the pads.
- **No loss in the copper of the barrel, pads and planes**, only in [that of the traces](#loss-in-the-copper).
