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
| [6. Join it all](#_6-join-it-all) | S-parameters and TDR | All of the above | 28.6 Ω at the lowest |

## What is solved, and what is reused

The fifteen parts of this circuit come from four field solves and one formula. All the solves are 2D and electrostatic.

| Calculation | How often | What it gives |
| --- | --- | --- |
| **Trace solve**, a cut across the trace | Once for each trace. Kept, and only solved again when its cross-section changes | Impedance and speed of the trace |
| **Core solve**, the barrel and its return vias from above | Once | Impedance of **every** piece of barrel, also in the stub |
| **Side solve**, the barrel from the side, turned around its axis | Once | Capacitance of **every** pad and plane edge, also in the stub |
| **Bend formula** | Once for each bend | Inductance of the turn |

When the drill goes through a plane, there is also a solve of its antipad from above. That one is only a picture for the app, and no part of the circuit uses it.

## 1. Arrive on the trace

The trace is a line with the impedance and the speed that a cut across it gives. The trace on the other side is the same, with its own cut.

**Here:** both traces are 7 mm long. Their widths were chosen to make them 50 Ω, and they come out at 50.0 Ω on the top and 50.1 Ω on the inner layer.

**Good to know**
- The solve is kept for as long as the program runs. Changing the via doesn't solve the traces again.
- The pages Via 2.5D and Via 3D share it.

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

**In the code:** `transition_l` in `build_network_model`, `cascade.rs`.

## 3. Go down the barrel

Between two copper layers, the barrel and the return vias around it are like a cable. The core solve looks at them from above and gives the impedance $Z_{\text{core}}$ in one dielectric. For any other dielectric $\varepsilon_r$, it only has to be scaled:

$$
Z(\varepsilon_r) = Z_{\text{core}} \sqrt{\frac{\varepsilon_{r,\text{core}}}{\varepsilon_r}},
\qquad
v(\varepsilon_r) = \frac{c_0}{\sqrt{\varepsilon_r}}
$$

**Here:** 71 Ω. The board is FR-4 all through, so every piece of the barrel has the same impedance, and only the lengths differ.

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
:::

**Good to know**
- The leak is only added for a single via, and only where the return vias go through both planes. The two barrels of a pair carry opposite currents, so hardly anything leaks.
- Copper layers have no length of their own in the circuit. What they add is their capacitance.

**In the code:** `mesh_top_core` in `slices.rs`, `make_barrel_el` in `cascade.rs`, and `parallel_plate.rs`.

## 4. Pass a plane

The barrel goes through a hole in the plane, the antipad. The edge of the plane is closer to the barrel than the return vias are, and pulls some extra field to it. That is another **capacitance**, from the same side solve as the pads.

**Here:** 2.8 fF, against 49.3 fF for the pad above it. The antipad is large enough that the plane hardly matters.

**Good to know**
- A pad left inside the antipad (`plane_pads`), or on a signal layer that the signal only passes (`non_functional_pads`), counts here too.
- A smaller antipad adds capacitance, and lowers the impedance.

**In the code:** `extract_side_excess_capacitances` in `cascade.rs`.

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
- The cylinder always stays outside the pads and antipads.

## 5. Leave, past the stub

The signal leaves on the inner layer, but the barrel goes on to the bottom of the board. That stub is a branch with an open end, made of the same parts as before: pieces of barrel from the **core solve** and capacitances from the **side solve**. Nothing new is solved for it.

Its parts are multiplied from the inner layer down to the open end. That gives the admittance that hangs on the signal's path:

$$
Y_{\text{stub}}(f) = \frac{C_{\text{stub}}(f)}{A_{\text{stub}}(f)}
$$

Where the stub is a quarter of a wavelength long, it shorts the signal.

**Here:** the stub is 1.6 mm long. The bare barrel would short the signal at 22 GHz, but its capacitances bring that down to 16 GHz. There, $S_{21}$ falls to −24 dB. With all but 0.2 mm of the stub drilled away, it is −0.3 dB.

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

**Here:** the curve goes down to 28.6 Ω at the via, although the barrel is 71 Ω. The capacitances of the pads and the stub pull it down. With the stub drilled away as at stop 5, it is 41.8 Ω.

**Good to know**
- The pulse is the same as in the 3D solver, and the results have the same types. The two can be laid over each other.
- `via_only_abcd` leaves out the traces. The [2.5D trace impedance](./trace_impedance) puts it in the middle of a longer trace.

**In the code:** `ViaNetworkModel` and `PulseResponse` in `cascade.rs`.

## Running it

`run_sync` solves everything on one thread, for tests and Python. This via takes 0.06 s, once its traces are kept.

The app uses `Via25dConfig::start`, which gives the same results from [jobs in the background](./web_workers): the core, the side and the antipad at the same time, and the traces that aren't kept. If the width of a trace is still to be found for a target impedance, the cuts wait for it, because return vias keep clear of the traces. A via of an [imported trace](./trace_impedance) has its widths from the board, so nothing waits.

That is fast enough to try many designs. `Via25dOptimiser` changes the return ring, the antipad, the distance of a pair and the pad until the TDR curve is as close to the target as it gets, in 1–2 seconds. The [3D optimiser](./via_3d_optimiser) has the same fit, and starts from the 2.5D result.

## How far to trust it

Each preset against the 3D FDTD simulation on a 0.1 mm mesh. The difference is the RMS between the two TDR curves over the via, and $S_{21}$ is the lowest value in the band that the app judges a via by (`s11_limit_ghz`):

| Preset | 2.5D time | 3D time | Speedup | TDR difference | $S_{21}$ (2.5D / 3D) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6-layer, backdrilled | 50 ms | 69,716 ms | 1,394× | **0.56 Ω** | −0.48 / −0.26 dB |
| 6-layer, stripline to stripline | 109 ms | 19,451 ms | 179× | **1.83 Ω** | −1.28 / −1.77 dB |
| 4-layer, top to inner, differential | 185 ms | 32,261 ms | 174× | **2.36 Ω** | −0.17 / −0.24 dB |
| 6-layer, through via with stub | 170 ms | 23,714 ms | 140× | **2.51 Ω** | −24.45 / −28.08 dB |
| 4-layer, through-hole, differential | 261 ms | 29,290 ms | 112× | **2.67 Ω** | −0.08 / −0.22 dB |
| 4-layer, return ring without pour (6 ret. vias) | 144 ms | 12,431 ms | 86× | **3.00 Ω** | −0.30 / −0.10 dB |
| 2-layer, through-hole, differential | 304 ms | 31,355 ms | 103× | **3.16 Ω** | −0.03 / −3.46 dB |
| 4-layer, through-hole (2 ret. vias + RF fence) | 193 ms | 14,824 ms | 77× | **4.04 Ω** | −1.87 / −0.12 dB |
| 4-layer, top to inner (2 ret. vias + RF fence) | 112 ms | 16,555 ms | 148× | **4.24 Ω** | −1.91 / −0.13 dB |
| 2-layer, through-hole (0 planes) | 175 ms | 14,243 ms | 81× | **8.94 Ω** | −4.61 / −7.42 dB |

The command that measures this is at the top of `engine/via_3d/tests/via_25d_benchmark.rs`.

The app shows a caveat for the first three of these:

- **No ground planes inside the board.** The return current goes through the pour and the return vias, which a cut can't show. A single via on a 2-layer board can be off by 9 Ω.
- **Two return vias or fewer.** The leak is worked out for planes that never end. The edges of the board and the fence of vias around it would reflect some of it, so the loss is too high on boards with a fence.
- **Above the cutoff of the core** (`core_cutoff_hz`). Other waves between the planes take over there.
- **No losses** in the copper and the dielectric. Only the leak takes away energy.
