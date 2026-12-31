# Vias

There is no formula for a whole via. So both solvers are compared with the 3D solver of someone else, and with each other. The middle of the via is also compared with a 2D cut, as the return vias make it look like a coaxial cable. No via has been compared with a measurement.

## The whole via: someone else's 3D

[Impedora](https://impedora.com) simulated vias with finite elements, which is another method than ours. We joined their half vias to whole ones: `data/simulated/impedora_vias/README.md` says how, and how uncertain that is.

L and C are the inductance and capacitance of the via, and Z is $\sqrt{L/C}$, its impedance for a slow signal. S is the largest difference in $|S_{11}|$ or $|S_{21}|$ up to 20 GHz, with the traces at both ends. The 3D cells are 0.05 mm.

| Via | 2.5D: L | C | Z | S | 3D: L | C | Z | S |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ms1_ms1`, through the board | +14 % | +33 % | −7 % | 0.23 | +5 % | +9 % | −2 % | 0.03 |
| `ms2_ms2`, thinner board | +11 % | +37 % | −10 % | 0.07 | +4 % | +8 % | −2 % | 0.02 |
| `ms1a_ms1a`, small holes | +15 % | +24 % | −4 % | 0.24 | +5 % | +7 % | −1 % | 0.02 |
| `ms2a_ms2a`, small holes | +16 % | +26 % | −4 % | 0.08 | +4 % | +7 % | −1 % | 0.02 |
| `ms1_bl1`, blind | +27 % | +30 % | −1 % | 0.09 | +8 % | +11 % | −1 % | 0.02 |
| `ms2_bl2`, blind | +39 % | +39 % | 0 % | 0.08 | −3 % | +15 % | −8 % | 0.02 |
| `ms2_bl5`, blind | +39 % | +35 % | +2 % | 0.08 | 0 % | +13 % | −6 % | 0.02 |
| `ms1_th1`, stub of 0.8 mm | +27 % | +23 % | +2 % | 0.05 | +8 % | +8 % | 0 % | 0.01 |
| `ms2_th2`, stub of 1.3 mm | +37 % | +20 % | +7 % | 0.10 | −3 % | +7 % | −5 % | 0.02 |
| `md1_md1`, pair | +17 % | +28 % | −5 % | 0.09 | +7 % | +8 % | 0 % | 0.02 |
| `ms1b_ms1b`, wide holes | +10 % | +50 % | −14 % | 0.22 | +4 % | +11 % | −3 % | 0.03 |
| `ms2b_ms2b`, wide holes | −2 % | +63 % | −22 % | 0.07 | +3 % | +10 % | −3 % | 0.02 |

**2.5D has the right impedance for most vias, but too much delay.** L and C are both too high. Most of that is the trace over the pad, which counts twice: the trace goes to the middle of the via, and the pad has its full capacitance on top. Without that stretch, the largest difference in $S$ with its phase drops from 0.15–0.28 to 0.04–0.12 up to 10 GHz. The impedance doesn't get better, though, so it can't just be left out.

With **wide holes in the planes** (the two last rows), the impedance is 14 and 22 % too low. Probably that is because the trace crosses the hole before it is over copper, which the model doesn't know.

**3D is much closer.** The size of $S_{11}$ and $S_{21}$ is within 0.03 for every via, and the impedance within 8 %. So 3D is what to go by where the two disagree, as in the next table. L and C are both still too high for most vias, so the delay is a few percent too long. With its phase, $S$ is up to 0.17 off.

| Cells | C of `ms1_ms1` | C of `ms1a_ms1a` | C of `ms2_ms2` | Z of the three |
| --- | ---: | ---: | ---: | ---: |
| 0.05 mm | +9 % | +7 % | +8 % | −1 to −2 % |
| 0.025 mm | +8 % | +6 % | +7 % | 0 to −2 % |
| No size (extrapolated), without our ports | +2 % | +1 % | +2 % | |

Our two ports add 9 to 17 fF of this, which is 4 to 5 %. The last row says that both 3D solvers agree in the end, and that joining the halves works.

**Round copper had steps before**, as each cell was either copper or not. Then C was 18 to 29 % too high with cells of 0.05 mm, and the size of $S$ up to 0.11 off. Now copper [cuts through cells](../derivations/3d_ec_fdtd#round-copper).

Both have the notch of a stub at the right frequency, to within the 1 GHz between two points.

## The whole via: 2.5D and 3D

Each preset, with cells of 0.1 mm in 3D. All are FR-4 with a loss tangent of 0.02, and perfect copper. The difference is the RMS between the two TDR curves over the via. $S_{21}$ is the lowest value in the band that the app judges a via by (`s11_limit_ghz`).

| Preset | TDR difference | $S_{21}$ in 2.5D | $S_{21}$ in 3D |
| --- | ---: | ---: | ---: |
| 6-layer, through via with stub | 1.27 Ω | −24.96 dB | −24.32 dB |
| 6-layer, backdrilled | 1.33 Ω | −1.58 dB | −1.16 dB |
| 6-layer, stripline to stripline | 1.34 Ω | −2.61 dB | −2.68 dB |
| 6-layer, top to bottom, each layer different (not a preset) | 1.50 Ω | **−3.96 dB** | −1.64 dB |
| 4-layer, through-hole, differential, 0.8 mm slots (not a preset) | 1.69 Ω | −0.90 dB | −0.99 dB |
| 4-layer, through-hole, differential | 1.80 Ω | −0.89 dB | −0.97 dB |
| 4-layer, return ring without pour (6 return vias) | 1.90 Ω | −1.32 dB | −1.15 dB |
| 2-layer, through-hole, differential | 2.06 Ω | −0.83 dB | **−4.37 dB** |
| 4-layer, through-hole (2 return vias and a fence) | 2.16 Ω | **−2.85 dB** | −1.24 dB |
| 4-layer, top to inner (2 return vias and a fence) | 2.40 Ω | **−3.04 dB** | −1.31 dB |
| 4-layer, top to inner, differential | 2.75 Ω | −1.20 dB | −1.23 dB |
| 2-layer, through-hole (no planes) | **5.90 Ω** | −4.92 dB | −7.75 dB |

The bold ones are where 2.5D shouldn't be trusted. [2.5D via solver](../design/via_25d_solver#how-far-to-trust-it) says why, and which of them the app warns about.

**Layers with an antipad or pad of their own** change the via alike in both solvers. The via with different layers also runs with all of them alike. The smaller antipads and the extra pads lower its mean impedance by 2.15 Ω in 2.5D and by 2.02 Ω in 3D. The test allows 2.5D to be 50 % off here, and fails if one of the two ignores the layers.

**A slot round both vias of a pair** raises the impedance in both solvers. The pair with slots also runs with round antipads. On average over the via, the slots add 0.97 Ω in 2.5D and 1.31 Ω in 3D, and the same 50 % is allowed. 2.5D shows less of it the further apart the vias are:

| Pitch, drill, antipad | Largest change in 2.5D | In 3D | TDR difference, round | With slots |
| --- | ---: | ---: | ---: | ---: |
| 0.7, 0.2, 0.6 mm | +1.0 Ω | +1.1 Ω | 2.3 Ω | 2.2 Ω |
| 1.0, 0.3, 0.8 mm | +1.6 Ω | +2.1 Ω | 2.0 Ω | 2.2 Ω |
| 1.0, 0.3, 1.0 mm | +0.8 Ω | +1.2 Ω | 2.3 Ω | 2.5 Ω |
| 1.4, 0.4, 1.2 mm | +1.9 Ω | +3.7 Ω | 3.8 Ω | 4.9 Ω |
| 1.4, 0.3, 0.9 mm | +2.3 Ω | +4.9 Ω | 2.8 Ω | 4.3 Ω |

These ran once, by hand, with cells of 0.05 mm and without loss. For the pair with 1.2 mm antipads, larger round ones also do twice as much in 3D as in 2.5D, so that isn't only about slots. Check slots in 3D when the vias are more than about 1 mm apart.

### Loss of the dielectric

Two presets, each as it is and without its loss. This is what the loss takes from
$|S_{21}|$. The solvers already differ a little without it, so only the difference between the two runs counts.

| Preset | Frequency | 2.5D | 3D | Difference | Limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4-layer, through-hole (traces on the surface) | 10 GHz | 0.457 dB | 0.449 dB | +1.9 % | 6 % |
| | 20 GHz | 0.975 dB | 1.020 dB | −4.4 % | 6 % |
| 6-layer, stripline to stripline (traces inside) | 10 GHz | 0.600 dB | 0.599 dB | +0.2 % | 6 % |
| | 20 GHz | 1.368 dB | 1.318 dB | +3.8 % | 6 % |

Most of it is lost in the 14 mm of traces, not in the via. The [leak between the planes](../design/via_25d_solver) has
no loss in 2.5D. That can stay: the via between striplines, which passes the most planes, doesn't lose too little.

### Loss of the copper {#loss-of-the-copper}

The same for the copper: each via with its loss and with perfect copper. A test runs the 4-layer, through-hole preset
with traces half as long again, 21 mm in all, and an $R_z$ of 3 µm:

| Frequency | 2.5D | 3D | Difference | Limit |
| ---: | ---: | ---: | ---: | ---: |
| 10 GHz | 0.222 dB | 0.231 dB | −4.0 % | 10 % |
| 20 GHz | 0.384 dB | 0.407 dB | −5.7 % | 10 % |

These ran once, by hand, with the 14 mm of traces of the presets. Each has the loss in 2.5D and then in 3D:

| Preset | Copper | 10 GHz | 20 GHz |
| --- | --- | ---: | ---: |
| 4-layer, through-hole | Smooth | 0.092 and 0.096 dB | 0.135 and 0.139 dB |
| | $R_z$ of 3 µm | 0.151 and 0.155 dB | 0.276 and 0.281 dB |
| 4-layer, through-hole, differential | Smooth | 0.107 and 0.111 dB | 0.148 and 0.158 dB |
| | $R_z$ of 3 µm | 0.185 and 0.183 dB | 0.307 and 0.326 dB |
| 6-layer, stripline to stripline | Smooth | 0.077 and 0.079 dB | 0.108 and 0.119 dB |
| | $R_z$ of 3 µm | 0.128 and 0.132 dB | 0.225 and 0.257 dB |

- **3D most often loses a little more.** There the barrel, pads and planes have a loss too. In 2.5D only the traces do.
- **The difference depends on the frequency.** The echoes between the ports and the via make $S_{21}$ go up and down, and
  not at quite the same frequencies in both. At 15 GHz, 3D loses 10 to 15 % more for the first preset.
- **Finer cells bring 3D closer.** With cells of 0.07 instead of 0.1 mm, the first preset is within 2.5 % at 10 and
  20 GHz, and 8 to 12 % off at 15 GHz.

### Wide antipads of a pair

The preset "4-layer, through-hole, differential" with other antipads on both planes, L2 and L4. The vias are 1.0 mm apart, so the last two antipads merge. This also ran once, by hand, with cells of 0.05 mm in 3D and without loss:

| Antipad | Lowest impedance in 2.5D | In 3D | Difference |
| --- | ---: | ---: | ---: |
| 0.8 mm | 83.4 Ω | 83.0 Ω | +0.4 Ω |
| 1.0 mm | 87.3 Ω | 87.9 Ω | −0.6 Ω |
| 1.2 mm | 89.7 Ω | 90.7 Ω | −1.0 Ω |
| 1.4 mm | 90.8 Ω | 92.3 Ω | −1.5 Ω |

2.5D shows less of a wide antipad than 3D. That the antipads merge isn't the reason: [it adds capacitance](../design/via_25d_solver#the-other-via-of-a-pair), which would lower the impedance in 3D. The reason isn't known yet.

### The limits of the tests

The limits are only a bit above the numbers of the presets. 3D is closer for the vias above, but nobody else has simulated these. So the limits show when one of the two changes, not when it gets worse. $S_{21}$ has no limit. Run them after changing either solver:

```bash
cargo run --release -p bench_scenarios -- -n via_25d_3d --brief   # minutes, needs a GPU
```

## The middle of the via: 3D and 2D

A via with 8 return vias around it, between two planes. 2D gives 48.67 Ω.

| Cells in 3D | Impedance | Difference | Limit |
| --- | ---: | ---: | ---: |
| 0.2 mm | 49.39 Ω | +1.5 % | 4 % |
| 0.1 mm | 49.26 Ω | +1.2 % | 4 % |
| 0.05 mm | 48.98 Ω | +0.6 % | 2 % |
| 0.025 mm | 48.92 Ω | +0.5 % | 1.5 % |

It gets closer with finer cells. A slow test extends this to cells of no size, and allows 1 % there.

The formula for a ring of thin return vias is within 0.5 % of the 2D solver. With thick ones it reads up to 5 % too high.

## What is missing

- **A via of someone else with two return vias or fewer.** All of Impedora's that we can use have four, or two for the pair. So nobody can tell yet if 2.5D or 3D is right for the bold rows of the second table.

- **A measurement**, best of all of the same via with and without its stub.
- **A real layout of its own.** The USB and Ethernet pairs of a [real board](./traces) go through one via each, but it is only a small part of their curves. The KiCad board with a pair of vias only checks that its impedance is sensible.
- **The capacitance of the pads and the barrel.** The tests only check that it is between 50 and 2000 fF.

## Where

| Where | What | In CI? |
| --- | --- | --- |
| `engine/board_scenarios/src/impedora.rs` | 2.5D and 3D against Impedora | 2.5D only |
| `data/simulated/impedora_vias/cases.json` | Impedora's vias, with their curves beside it | Yes |
| `engine/board_scenarios/src/presets.rs` | 2.5D and 3D, for all presets, with different layers, and with the loss of the dielectric or the copper | No, needs a GPU |
| `engine/via_3d/tests/via_pipeline.rs` | 3D and 2D, also for a pair | Meshes only |
| `engine/ec_fdtd_scenarios/src/cases/coax_via.rs` | 3D and 2D, with four cell sizes | No, needs a GPU |
| `engine/ec_fdtd_scenarios/tests/coax_via.rs` | How they get closer with finer cells | No, needs a GPU |
| `engine/via_25d/tests/via_25d_pipeline.rs` | The parts of a 2.5D via against each other | Yes |
| `engine/electrostatic_2d_scenarios/src/cases.rs` | Cuts through a via, and four 2.5D vias | Yes |
| `data/boards/via_2_layer_differential` | A pair with vias, from KiCad | Yes |
