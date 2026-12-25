# Vias

There is no formula for a whole via. So both solvers are compared with the 3D solver of someone else, and with each other. The middle of the via is also compared with a 2D cut, as the return vias make it look like a coaxial cable. No via has been compared with a measurement.

## The whole via: someone else's 3D

[Impedora](https://impedora.com) simulated vias with finite elements, which is another method than ours. We joined their half vias to whole ones: `data/simulated/impedora_vias/README.md` says how, and how uncertain that is.

L and C are the inductance and capacitance of the via, and Z is $\sqrt{L/C}$, its impedance for a slow signal. S is the largest difference in $|S_{11}|$ or $|S_{21}|$ up to 20 GHz, with the traces at both ends. The 3D cells are 0.05 mm.

| Via | 2.5D: L | C | Z | S | 3D: L | C | Z | S |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ms1_ms1`, through the board | +17 % | +33 % | −6 % | 0.22 | −4 % | +23 % | −11 % | 0.08 |
| `ms2_ms2`, thinner board | +12 % | +37 % | −9 % | 0.06 | −2 % | +20 % | −10 % | 0.06 |
| `ms1a_ms1a`, small holes | +21 % | +24 % | −1 % | 0.20 | −4 % | +28 % | −14 % | 0.11 |
| `ms2a_ms2a`, small holes | +20 % | +26 % | −2 % | 0.09 | −1 % | +21 % | −10 % | 0.07 |
| `ms1_bl1`, blind | +29 % | +30 % | 0 % | 0.08 | +2 % | +21 % | −8 % | 0.06 |
| `ms2_bl2`, blind | +40 % | +39 % | 0 % | 0.08 | −11 % | +28 % | −17 % | 0.06 |
| `ms2_bl5`, blind | +40 % | +35 % | +2 % | 0.08 | −8 % | +26 % | −14 % | 0.07 |
| `ms1_th1`, stub of 0.8 mm | +29 % | +23 % | +2 % | 0.04 | +2 % | +18 % | −7 % | 0.07 |
| `ms2_th2`, stub of 1.3 mm | +38 % | +20 % | +7 % | 0.09 | −11 % | +18 % | −13 % | 0.07 |
| `md1_md1`, pair | +17 % | +28 % | −5 % | 0.09 | −3 % | +25 % | −12 % | 0.10 |
| `ms1b_ms1b`, wide holes | +10 % | +50 % | −14 % | 0.22 | −4 % | +24 % | −12 % | 0.07 |
| `ms2b_ms2b`, wide holes | −2 % | +63 % | −22 % | 0.07 | −1 % | +20 % | −9 % | 0.04 |

**2.5D has the right impedance for most vias, but too much delay.** L and C are both too high. Most of that is the trace over the pad, which counts twice: the trace goes to the middle of the via, and the pad has its full capacitance on top. Without that stretch, the largest difference in $S$ with its phase drops from 0.15–0.28 to 0.04–0.12 up to 10 GHz. The impedance doesn't get better, though, so it can't just be left out.

With **wide holes in the planes** (the two last rows), the impedance is 14 and 22 % too low. Probably that is because the trace crosses the hole before it is over copper, which the model doesn't know.

**3D has too much capacitance, and it depends on the cells.** Probably that is because round copper has steps as large as the cells.

| Cells | C of `ms1_ms1` | C of `ms1a_ms1a` | C of `ms2_ms2` | Z of the three |
| --- | ---: | ---: | ---: | ---: |
| 0.05 mm | +23 % | +28 % | +20 % | −10 to −14 % |
| 0.025 mm | +14 % | +14 % | +15 % | −5 to −7 % |
| No size (extrapolated), without our ports | 0 % | −4 % | +6 % | |

Our two ports add 9 to 17 fF of this, which is 4 to 5 %. The last row says that both 3D solvers agree in the end, and that joining the halves works. It also means that **3D with 0.05 mm cells isn't closer to the right impedance than 2.5D**, so don't take it as the truth in the next table.

Both have the notch of a stub at the right frequency, to within the 1 GHz between two points.

::: info S21 from 3D can have the wrong sign
Port 2 measures its voltage upwards. If the plane of the exit trace is above the trace, as on the bottom layer, $S_{21}$ comes out negative. The plots of S-parameters are in dB, so they don't show it, but the voltage plot of port 2 is upside down, and Python gets the wrong sign. The test turns it around.
:::

## The whole via: 2.5D and 3D

Each preset, with cells of 0.1 mm in 3D. The difference is the RMS between the two TDR curves over the via. $S_{21}$ is the lowest value in the band that the app judges a via by (`s11_limit_ghz`).

| Preset | TDR difference | $S_{21}$ in 2.5D | $S_{21}$ in 3D |
| --- | ---: | ---: | ---: |
| 6-layer, backdrilled | 0.56 Ω | −0.48 dB | −0.26 dB |
| 6-layer, stripline to stripline | 1.83 Ω | −1.28 dB | −1.77 dB |
| 4-layer, top to inner, differential | 2.36 Ω | −0.18 dB | −0.24 dB |
| 6-layer, through via with stub | 2.51 Ω | −24.45 dB | −28.08 dB |
| 4-layer, through-hole, differential | 2.67 Ω | −0.07 dB | −0.22 dB |
| 4-layer, return ring without pour (6 return vias) | 3.00 Ω | −0.30 dB | −0.10 dB |
| 2-layer, through-hole, differential | 3.16 Ω | −0.03 dB | **−3.46 dB** |
| 4-layer, through-hole (2 return vias and a fence) | 4.04 Ω | **−1.87 dB** | −0.12 dB |
| 4-layer, top to inner (2 return vias and a fence) | 4.24 Ω | **−1.91 dB** | −0.13 dB |
| 2-layer, through-hole (no planes) | **8.94 Ω** | −4.61 dB | −7.42 dB |

The bold ones are where 2.5D shouldn't be trusted. [2.5D via solver](../design/via_25d_solver#how-far-to-trust-it) says why, and which of them the app warns about.

::: warning No test holds these numbers
The comparison only prints this table, so it never fails. Run it after changing either solver:

```bash
cargo test --release -p via_3d --test via_25d_benchmark -- --ignored --nocapture   # 5 minutes, needs a GPU
```
:::

## The middle of the via: 3D and 2D

A via with 8 return vias around it, between two planes. 2D gives 48.67 Ω.

| Cells in 3D | Impedance | Difference | Limit |
| --- | ---: | ---: | ---: |
| 0.2 mm | 45.54 Ω | −6.4 % | 15 % |
| 0.1 mm | 46.25 Ω | −5.0 % | 8 % |
| 0.05 mm | 46.59 Ω | −4.3 % | 6 % |
| 0.025 mm | 47.33 Ω | −2.8 % | 4 % |

It gets closer with finer cells, but stays low. A slow test extends this to cells of no size, and allows 2.5 % there.

The formula for a ring of thin return vias is within 0.5 % of the 2D solver. With thick ones it reads up to 5 % too high.

## What is missing

- **A via of someone else with two return vias or fewer.** All of Impedora's that we can use have four, or two for the pair. So nobody can tell yet if 2.5D or 3D is right for the bold rows of the second table.

- **A measurement**, best of all of the same via with and without its stub.
- **Limits for the table at the top.** Until then, a change that makes 2.5D worse goes unnoticed.
- **A real layout of its own.** The USB and Ethernet pairs of a [real board](./traces) go through one via each, but it is only a small part of their curves. The KiCad board with a pair of vias only checks that its impedance is sensible.
- **The capacitance of the pads and the barrel.** The tests only check that it is between 50 and 2000 fF.

## Where

| Where | What | In CI? |
| --- | --- | --- |
| `engine/via_3d/tests/impedora.rs` | 2.5D and 3D against Impedora. The ignored test prints the tables. | 2.5D only |
| `data/simulated/impedora_vias/cases.json` | Impedora's vias, with their curves beside it | Yes |
| `engine/via_3d/tests/via_25d_benchmark.rs` | 2.5D and 3D, for all presets | No, needs a GPU |
| `engine/via_3d/tests/via_pipeline.rs` | 3D and 2D, also for a pair | Meshes only |
| `engine/ec_fdtd_scenarios/src/cases/coax_via.rs` | 3D and 2D, with four cell sizes | No, needs a GPU |
| `engine/ec_fdtd_scenarios/tests/coax_via.rs` | How they get closer with finer cells | No, needs a GPU |
| `engine/via_25d/tests/via_25d_pipeline.rs` | The parts of a 2.5D via against each other | Yes |
| `engine/electrostatic_2d_scenarios/src/cases.rs` | Cuts through a via, and four 2.5D vias | Yes |
| `data/boards/via_2_layer_differential` | A pair with vias, from KiCad | Yes |
