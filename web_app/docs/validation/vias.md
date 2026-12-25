# Vias

There is no formula for a whole via. So the 2.5D solver is compared with 3D, and 3D with a 2D cut through the middle of the via, where the return vias make it look like a coaxial cable. No via has been compared with a measurement.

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

- **A measurement**, best of all of the same via with and without its stub.
- **Limits for the table at the top.** Until then, a change that makes 2.5D worse goes unnoticed.
- **A real layout of its own.** The USB and Ethernet pairs of a [real board](./traces) go through one via each, but it is only a small part of their curves. The KiCad board with a pair of vias only checks that its impedance is sensible.
- **The capacitance of the pads and the barrel.** The tests only check that it is between 50 and 2000 fF.

## Where

| Where | What | In CI? |
| --- | --- | --- |
| `engine/via_3d/tests/via_25d_benchmark.rs` | 2.5D and 3D, for all presets | No, needs a GPU |
| `engine/via_3d/tests/via_pipeline.rs` | 3D and 2D, also for a pair | Meshes only |
| `engine/ec_fdtd_scenarios/src/cases/coax_via.rs` | 3D and 2D, with four cell sizes | No, needs a GPU |
| `engine/ec_fdtd_scenarios/tests/coax_via.rs` | How they get closer with finer cells | No, needs a GPU |
| `engine/via_25d/tests/via_25d_pipeline.rs` | The parts of a 2.5D via against each other | Yes |
| `engine/electrostatic_2d_scenarios/src/cases.rs` | Cuts through a via, and four 2.5D vias | Yes |
| `data/boards/via_2_layer_differential` | A pair with vias, from KiCad | Yes |
