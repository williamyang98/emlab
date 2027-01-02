# Validation

What the results of our solvers are compared with, how close they are, and what is still missing. How to run and write tests is in [Testing](../guide/testing).

## What we have

Each cell has the largest difference. "Missing" is where a new case would help.

| | Formula | Another of our solvers | Someone else's solver | Real layout | Measurement |
| --- | --- | --- | --- | --- | --- |
| [Single line](./lines) | 2D: 1.9 %, 3D: 7.7 % | 2.5D and 3D: 3.2 % | Missing | Missing | Missing |
| [Pair](./lines) | 2D: 2.6 %, 3D: 3.8 % | 2.5D and 3D, over a gap: 3.9 % | Missing | USB and Ethernet, against 3D: 6.7 % | Missing |
| [Via](./vias) | Only for its return vias | 2.5D and 3D: 1.1 to 6.7 Ω | Impedance in 2.5D: 22 %, in 3D: 8 % | Only as part of those two pairs | Missing |
| [Branch](./traces) | Missing | Only on a real layout | Missing | Open stub, against 3D: 8.2 % | The same stub: about 10 % in frequency |
| [Gap in a plane](./traces) | Missing | 2.5D and 3D: 8.5 % | Missing | Only as part of the USB pair | Missing |
| [Antenna](./antennas) | 3D: 4 % in frequency | Missing | Missing | Missing | Two inverted-Fs in 3D: 1.6 % in frequency |
| [Hatched plane](./lines#hatched-planes) | Missing | 2D and 3D, what it adds to the impedance: 2.9 % | Single trace in 2D: 0.3 % | Missing | Pair in 2D: 10 %, what its place changes: 1.2 % |
| [Warm trace](./power) | [Heat along a board](../design/solver/electrothermal_25d#how-close-it-is): 4 %, [between two planes](./power#boards-with-four-layers): 5 % | Missing | TRM, in 3D: 9 %, and 18 % with four layers | Missing | The charts of IPC-2152: 15 % up to 30 K, 24 % at 60 K |
| Losses | In a material: 1.3 %. In copper, 2D: 3.8 %, 3D: 5.2 % | [2D and 3D lines](./lines#loss): 7.4 %, [2.5D and 3D vias](./vias#loss-of-the-dielectric): 5.7 % | [Copper over a hatched plane](./lines#against-what-others-published), 2D: 4 % | Missing | Missing |

The columns are in order of how much they prove:

- **A formula** is independent of our code, but only exists for simple shapes, and has an error of its own.
- **Another of our solvers** can do any shape. But both could share a mistake, such as the wrong idea of what a port is.
- **Someone else's solver** shares no code with ours, and can do any shape too. It still solves what we think the board is, and can have mistakes of its own.
- **A real layout** has what nobody thinks of making up: teardrops, slanted traces, pads that touch. The expected result is still our own.
- **A measurement** is the only one that includes everything we left out. It is also the hardest to learn from, as a real board isn't quite as its files say. So when a measured case fails, compare it with 3D before changing a solver.

The differences are from 26 December 2026 to 2 January 2027. The tests only hold the limits, so a difference can change without a test failing.

## What would help most

1. **A measured pair over a solid plane**: S-parameters or a TDR curve, with its layout and stackup. USB, Ethernet and most other fast signals are pairs. The one that we have is over a hatched plane, with nominal dimensions, and only its impedance is known.
2. **A measured via**, best of all once with a stub and once without.
3. **A second measured board with a single trace.** With only one, we can't tell if its 10 % are from us or from that board.
4. **A measured line that is long enough to show losses.** Lines and vias have loss in the copper too, but how roughness adds to it is from the literature.
5. **A measured antenna on a board that is described completely.** For the two that we have, we had to measure the board in a photo, and for one even assume its thickness.

`data/README.md` has the steps for adding a measured board, which licences rule one out, and how to quote numbers from a paper that can't be shared.

## The basics

What every other result depends on.

| Case | Compared with | Difference | Limit |
| --- | --- | --- | --- |
| Capacitance between two plates, 2D | Exact formula | 0.0 % | 0.5 % |
| Coaxial cable, 2D: impedance | Exact formula | 0.02 % | 3 % |
| Coaxial cylinder, 2D: capacitance | Exact formula | 0.1 % | 1.5 % |
| Sphere in a sphere, 2D around an axis: capacitance | Exact formula | 0.00 % | 0.05 % |
| Thin disc over a plane, 2D around an axis: capacitance | Love's equation, which is exact | 0.12 % | 0.2 % |
| [Round wires, cables and thin striplines](./lines#exact-cross-sections-in-2d), 2D: impedance | Exact formula | −0.4 to +0.01 % | 0.05 to 0.6 % |
| Resistor and capacitor, 3D: rise and final voltage | Exact formula | 0.01 % | 3 % and 0.1 % |
| Coil and capacitor, 3D: resonance | Exact formula | 0.015 % | 1 % |
| Metal box, 3D: three resonances, with the field along X, Y and Z | Exact formula | −0.15 %, with half the cell size −0.04 % | 0.25 %, 0.06 % |
| The same box with a filling that conducts: how fast it fades | Exact formula | 0.01 % | 0.1 % |
| The same box with FR-4 and its loss tangent: how fast it fades | Exact formula | −0.2 % | 0.18 to 0.35 % |
| [Coaxial cable filled with FR-4](./lines#coaxial-cable), 3D: loss at 5, 10 and 20 GHz | Exact formula | +1.2 % | 2 % |
| The same box with a filling of μr 2: resonances | Exact formula | −0.20 % | 0.25 % |
| [Round and square coaxial cable](./lines#coaxial-cable), 3D: impedance | Exact formula | −2.2 to +1.2 % | 3 to 0.56 % |
| Line into the absorbing boundary, along X, Y and Z: what is left inside | Nothing should be left | −57 dB | −50 dB |
| Dipole in free space: energy that is left | Nothing should be left | −58 dB | −15 dB |

**The box is off by exactly what its cells explain.** Waves in a grid are a little slow. In air, theory gives the same three frequencies as our solver to 0.1 MHz, for both cell sizes. The limits are what theory allows for cells of this size, so they weren't fitted to the results.

**With a loss tangent, a wave loses the same part of itself in each period.** So one that is 0.2 % slow in the grid also fades 0.2 % more slowly. That is all of the difference here.

| Where | In CI? |
| --- | --- |
| `engine/electrostatic_2d_scenarios/src/cases.rs` and `exact.rs` | Yes |
| `engine/ec_fdtd_scenarios/src/cases/basic.rs` | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/cpml_line.rs` | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/lumped_circuits.rs` | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/metal_box.rs` | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/coax_line.rs` | No, needs a GPU |

## Adding a case

- **What belongs here:** tests that compare a result, such as an impedance, S-parameters or a radiation pattern. Tests of the mesh, the settings or the UI don't.
- **Where:** on the page of what is simulated. Name its file under "Where", and update the table above if it fills a gap or changes the largest difference.
- **What stays elsewhere:** the setup of a measured board, or of someone else's simulation, is in its README in `data/`, and the limits are in the tests. Only change the numbers here after running the case.
- **What is checked:** `python -m proofs.run_tests -n validation` fails if a 3D scenario or something in `data/` isn't on any of these pages. It can't check the numbers, or find other tests.

To see the differences of all scenarios again:

```bash
cargo run --release -p bench_scenarios -- --solver 2d --brief   # seconds
cargo run --release -p bench_scenarios -- --solver power --brief  # half a minute
cargo run --release -p bench_scenarios -- --solver 25d --brief  # minutes, needs a GPU for some
cargo run --release -p bench_scenarios -- --solver 3d --brief   # minutes, needs a GPU
```
