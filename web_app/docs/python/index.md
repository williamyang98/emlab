# The em_lab Python library

`em_lab` runs this project's solvers from Python, with NumPy arrays in and out. It answers questions
such as "what is the impedance of this trace?" in one call, and lets you drive the GPU simulation
step by step when one call is not enough.

## Install

You need Python 3.10 or later. Solving in 3D also needs a GPU with Vulkan, DirectX 12 or Metal, and
its usual driver. There is no CUDA to install.

There is no release on PyPI yet. Build a wheel with [Rust](https://rustup.rs) 1.95+ and
[maturin](https://www.maturin.rs), from the root of the repository:

```bash
pip install maturin
maturin build --release --manifest-path engine/em_lab_py/Cargo.toml --out dist
pip install --find-links dist em-lab
```

The wheel works on every Python from 3.10 on, on the system it was built for. To work on the library
itself, see [Python bindings](../guide/contributing.md#python-bindings).

## A first result

The impedance of a 1.5 mm trace on a 0.8 mm FR-4 board, solved on the CPU:

```python
from em_lab import transmission_line_2d
from em_lab.line_design import LineConfig
from em_lab.pcb_stackup import COPPER_OZ_M, PcbStackup

board = PcbStackup.microstrip_2layer(0.8e-3, 4.4, COPPER_OZ_M)
trace = LineConfig(stackup=board, width_m=1.5e-3)

print(f"{transmission_line_2d.solve(trace).tem.z0_ohms:.1f} ohm")
# 50.9 ohm
```

Lengths are in metres, frequencies in hertz, times in seconds and impedances in ohms, and the names
say so: `width_m`, `f_max_hz`, `z0_ohms`.

## Which module to use

| You want | Use | Runs on |
| --- | --- | --- |
| A textbook formula | [`em_lab.rf_math`](./api/rf_math.md) | CPU, instantly |
| The impedance of a trace or pair | [`em_lab.transmission_line_2d`](./api/transmission_line_2d.md) | CPU, about a second |
| Fast 2.5D TDR, S-parameters, and core Z0 of a via | [`em_lab.via_25d`](./api/via_25d.md) | CPU, ~0.1–0.3 s |
| S-parameters and dispersion of a trace | [`em_lab.transmission_line_3d`](./api/transmission_line_3d.md) | GPU, seconds |
| TDR and S-parameters of a via with its traces | [`em_lab.via_3d`](./api/via_3d.md) | GPU, a minute or more |
| Via dimensions that match an impedance | [`optimise`](./designs.md#matching-a-via) in `via_25d` or `via_3d` | CPU, seconds, or GPU, minutes |
| S11, gain and efficiency of an antenna on a board | [`em_lab.antenna_3d`](./designs.md#an-antenna) | GPU, seconds |
| The pattern of a patch array | [`em_lab.phased_array_3d`](./api/phased_array_3d.md) | GPU, seconds |
| Voltage drop, via currents and temperature of a board | [`em_lab.board_power`](./power.md) | CPU, seconds |
| What a hatched plane changes, and why | [`em_lab.planar_mom`](./api/planar_mom.md) | CPU, about a second |
| To go on with a plot of the app | [Copy JSON](./viewing.md#from-a-plot-of-the-app) in the app | Any Python |
| Any other cross-section | [`em_lab.electrostatic_2d`](./api/electrostatic_2d.md) | CPU |
| Current and heat in any other copper | [`em_lab.electrothermal_25d`](./power.md#without-a-board) | CPU |
| Any other 3D geometry | [`em_lab.ec_fdtd_3d`](./api/ec_fdtd_3d.md) | GPU |

## How it fits together

The modules come in two layers. A **solver** module takes any geometry and gives you the fields. A
**design** module knows one kind of structure: it draws the geometry from a config, hands it to a solver,
and works out the results.

```text
config ──► scene ──► mesh ──► solve ──► results
```

`solve(config)` and `simulate(context, config)` do all of it. When that is not enough, take over at the
step you want to change, and leave the rest as it is:

| To change | Do this |
| --- | --- |
| A dimension | `config.replace(...)` |
| The geometry | Change the scene from `config.build()` and [pass it back](./designs.md#customising-a-design) |
| The mesh | Pass your own `mesher` in the same way |
| What hatched planes do in 2D | [Pass your own `planar`](./designs.md#hatched-planes) in the same way |
| What drives a 3D design, or what it records | [Run it yourself](./designs.md#running-a-design-yourself) and use its `simulation` |
| How a result is calculated | Take the raw waves or fields from the results, with `rf_math` or NumPy |
| The whole structure | Draw [your own scene](./scenes.md) |
| How a design is chosen | Write a loop, such as [a search for a target](./designs.md#hitting-a-target) |

[Architecture](../guide/architecture.md) explains the thinking behind this.

## Where to go next

- [PCB designs](./designs.md): traces, vias and arrays from a config, sweeps, and tuning to a target.
- [Power on a board](./power.md): supplies, loads, vias and temperature.
- [Your own 3D scene](./scenes.md): geometry, meshing, ports and far fields.
- [Streams and async](./streams.md): how work reaches the GPU, and how to get data back without
  slowing it down.
- [Viewing and profiling](./viewing.md): the live window, rendered images and timings.
- [API reference](./api/index.md): every class and function.

Complete scripts are in
[`engine/em_lab_py/examples/`](https://github.com/williamyang98/emlab/tree/main/engine/em_lab_py/examples).
