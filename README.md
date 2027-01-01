<p align="center">
  <a href="https://github.com/williamyang98/emlab/actions/workflows/native_app.yml"><img src="https://github.com/williamyang98/emlab/actions/workflows/native_app.yml/badge.svg" alt="native_app_workflow_status"></a>
  <a href="https://github.com/williamyang98/emlab/actions/workflows/github_pages.yml"><img src="https://github.com/williamyang98/emlab/actions/workflows/github_pages.yml/badge.svg" alt="github_pages_workflow_status"></a>
  <a href="https://github.com/williamyang98/emlab/actions/workflows/linter.yml"><img src="https://github.com/williamyang98/emlab/actions/workflows/linter.yml/badge.svg" alt="linter_workflow_status"></a>
</p>

**DISCLOSURE**: Most of this code was written or at least heavily co-written with AI agents

# Impedance Lab (EC-FDTD 3D)

A GPU electromagnetic field solver for PCB traces and antennas. You describe a board's geometry,
and it simulates how signals travel along it and radiate off it, then shows the fields, the
impedance and the radiation pattern live in 3D. It runs on the desktop, in the browser (WebGPU)
and from Python, and it is checked in more than 150 built-in scenarios, against textbook
formulas, other solvers and measurements.

Under the hood it is a 3D **Equivalent-Circuit Finite-Difference Time-Domain (EC-FDTD)** solver
written in Rust on WebGPU compute shaders.

<p align="center">
  <a href="https://williamyang98.github.io/emlab/"><strong>Try it in your browser (WebGPU)</strong></a>
  ·
  <a href="https://williamyang98.github.io/emlab/docs/">Docs</a>
  ·
  <a href="#try-it">Desktop app</a>
  ·
  <a href="#from-python">Python (<code>em_lab</code>)</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="web_app/docs/public/screenshots/workbench_3d_dark.png">
  <img alt="3D Workbench showing a 3D coaxial PCB via with live 3D fields, geometry, and layers dock" src="web_app/docs/public/screenshots/workbench_3d_light.png">
</picture>

## What you can do with it

- **Design transmission lines**: microstrips, symmetric/offset striplines, differential pairs,
  broadside pairs and coplanar guard traces with stitching vias, over solid or hatched ground planes (`Z0`,
  `Z_diff`/`Z_comm`, `ε_eff`, loss, S-parameters).
  A 2D solver follows every edit, and a 3D simulation of the same design checks it.
- **Design 3D PCB vias**: single-ended and differential vias in a ring of return vias, with
  port-1 TDR along the full signal path, two-plane core `Z0(f)`, and 2-port S-parameters. An
  optimiser tunes the traces, cage, pitch and antipad together until the whole TDR curve sits on the target impedance.
  A 2.5D solver gives a first answer for the same designs in a fraction of a second.
- **Check an imported board**: open a KiCad board or its Gerber files, pick a net or pair, and see the
  impedance and TDR curve along the trace, with its vias, gaps in the ground plane, pads and branches, in
  seconds and without a 3D simulation.
- **See what a current does to it**: pick the supplies and loads on that board, and get the voltage drop, the current in each
  via and how hot the copper gets, with its limits checked.
- **Simulate antennas**: patch and slot antennas and 1D/2D phased arrays, with their far-field
  radiation pattern in 3D and in polar cuts. The phased array page steers the beam live.
- **See inside the simulation**: the field as a 3D volume or slice, the declared geometry, the
  graded mesh it was built on, and the equivalent circuit (R, C, L) of any cell.
- **Script it from Python**, with NumPy arrays in and out.

It handles arbitrary materials (permittivity, conductivity, permeability), zero-thickness copper
sheets, lumped resistors, capacitors and inductors, and absorbing boundaries (CFS-CPML) for open
space.

### PCB via designer

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="web_app/docs/public/screenshots/via_dark.png">
  <img alt="Via designer with a stackup editor, a 3D preview, and the results of the 2.5D and 3D solvers beside each other" src="web_app/docs/public/screenshots/via_light.png">
</picture>

### Transmission line designer

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="web_app/docs/public/screenshots/transmission_line_dark.png">
  <img alt="Transmission line designer with a stackup editor, the sizes of the line, and the results of the 2D and 3D solvers beside each other" src="web_app/docs/public/screenshots/transmission_line_light.png">
</picture>

### 3D phased arrays & antenna patterns

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="web_app/docs/public/screenshots/phased_array_3d_dark.png">
  <img alt="4x4 Phased Array live EC-FDTD radiation pattern compared against theoretical Balanis model" src="web_app/docs/public/screenshots/phased_array_3d_light.png">
</picture>

## Try it

Run the desktop workbench (requires Rust 1.95+ and a Vulkan, DX12, Metal, or OpenGL GPU):

```bash
cargo run --release -p workbench_app
```

Add `-- --assistant` to let your own AI model see the app, so that you can ask it how to use it, or to fill in a design for
you. `-- --help` says what it can see and do, and how to connect it.

Or open the same workbench directly in a WebGPU browser at [williamyang98.github.io/emlab](https://williamyang98.github.io/emlab/). For local browser builds and full prerequisites, see [Contributing](CONTRIBUTING.md).

## From Python

The `em_lab` package covers everything above, from a one-line impedance to stepping the GPU solver
yourself. A trace's impedance takes a moment on the CPU:

```python
from em_lab import transmission_line_2d
from em_lab.line_design import LineConfig
from em_lab.pcb_stackup import COPPER_OZ_M, PcbStackup

board = PcbStackup.microstrip_2layer(0.8e-3, 4.4, COPPER_OZ_M)
trace = LineConfig(stackup=board, width_m=1.5e-3)
print(f"{transmission_line_2d.solve(trace).tem.z0_ohms:.1f} ohm")
# 50.9 ohm
```

A via's impedance along its path, simulated in 3D on the GPU, takes about a minute:

```python
from em_lab import gpu, via_3d

via = via_3d.ViaConfig.coax_4layer().replace(resolution_m=0.1e-3)
for region in via_3d.simulate(gpu.GpuContext(), via).tdr.regions:
    print(f"{region.name}: {region.mean_ohms:.1f} ohm")
# Entry trace: 49.3 ohm
# Entry transition: 49.8 ohm
# Via core: 47.5 ohm
# Exit transition: 47.6 ohm
# Exit trace: 49.4 ohm
```

[The guide](web_app/docs/python/index.md) covers installing it, the other designs, and simulating a
geometry of your own. [`engine/em_lab_py/examples/`](engine/em_lab_py/examples/) has complete scripts.

## How results are checked

The same scenarios run as tests (`cargo test --release -p test_catalog --test catalog`) and on the Tests page of the
workbench, each checked against an independent reference. These are the ones for the 3D solver. The 2D and 2.5D solvers,
hatched ground planes and imported boards have [theirs](web_app/docs/validation/) too:

| Group | Scenarios | Checked against |
| --- | --- | --- |
| Core verification | Dipole radiation, microstrips, X/Y/Z boundary decay | Absorption and propagation sanity checks |
| Microstrip impedance | 33, 50 and 80 Ω on FR-4, Rogers, air, zero-thickness copper | Hammerstad-Jensen, Wheeler |
| Differential pairs | 85, 100 and 120 Ω edge-coupled pairs, odd mode | Kirschning & Jansen (1984) |
| Striplines | A 50 Ω trace and a 100 Ω pair between two planes on FR-4 | Cohn |
| Coaxial cable | Round and square cables, also with the loss of FR-4 and of steel | Exact formula |
| Metal box | Resonances along X, Y and Z, and how fast a lossy filling fades | Exact formula |
| 2-port S-parameters | Stepped-impedance line | Lossless ABCD cascade |
| Lumped elements | 50 and 150 Ω loads, short, RC step, LC resonator | Γ(f), τ = RC, f₀ = 1/(2π√LC) |
| Phased arrays | Four 1D patch strips (broadside, steered, binomial, grating lobe) and two 2D 4×4 patch arrays (broadside, steered) | Balanis array factor × element pattern |
| Antennas | 10 GHz inset-fed patch, half-wave slot | Balanis resonance model, Babinet's principle |
| Mesh convergence | One line on five meshes | Grading leaves Z0 unchanged; refinement converges |
| Coaxial via | Top-to-bottom via in a ring of buried return vias, on four meshes, with a TDR trace | 2D quasi-static solve of the ring; Hammerstad-Jensen |

The solver's update equations are derived and checked symbolically in SymPy (`proofs/`), and the
equation numbers in the code, shaders and documentation are cross-checked against them.

## Documentation

- [Contributing](CONTRIBUTING.md): building, layout and pull request checklist.
- [Testing](web_app/docs/guide/testing.md): test matrix, `egui_kittest`, GPU/CI conventions and linters.
- [Validation](web_app/docs/validation/): what the solvers are compared with, how close they are, and
  what is still missing.
- [Architecture](web_app/docs/guide/architecture.md): how the solvers, designs and apps fit together.
- [Python library](web_app/docs/python/index.md): the `em_lab` guide.
- [Derivations](web_app/docs/derivations/): step-by-step maths for FDTD, EC-FDTD and CFS-CPML.
- [Design documents](web_app/docs/design/): how the larger pieces work, linked from `@design(<page>)`
  comments in the code.
- [Pitfalls](web_app/docs/pitfalls/): non-obvious constraints, linked from `@pitfall(PIT-NNN)`
  comments in the code.

## License

See [LICENSE.txt](LICENSE.txt).
