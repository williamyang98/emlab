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
and from Python, and it is validated against textbook formulas in 40 built-in scenarios.

Under the hood it is a 3D **Equivalent-Circuit Finite-Difference Time-Domain (EC-FDTD)** solver
written in Rust on WebGPU compute shaders.

## What you can do with it

- **Design transmission lines**: microstrips, symmetric/offset striplines, differential pairs,
  broadside pairs and coplanar guard traces with stitching vias (`Z0`, `Z_diff`/`Z_comm`, `ε_eff`, S-parameters).
- **Design 3D PCB vias**: coaxial and unstitched vias with port-1 TDR along the full signal path,
  two-plane core `Z0(f)`, and 2-port S-parameters. An optimiser tunes the traces, cage, pitch and
  antipad together until the whole TDR curve sits on the target impedance.
- **Simulate antennas**: patch and slot antennas and 1D/2D phased arrays, with their far-field
  radiation pattern in 3D and in polar cuts. The phased array page steers the beam live.
- **See inside the simulation**: the field as a 3D volume or slice, the declared geometry, the
  graded mesh it was built on, and the equivalent circuit (R, C, L) of any cell.
- **Script it from Python**, with NumPy arrays in and out.

It handles arbitrary materials (permittivity, conductivity, permeability), zero-thickness copper
sheets, lumped resistors, capacitors and inductors, and absorbing boundaries (CFS-CPML) for open
space.

## Try it

You need Rust 1.85+ and a GPU with Vulkan, DirectX 12, Metal or OpenGL.

```bash
cargo run --release -p workbench_app
```

This opens the workbench. Its pages are **Transmission Line**, **Via** and **Phased Array** designers,
in 3D and, for lines and vias, a faster 2D cross-section, and **Tests**, which runs the validation
scenarios.

To run the same workbench in a WebGPU browser (Chrome or Edge 113+, Firefox Nightly or
Safari 18+), see [Browser build](CONTRIBUTING.md#browser-build-wasm32).

## From Python

The `em_lab` package covers everything above, from a one-line impedance to stepping the GPU solver
yourself. A trace's impedance takes a second on the CPU:

```python
from em_lab import transmission_line_2d
from em_lab.pcb_stackup import COPPER_OZ_M, PcbStackup

board = PcbStackup.microstrip_2layer(0.8e-3, 4.4, COPPER_OZ_M)
trace = transmission_line_2d.TransmissionLine2dConfig(stackup=board, width_m=1.5e-3)
print(f"{transmission_line_2d.solve(trace).tem.z0_ohms:.1f} ohm")
# 50.9 ohm
```

A via's impedance along its path, simulated in 3D on the GPU, takes about a minute:

```python
from em_lab import gpu, via_3d

via = via_3d.ViaConfig.coax_4layer().replace(resolution_m=0.1e-3)
for region in via_3d.simulate(gpu.GpuContext(), via).tdr.regions:
    print(f"{region.name}: {region.mean_ohms:.1f} ohm")
# Entry microstrip: 49.1 ohm
# Top transition: 45.9 ohm
# Via core: 44.4 ohm
# Bottom transition: 44.3 ohm
# Exit microstrip: 49.0 ohm
```

[The guide](web_app/docs/python/index.md) covers installing it, the other designs, and simulating a
geometry of your own. [`engine/em_lab_py/examples/`](engine/em_lab_py/examples/) has complete scripts.

## How results are checked

The same scenarios run as tests (`cargo test --release -p ec_fdtd_scenarios`) and in the workbench, each
checked against an independent reference:

| Group | Scenarios | Checked against |
| --- | --- | --- |
| Core verification | Dipole radiation, microstrips, X/Y/Z boundary decay | Absorption and propagation sanity checks |
| Microstrip impedance | 33, 50 and 80 Ω on FR-4, Rogers, air, zero-thickness copper | Hammerstad-Jensen, Wheeler |
| Differential pairs | 85, 100 and 120 Ω edge-coupled pairs, odd mode | Kirschning & Jansen (1984) |
| 2-port S-parameters | Stepped-impedance line | Lossless ABCD cascade |
| Lumped elements | 50 and 150 Ω loads, short, RC step, LC resonator | Γ(f), τ = RC, f₀ = 1/(2π√LC) |
| Phased arrays | Four 1D patch strips (broadside, steered, binomial, grating lobe) and two 2D 4×4 patch arrays (broadside, steered) | Balanis array factor × element pattern |
| Antennas | 10 GHz inset-fed patch, half-wave slot | Balanis resonance model, Babinet's principle |
| Mesh convergence | One line on five meshes | Grading leaves Z0 unchanged; refinement converges |
| Coaxial via | L1-to-L4 via caged by stitching vias, on four meshes, with a TDR trace | 2D quasi-static solve of the cage; Hammerstad-Jensen |

The solver's update equations are derived and checked symbolically in SymPy (`proofs/`), and the
equation numbers in the code, shaders and documentation are cross-checked against them.

## Documentation

- [Contributing](CONTRIBUTING.md): building, testing and how the repository is laid out.
- [Architecture](web_app/docs/guide/architecture.md): how the solvers, designs and apps fit together.
- [Python library](web_app/docs/python/index.md): the `em_lab` guide.
- [Derivations](web_app/docs/derivations/): step-by-step maths for FDTD, EC-FDTD and CFS-CPML.
- [Pitfalls](web_app/docs/pitfalls/): non-obvious constraints, linked from `@pitfall(PIT-NNN)`
  comments in the code.
- API docs: `cargo doc --open`, or `npm run build:rustdocs` in `web_app/`.

## License

See [LICENSE.txt](LICENSE.txt).
