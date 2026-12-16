# Impedance Lab (EC-FDTD 3D)

A GPU electromagnetic field solver for PCB traces and antennas. You describe a board's geometry,
and it simulates how signals travel along it and radiate off it, then shows the fields, the
impedance and the radiation pattern live in 3D. It runs on the desktop, in the browser (WebGPU)
and from Python, and it is validated against textbook formulas in 41 built-in scenarios.

Under the hood it is a 3D **Equivalent-Circuit Finite-Difference Time-Domain (EC-FDTD)** solver
written in Rust on WebGPU compute shaders.

## What you can do with it

- **Design transmission lines**: microstrips, symmetric/offset striplines, differential pairs,
  and coplanar guard traces with stitching vias (`Z0`, `Z_diff`/`Z_comm`, `ε_eff`, S-parameters).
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

This opens the workbench with four pages: **Tests** (runs any or all of the 41 validation
scenarios), **Phased Array 2D** (real-time 1D/2D patch beam steering), **Via 3D** (via stackup
designer with TDR, `Z0(f)` and S-parameters), and **Transmission Line 3D** (composable microstrip,
stripline, differential pair and coplanar guard designer).

To run the same workbench in a WebGPU browser (Chrome or Edge 113+, Firefox Nightly or
Safari 18+), see [Browser build](CONTRIBUTING.md#browser-build-wasm32).

## From Python

The `em_lab` package covers everything above, from a one-line impedance to stepping the GPU solver
yourself. Its guide starts at [`web_app/docs/python/index.md`](web_app/docs/python/index.md), and is
on the docs site with a full API reference. There is no PyPI release yet, so build a wheel:

```bash
pip install maturin
maturin build --release --manifest-path engine/em_lab_py/Cargo.toml --out dist
pip install --find-links dist em-lab
```

This measures a microstrip's impedance:

```python
import numpy as np
from em_lab import ec_fdtd_3d
from em_lab.rf_math import compute_port_spectrum, microstrip_hammerstad_jensen, recommended_gaussian_pulse

# A microstrip on FR-4, in metres: a ground sheet, the substrate and a trace on top.
# The board runs into the absorbing boundary at both ends, so the line looks infinite.
L, B, H, W, R = 24e-3, 8e-3, 0.8e-3, 1.5e-3, 0.2e-3
y0, y1 = (B - W) / 2, (B + W) / 2
scene = ec_fdtd_3d.ContinuousScene()
ground = scene.add(ec_fdtd_3d.Material.pec(), ec_fdtd_3d.Shape.sheet_xy(0.0, (0, L), (0, B)))
scene.add(ec_fdtd_3d.Material.fr4(), ec_fdtd_3d.Shape.cuboid((0, 0, 0), (L, B, H)))
trace = scene.add(ec_fdtd_3d.Material.pec(), ec_fdtd_3d.Shape.sheet_xy(H, (0, L), (y0, y1)))
source = scene.add_source(((4e-3, y0, 0.0), (4e-3, y1, H)), "z")
port = scene.add_line_port("x", 12e-3, trace, ground, 2 * R, 2 * R)

# Mesh it (0.2 mm cells, graded coarser in the air above) and bake it onto the GPU
mesher = (
    ec_fdtd_3d.Mesher(10e9)
    .resolution(R)
    .pml(10)
    .padding_axis("z", 2 * R, 12 * R)
    .pml_settings(epsilon_r_eff=0.5 * (ec_fdtd_3d.FR4_EPSILON_R + 1.0))
)
discrete, report = mesher.mesh(scene)
sim = discrete.bake_simulation()
src, line = sim.source(source), sim.line_port(port)

# Send a Gaussian pulse down the line, recording V and I at the port
steps = 3000
for value in recommended_gaussian_pulse(dt=sim.dt, f_max_hz=10e9, num_steps=steps):
    sim.update_source(src, float(value))
    sim.step()
    sim.sample_probes(line.handles())
v, i = line.wait_vi()

# Characteristic impedance Z0 = V(f) / I(f), against the Hammerstad-Jensen formula
f, v_f, i_f = compute_port_spectrum(v, i, sim.dt)
band = (f > 1e9) & (f < 6e9)
z0 = np.median(np.abs(v_f[band] / i_f[band]))
z0_ref = microstrip_hammerstad_jensen(W, H, ec_fdtd_3d.FR4_EPSILON_R).z0_ohms
print(f"Z0 = {z0:.1f} ohm (Hammerstad-Jensen: {z0_ref:.1f} ohm)")
# Z0 = 48.2 ohm (Hammerstad-Jensen: 50.6 ohm)
```

A trace's impedance does not need a 3D run, or a GPU. The same trace in cross-section, on the CPU:

```python
from em_lab import transmission_line_2d
from em_lab.pcb_stackup import COPPER_OZ_M, PcbStackup

board = PcbStackup.microstrip_2layer(0.8e-3, 4.4, COPPER_OZ_M)
trace = transmission_line_2d.TransmissionLine2dConfig(stackup=board, width_m=1.5e-3)
z0, z0_ref = transmission_line_2d.solve(trace).tem.z0_ohms, trace.analytics().z0_ohms
print(f"Z0 = {z0:.1f} ohm (Hammerstad-Jensen: {z0_ref:.1f} ohm)")
# Z0 = 50.9 ohm (Hammerstad-Jensen: 50.2 ohm)

# Two of them, 0.5 mm apart
pair = trace.replace(gap_m=0.5e-3)
print(f"Zdiff = {transmission_line_2d.solve(pair).tem.z_diff_ohms:.1f} ohm")
# Zdiff = 79.7 ohm
```

`em_lab.via_2d` does the same for vias, and `em_lab.electrostatic_2d` solves any cross-section.

`em_lab.transmission_line_3d`, `em_lab.via_3d` and `em_lab.phased_array_2d` simulate whole designs
in 3D on the GPU. This reads a via's impedance off its TDR trace, in about a minute:

```python
from em_lab import gpu, via_3d

via = via_3d.ViaConfig.coax_4layer().replace(resolution_m=0.1e-3)
results = via_3d.simulate(gpu.GpuContext(), via)
for region in results.tdr.regions:
    print(f"{region.name}: {region.mean_ohms:.1f} ohm")
# Entry microstrip: 49.1 ohm
# Top transition: 45.9 ohm
# Via core: 44.4 ohm
# Bottom transition: 44.3 ohm
# Exit microstrip: 49.0 ohm
```

To step a design yourself, make a `ViaSimulation(context.stream(), via)` (or the line's or array's):
its `simulation` is an ordinary `ec_fdtd_3d.Simulation`.

To watch the 3D run, use `em_lab.ui.run_visualiser(sim, on_step, geometry=(scene, discrete, report))`: it
opens the workbench window with the fields, geometry and mesh, and calls `on_step(sim, n)`,
which should advance the simulation `n` steps (the loop body above, `n` times).
[`engine/em_lab_py/examples/`](engine/em_lab_py/examples/) has fuller demos: a patch antenna,
a phased array, the traces and vias of a 4-layer board, a via's TDR, a live remote workbench
window, headless video, and a benchmark of GPU-to-CPU streaming strategies.

## How results are checked

The same 41 scenarios run headless as integration tests (`cargo test -p ec_fdtd_scenarios`) and
interactively in the workbench, each checked against a closed-form reference:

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
- [Derivations](web_app/docs/derivations/): step-by-step maths for FDTD, EC-FDTD and CFS-CPML.
- [Pitfalls](web_app/docs/pitfalls/): non-obvious constraints, linked from `@pitfall(PIT-NNN)`
  comments in the code.
- API docs: `cargo doc --open`, or `npm run build:rustdocs` in `web_app/`.

## License

See [LICENSE.txt](LICENSE.txt).
