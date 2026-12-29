# Your own 3D scene

When no [design](./designs.md) fits, describe the geometry yourself with
[`em_lab.ec_fdtd_3d`](./api/ec_fdtd_3d.md). The steps are always the same:

```text
ContinuousScene ──► Mesher ──► DiscreteScene ──► Simulation
 shapes, metres      rules      cells             on the GPU
```

This page measures the impedance of a microstrip that way.

## Describe the geometry

A [`ContinuousScene`](./api/ec_fdtd_3d.md#continuousscene) holds shapes in metres. Later shapes paint
over earlier ones, and `remove` carves back to air:

```python
from em_lab.ec_fdtd_3d import ContinuousScene, Material, Mesher, Shape

LENGTH, WIDTH, HEIGHT = 24e-3, 8e-3, 0.8e-3
TRACE, CELL = 1.5e-3, 0.2e-3
y0, y1 = (WIDTH - TRACE) / 2, (WIDTH + TRACE) / 2

scene = ContinuousScene()
ground = scene.add(Material.pec(), Shape.sheet_xy(0.0, (0, LENGTH), (0, WIDTH)))
scene.add(Material.fr4(), Shape.cuboid((0, 0, 0), (LENGTH, WIDTH, HEIGHT)))
trace = scene.add(Material.pec(), Shape.sheet_xy(HEIGHT, (0, LENGTH), (y0, y1)))
```

Ports, sources and probes are declared in metres too. Each call returns an id, which you use to find
the result later:

```python
source = scene.add_source(((4e-3, y0, 0.0), (4e-3, y1, HEIGHT)), "z")
port = scene.add_line_port("x", 12e-3, trace, ground, margin_across=2 * CELL, margin_above=2 * CELL)
```

| To add | Use |
| --- | --- |
| A matched 50 ohm feed that also measures | `add_port` |
| Voltage and current on a transmission line | `add_line_port` |
| A resistor, capacitor, inductor or short | `add_resistor`, `add_capacitor`, `add_inductor`, `add_short` |
| One voltage, current or field component over time | `add_probe` |
| The radiated far field | `add_far_field` |

## Mesh it

A [`Mesher`](./api/ec_fdtd_3d.md#mesher) puts grid lines on the edges of your shapes, and small cells
only where they are needed. Its methods return a new mesher, so they chain:

```python
mesher = (
    Mesher(f_max_hz=10e9)
    .resolution(CELL)  # cell size in the densest material
    .padding_axis("z", 2 * CELL, 12 * CELL)  # air below and above
    .pml(10)  # cells that absorb outgoing waves, on every face
    .pml_through_axis("x", True, True)  # the board runs into them at its ends
    .pml_through_axis("y", True, True)  # and at its sides
    .pml_settings(epsilon_r_eff=2.7)  # so match them to it
)
discrete, report = mesher.mesh(scene)
for warning in report.warnings:
    print(warning)
# -z PML clearance (0.40 mm) is below lambda/4 (7.49 mm at 10.00 GHz)
# +z PML clearance (2.40 mm) is below lambda/4 (7.49 mm at 10.00 GHz)
```

Always read `report.warnings`: it lists cells that are too coarse, shapes that fell between grid lines
and anything else that could make the result wrong. The two here say that the absorbing boundary is
close above and below. An antenna would need more room, but a trace keeps its fields near the board.

[PIT-007](../pitfalls/PIT-007.md) explains the rules behind the warnings. For antennas, start from
`Mesher.rf_band(f_min_hz, f_max_hz)`, which already follows them.

## Run it

Baking puts the scene on the GPU. Look up what you declared by its id:

```python
from em_lab.rf_math import recommended_gaussian_pulse

sim = discrete.bake_simulation()
drive, line = sim.source(source), sim.line_port(port)

for value in recommended_gaussian_pulse(dt=sim.dt, f_max_hz=10e9, num_steps=3000):
    sim.update_source(drive, float(value))
    sim.step()
    sim.sample_probes(line.handles())
v, i = line.wait_vi()
```

A probe only records when you sample it. The three calls in the loop queue work for the GPU and return
at once, and `wait_vi` waits for the samples: [Streams and async](./streams.md) has the details.

## Read the result

`em_lab.rf_math` turns the recorded waveforms into frequency-domain results:

```python
import numpy as np
from em_lab.rf_math import compute_port_spectrum

f, v_f, i_f = compute_port_spectrum(v, i, sim.dt)
band = (f > 1e9) & (f < 6e9)
print(f"{np.median(np.abs(v_f[band] / i_f[band])):.1f} ohm")
# 48.2 ohm
```

Two line ports and `extract_two_port_network` give S-parameters, the propagation constant and the
effective permittivity.

## Far fields

`add_far_field` records the fields on a box around an antenna, at the frequencies you name. Evaluate
it in any directions afterwards. Call `sample_probe` after every step: it skips the steps that aren't needed
for the mesher's highest frequency, so don't drive anything above that. This is a short dipole, driven at its centre:

```python
FREQ = 10e9
dipole = ContinuousScene()
for z in (-3e-3, 0.5e-3):
    dipole.add(Material.pec(), Shape.cuboid((-0.25e-3, -0.25e-3, z), (0.25e-3, 0.25e-3, z + 2.5e-3)))
feed = dipole.add_port(((0, 0, -0.5e-3), (0, 0, 0.5e-3)), "z", impedance_ohms=50.0)
box = dipole.add_far_field(3, [FREQ])  # 3 cells inside the absorbing boundary

discrete, report = Mesher.rf_band(8e9, 12e9).max_cell(1.5e-3).mesh(dipole)
sim = discrete.bake_simulation()
feed, box = sim.port(feed), sim.far_field(box)

for step in range(1500):
    ramp = min(1.0, step * sim.dt * FREQ / 3)
    value = ramp * np.sin(2 * np.pi * FREQ * step * sim.dt)
    sim.update_source(feed.source, feed.source_value(value))
    sim.step()
    sim.sample_probe(box)

pattern = sim.eval_ntff_sphere(box, n_theta=37, n_phi=72).wait()
gain = pattern.directivity_dbi[0]
strongest = np.degrees(pattern.theta_rad[gain.argmax()])
print(f"{gain.max():.1f} dBi, {strongest:.0f} degrees from the wire")
# 1.9 dBi, 90 degrees from the wire
```

An ideal short dipole has 1.76 dBi, in the plane across the wire.

## Building a grid by hand

[`DiscreteScene`](./api/ec_fdtd_3d.md#discretescene) can also be made directly, in cells instead of
metres. Its materials are NumPy arrays, in `(z, y, x)` order, that you write into:

```python
from em_lab.ec_fdtd_3d import DiscreteScene

grid = DiscreteScene(size=(64, 48, 32), cell_spacing=(1e-3, 1e-3, 1e-3), pml=8)
grid.epsilon_r[:16, :, :] = 4.4
grid.add_pec_sheet("z", plane_index=8, u_range=(8, 56), v_range=(8, 40))
sim = grid.bake_simulation()
print(sim.size)
# (64, 48, 32)
```

Sizes and offsets are `(x, y, z)`; arrays are `(z, y, x)`, the order NumPy stores them in.
