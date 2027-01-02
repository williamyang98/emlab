# PCB designs

The design modules go from a short config to a result. They share one pattern:

1. Describe the board with a [`PcbStackup`](./api/pcb_stackup.md#pcbstackup).
2. Make a config. Fields you leave out have working defaults.
3. Call `solve` (2D, on the CPU) or `simulate` (3D, on the GPU).

```python
from em_lab import transmission_line_2d as line_2d
from em_lab.line_design import LineConfig, Settings2d, Settings3d
from em_lab.pcb_stackup import COPPER_OZ_M, PcbStackup

MM = 1e-3
board = PcbStackup.standard_4layer(0.2 * MM, 4.2, 1.0 * MM, 4.4, COPPER_OZ_M)
cells = Settings2d(
    resolution_m=0.015 * MM,  # cell size around the copper
    max_cell_m=0.2 * MM,  # and far from it
    side_margin_m=1.5 * MM,
)
trace = LineConfig(stackup=board, width_m=0.4 * MM, settings_2d=cells)
pair = trace.replace(width_m=0.3 * MM, gap_m=0.2 * MM)

print(f"trace: {line_2d.solve(trace).tem.z0_ohms:.1f} ohm")
print(f"pair: {line_2d.solve(pair).tem.z_diff_ohms:.1f} ohm differential")
# trace: 47.6 ohm
# pair: 91.6 ohm differential
```

Set `resolution_m` yourself when your board is much thinner or thicker than the default 0.8 mm one. A
dozen cells across the dielectric below the trace is a good start.

Configs cannot be changed. `replace` returns a changed copy, so a config you pass around stays what
it was. One that is impossible to build raises `ValueError` as soon as you make it:

```python
try:
    trace.replace(width_m=-1.0)
except ValueError as error:
    print("refused")
# refused
```

Every config class has ready-made examples, and `presets()` returns them all. The line and the via have
those of the app's setup pickers, by name, for `from_preset`:

```python
stripline = LineConfig.from_preset("stripline_differential")
print(f"{stripline.label}: {line_2d.solve(stripline).tem.z_diff_ohms:.0f} ohm")
# Stripline Differential: 100 ohm
```

There are also functions for ready-made examples, such as `LineConfig.stripline_50ohm_fr4()`.

## The loss of a line

`loss` says how much weaker a signal gets for each metre, at the frequencies you give it. For a pair, that is the
differential signal. It uses the field that is already solved:

```python
line = LineConfig.from_preset("stripline_single")
solved = line_2d.solve(line)
for roughness_m in (None, 0.0, 3e-6):
    lost = line_2d.loss(line.replace(copper_roughness_m=roughness_m), solved, [10e9])
    print(f"{roughness_m}: {lost.dielectric_db_per_m[0]:.1f} + {lost.copper_db_per_m[0]:.1f} dB/m at 10 GHz")
# None: 38.2 + 0.0 dB/m at 10 GHz
# 0.0: 38.2 + 5.9 dB/m at 10 GHz
# 3e-06: 38.2 + 9.8 dB/m at 10 GHz
```

- **The dielectrics** lose as much as the `loss_tangent` of their layers says. The presets have the 0.02 of FR-4, but the
  flexible one the 0.003 of polyimide, and `LineConfig()` has none.
- **The copper** loses if `copper_roughness_m` is given. It is Rz, as in the data sheet of a foil, and 0 is smooth copper.
  The ground counts too, and copper without thickness has no loss.
- **3D measures both.** It takes up to three times as long as without loss, and nothing extra with `copper_roughness_m=None`
  and no `loss_tangent`. The results have the loss at the frequencies that were measured, in the same form:

```python
import numpy as np
from em_lab import gpu, transmission_line_3d as line_3d

context = gpu.GpuContext()
measured = line_3d.simulate(context, line).loss
in_2d = line_2d.loss(line, solved, measured.freqs_hz)
print(f"3D to 2D: {np.median(measured.dielectric_db_per_m / in_2d.dielectric_db_per_m):.2f}")
# 3D to 2D: 1.00
```

It takes longer because it runs the line again without each loss, to
[compare them](../design/solver/transmission_line#loss-in-3d).

## Comparing with a formula

`analytics()` gives the textbook result for a config, or `None` where no formula covers it. Solved and
analytical results use the same field names:

```python
formula = trace.analytics()
print(f"{type(formula).__name__}: {formula.z0_ohms:.1f} ohm")
# MicrostripAnalytics: 48.5 ohm
```

## Delay, inductance and capacitance

The `modes` of a solved line hold what its impedance and permittivity imply per metre. A single trace
has one mode, `single`. A pair has `odd` and `even`, and the same two seen from outside it as
`differential` and `common`:

```python
line = line_2d.solve(trace).tem.modes.single
print(f"{line.delay_s_per_m * 1e10:.0f} ps/cm")
print(f"{line.inductance_h_per_m * 1e7:.2f} nH/cm, {line.capacitance_f_per_m * 1e10:.2f} pF/cm")
# 59 ps/cm
# 2.83 nH/cm, 1.25 pF/cm
```

3D results have `modes` too. For a formula, make the mode yourself:
`LineMode(formula.z0_ohms, formula.eps_eff)`, from `em_lab.rf_math`.

## Sweeps

Solving releases Python's global lock, so threads give a real speed-up on the CPU solvers:

```python
from concurrent.futures import ThreadPoolExecutor

widths = [0.3 * MM, 0.4 * MM, 0.5 * MM]
with ThreadPoolExecutor() as pool:
    results = list(pool.map(line_2d.solve, [trace.replace(width_m=w) for w in widths]))

for width, result in zip(widths, results):
    print(f"{width / MM:.1f} mm: {result.tem.z0_ohms:.1f} ohm")
# 0.3 mm: 55.6 ohm
# 0.4 mm: 47.6 ohm
# 0.5 mm: 41.7 ohm
```

On the GPU, run one simulation after another on the same `GpuContext` instead. They share one
device, so threads would not make them faster.

## Simulating a line in 3D

`transmission_line_3d` takes the same `LineConfig`. It sends a pulse down the line and measures it at two
planes. It adds what a cross-section cannot show: S-parameters, dispersion and stitching vias. Etched
copper has slanted sides, as in 2D. The copper has the loss of its
`copper_roughness_m`.

Broadside traces must be right above each other, with one trace per layer and the same layers above and below them. Then
their sum and their difference are waves of their own, and one run measures both. 3D raises `ValueError` for shifted and
mirrored ones, which 2D can solve. Without planes or guards there is only the differential mode.

Give coplanar guards their `stitching` vias here. Without them the guards float, while 2D has them at ground all along
the line. On a hatched plane, a strip of ground links the vias of each guard, in 2D too.

`settings_2d` and `settings_3d` hold what only one of the solvers uses:

```python
import numpy as np
from em_lab import gpu, transmission_line_3d as line_3d

context = gpu.GpuContext()
line = LineConfig.microstrip_50ohm_fr4().replace(
    width_m=1.5 * MM, settings_3d=Settings3d(resolution_m=0.4 * MM)
)
results = line_3d.simulate(context, line)

network = results.network
passband = (network.freqs_hz > 1e9) & (network.freqs_hz < 5e9)
print(f"{results.z0_ohms:.1f} ohm")
print(f"worst |S21|: {np.abs(network.s21[passband]).min():.2f}")
# 46.7 ohm
# worst |S21|: 1.00
```

The formula gives 50 ohm for this trace. The difference is the mesh: 0.4 mm cells put fewer than four
across the trace.

`examples/demo_line_2d_3d.py` solves one line in 2D and in 3D, and prints what both give and what only one of them does.

The impedance rises a little with frequency, and `band_hz` says which frequencies a result is of. When a few percent matter,
[compare two lines](#hatched-planes) over the same ones.

### Hatched planes

Flexible boards often have a grid of bars instead of solid ground. `hatch_below` and `hatch_above` make that of the planes
right below and above the traces. Both solvers do that, and `analytics()` returns `None`.

```python
from em_lab.line_design import PlaneHatch

microstrip = LineConfig.from_preset("microstrip_single")
print(f"solid: {line_2d.solve(microstrip).tem.z0_ohms:.1f} ohm")
for hatch in (PlaneHatch(0.1 * MM, 0.3 * MM), PlaneHatch(0.2 * MM, 0.6 * MM)):
    hatched = microstrip.replace(hatch_below=hatch)
    print(f"{hatch.copper_share:.0%} copper, {hatch.gap_m / MM:.1f} mm gaps: {line_2d.solve(hatched).tem.z0_ohms:.1f} ohm")
in_3d = line_3d.simulate(context, hatched)
print(f"the last one in 3D: {in_3d.z0_ohms:.1f} ohm")
# solid: 50.2 ohm
# 44% copper, 0.3 mm gaps: 55.0 ohm
# 44% copper, 0.6 mm gaps: 60.3 ohm
# the last one in 3D: 60.0 ohm
```

The share of copper doesn't set the impedance: a finer hatch is closer to solid. Bars are at 45° to the line, or along and
across it with `angle_deg=0`. `shift_m` moves the trace sideways from where bars cross, and pairs stay centred.

3D places its ports over copper [by itself](../design/solver/transmission_line#hatched-planes-in-3d). It measures a hatched line at lower
frequencies than a solid one. To see what only the hatch changes, give the solid line the same pulse and read it over the same
frequencies:

```python
settings = Settings3d(f_max_hz=line_3d.run_settings(hatched).f_max_hz)
solid_3d = line_3d.simulate(context, microstrip.replace(settings_3d=settings))
before = solid_3d.modes_between(*in_3d.band_hz).single.z0_ohms
print(f"the hatch adds {in_3d.z0_ohms / before - 1:.0%}")
# the hatch adds 22%
```

2D gives 20 %. With both at their default settings, it would look like 17 %.

In 2D the fields and the loss tangent are those of solid planes. What the openings change is worked out from above by
[`em_lab.planar_mom`](./api/planar_mom.md), and put on top: see [how it works](../design/solver/planar_mom). `solve` does all of it, but
you can also take the steps yourself, for example with smaller cells:

```python
planar = line_2d.planar(hatched)
effect = planar.replace(cell_m=0.02 * MM).hatch_effect()
print(f"C x {effect.signal.capacitance:.3f}, L x {effect.signal.inductance:.3f}")
over_solid = line_2d.solve(microstrip)
print(f"{line_2d.with_hatches(over_solid, effect).tem.z0_ohms:.1f} ohm")
# C x 0.830, L x 1.203
# 60.4 ohm
```

`line_2d.solve(hatched, planar=...)` takes a `PlanarLine` that you changed too.

`examples/demo_hatched_ground.py` has a pair on a flexible board: what a fine and a coarse hatch do to it, the trace width that
gets its impedance back, and a check in 3D.

The `hatch` of the results also has the charge and the current on the copper from above, which the 2D Workbench
[shows](../design/solver/planar_mom#look-at-it). A pair has them for its odd mode in `signal`, and for the `even` one:

```python
effect = line_2d.solve(hatched).hatch
print(f"C x {effect.signal.capacitance:.3f}, L x {effect.signal.inductance:.3f}")
plane, layer_of_trace = effect.pictures.signal.hatched.sheets
print(plane.charge_c_per_m2.shape)  # cells along the line, cells across it
# C x 0.831, L x 1.202
# (24, 160)
```

## Choosing a resolution

`resolution_m` is the cell size where the fields matter. Smaller cells are more accurate, but halving
them in 3D makes a run roughly 16 times as much work: eight times the cells, and twice the steps.

Start coarse, then halve the resolution until the answer stops moving by more than you care about.
For a 3D line the margins follow the cells, unless you give them. `line_3d.run_settings(line)` returns what a run uses:

```python
fine_line = line.replace(settings_3d=Settings3d(resolution_m=0.2 * MM))
finer = line_3d.simulate(context, fine_line)
print(f"{finer.z0_ohms:.1f} ohm")
# 48.1 ohm
```

## Hitting a target

To find the trace width that gives 50 ohm, put the solver in a function of the width and search over
it. Impedance changes smoothly with width, so a few secant steps are enough:

```python
def find_value(measure, target, guess, tolerance, max_runs=12):
    """The value for which `measure` returns `target`, to within `tolerance`."""
    previous, value = guess, 1.1 * guess
    previous_error = measure(previous) - target
    for _ in range(max_runs):
        error = measure(value) - target
        if abs(error) <= tolerance:
            return value
        step = (previous - value) * error / (error - previous_error)
        previous, previous_error, value = value, error, value + step
    raise RuntimeError(f"no match after {max_runs} runs, last value {value}")


def formula_z0(width):
    return trace.replace(width_m=width).analytics().z0_ohms


def solved_z0(width):
    return line_2d.solve(trace.replace(width_m=width)).tem.z0_ohms


guess = find_value(formula_z0, target=50.0, guess=trace.width_m, tolerance=0.01)
width = find_value(solved_z0, target=50.0, guess=guess, tolerance=0.1)
print(f"formula: {guess / MM:.2f} mm, solved: {width / MM:.2f} mm")
# formula: 0.38 mm, solved: 0.37 mm
```

This works for any field of any config, and for any number you can compute from the results. Two habits
make it reliable:

- **Start close.** The formula costs nothing, so solve that first where there is one. From a bad guess,
  a secant step can land on a width that is not even positive.
- **Stop on the impedance, not the width.** A tolerance in ohms says when the answer is good enough.

In 3D, search on a coarse mesh to save time, but don't stop there: the mesh shifts the answer. Check the
result on a finer mesh, then search again with the target moved by the difference:

```python
def simulated_z0(design, width):
    return line_3d.simulate(context, design.replace(width_m=width)).z0_ohms


def coarse_z0(width):
    return simulated_z0(line, width)


first = find_value(coarse_z0, target=50.0, guess=line.width_m, tolerance=0.5)
fine_z0 = simulated_z0(fine_line, first)
print(f"{first / MM:.1f} mm: {fine_z0:.0f} ohm on the finer mesh")
# 1.3 mm: 52 ohm on the finer mesh

mesh_shift = fine_z0 - coarse_z0(first)
second = find_value(coarse_z0, target=50.0 - mesh_shift, guess=first, tolerance=0.5)
print(f"{second / MM:.1f} mm: {simulated_z0(fine_line, second):.0f} ohm on the finer mesh")
# 1.4 mm: 50 ohm on the finer mesh
```

To tune several fields at once, use an optimiser such as `least_squares` in SciPy, with
`diff_step=0.1`. The mesh follows the geometry, so results jump slightly as a dimension changes, and a
slope taken over a tiny step can be far off. For a via, use the [one made for it](#matching-a-via).

## A via, from its TDR

`via_3d` simulates a via between two traces, with its pads, antipads and return vias. A
[`TdrProfile`](./api/rf_math.md#tdrprofile) then gives the impedance along the path, section by
section: the entry trace, its pad (or a pair's dogbone), the via core from one trace layer to the other,
then the pad and trace on the way out. This run uses very coarse cells and short traces, to finish in seconds:

```python
from em_lab import via_3d

via = via_3d.ViaConfig.coax_4layer().replace(
    resolution_m=0.2 * MM,
    min_z_step_m=0.1 * MM,
    entry_length_m=3 * MM,
    exit_length_m=3 * MM,
    duration_s=0.4e-9,
)
results = via_3d.simulate(context, via)
for region in results.tdr.regions:
    print(f"{region.name}: {region.mean_ohms:.0f} ohm")
# Entry trace: 48 ohm
# Entry transition: 48 ohm
# Via core: 47 ohm
# Exit transition: 46 ohm
# Exit trace: 48 ohm
```

Two things to check before trusting a via's numbers:

- `results.tail_pct_of_peak` says how much was still ringing when the run ended. If it is more than a
  few percent, raise `duration_s`.
- The pulse's rise time blurs the trace, so a section much shorter than it never shows its own
  impedance. A higher `f_max_hz` sharpens it.

A via a cheap fab can build drills every hole through the board. `through_hole_4layer` places six
return vias round the barrel clear of the traces, pours ground on both signal layers, and stitches
the pour to the planes with a fence. The trace width is solved in 2D with the pour as coplanar
ground:

```python
fab = via_3d.ViaConfig.through_hole_4layer()
print([round(a) for a in fab.return_via_angles_deg()])
# [56, 304, 90, 270, 124, 236]
print(f"fence: {len(fab.fence_positions())} vias at {fab.fence_pitch_m() / MM:.2f} mm")
# fence: 32 vias at 0.71 mm
feed = fab.feed_solution()
print(f"trace: {feed.width_m / MM:.2f} mm for {feed.z_ohms:.1f} ohm")
# trace: 0.65 mm for 49.8 ohm
```

The trace at each port can have a width of its own, set or solved for an impedance. Until it is
given one, the exit trace follows the entry's setting, and `None` makes it follow again:

```python
apart = fab.replace(trace_width_m=0.6 * MM, exit_trace_width_m=0.5 * MM)
print([round(w / MM, 2) for w in (apart.trace_width_m, apart.exit_trace_width_m)])
# [0.6, 0.5]
```

The gaps work the same way: `exit_trace_gap_m` is the gap between a pair's exit traces, and
`CoplanarPour.exit_trace_gap_m` that from the exit trace to the pour.

**A dielectric has loss if it has a `loss_tangent`**, in 2.5D and in 3D. Those of the presets have 0.02, as FR-4 has.
`ViaConfig()` and the examples of `ViaConfig` that aren't presets have none, so that they can be compared with lossless
results. `None` takes it away. What is left then is lost in the copper, or leaks out between the planes:

```python
from em_lab import via_25d
from em_lab.pcb_stackup import DIELECTRIC_LOSS_TANGENT

def with_loss_tangent(via, loss_tangent):
    stackup = via.stackup
    for index, layer in enumerate(stackup.layers):
        if not layer.is_copper:
            stackup = stackup.replace_layer(index, loss_tangent=loss_tangent)
    return via.replace(stackup=stackup)

preset = via_3d.ViaConfig.from_preset("4_layer_through_hole")
for loss_tangent in (DIELECTRIC_LOSS_TANGENT["FR-4"], DIELECTRIC_LOSS_TANGENT["RO4350B"], None):
    solved = via_25d.solve(with_loss_tangent(preset, loss_tangent))
    s21 = np.interp(10e9, solved.freqs_hz, np.abs(solved.s21))
    print(f"{loss_tangent}: {20 * np.log10(s21):.2f} dB at 10 GHz")
# 0.02: -0.77 dB at 10 GHz
# 0.0037: -0.39 dB at 10 GHz
# None: -0.31 dB at 10 GHz
```

**The copper has loss if `copper_roughness_m` is given**: that of the traces, and in 3D all of it. It is Rz, as in the
data sheet of a foil: 0 is smooth copper, which the presets have. `None` is perfect copper:

```python
for roughness_m in (None, 0.0, 3e-6):
    solved = via_25d.solve(preset.replace(copper_roughness_m=roughness_m))
    s21 = np.interp(10e9, solved.freqs_hz, np.abs(solved.s21))
    print(f"{roughness_m}: {20 * np.log10(s21):.2f} dB at 10 GHz")
# None: -0.68 dB at 10 GHz
# 0.0: -0.77 dB at 10 GHz
# 3e-06: -0.83 dB at 10 GHz
```

Everything on a copper layer, its traces, pads and pour or plane, is as thick as the stackup makes
that layer. At a thickness of 0 they are thin sheets.

Which layers are poured is the stackup's to say: a copper layer that carries signal and ground
(`StackupLayer.poured_signal`, "Sig + GND" in the app) is flooded round its traces, and
`with_poured_feeds()` pours a via's entry and exit layers. Poured copper is ground for the traces,
the return vias and the fence, so a 2-layer board needs no planes. The app's setups start there:

```python
setups = via_3d.ViaConfig.presets()
two = via_3d.ViaConfig.from_preset("2_layer_through_hole")
kinds = [layer.kind for layer in two.stackup.layers]
print(len(setups), kinds[::2], len(two.return_via_positions()))
# 10 ['poured_signal', 'poured_signal'] 2
```

Change any part with `replace`: `ReturnViaRing(count=8)` or `ReturnViaRing(angles_deg=[...])` for
the ring, `StitchingFence(per_wavelength=10, freq_hz=5e9)` or `StitchingFence(pitch_m=...)` for the
fence, and `GroundVia(shape="square")` for vias that mesh with fewer cells. A setting that can't be
built, such as a return via on a trace, raises `ValueError` and says which via and why.

Every layer shares the via's `antipad_diameter_m`, `antipad_shape`, `pad_diameter_m` and `unused_pads`, until `with_layer` gives one its
own. A layer's number is its index in `stackup.layers`, as in the app. `None` makes it follow the others again:

```python
own = fab.with_layer(2, antipad_diameter_m=1.1 * MM, pad=True)
print(f"antipad on L2: {own.layers[2].antipad_diameter_m / MM:.1f} mm")
# antipad on L2: 1.1 mm
print(own.with_layer(2, antipad_diameter_m=None, pad=None) == fab)
# True
small = fab.with_layer(fab.exit_layer, pad_diameter_m=0.5 * MM)
print([round(small.pad_diameter_at(i) / MM, 1) for i in (fab.entry_layer, fab.exit_layer)])
# [0.8, 0.5]
```

`antipad_shape="slot"` gives a pair one slot round both vias instead of a circle round each, as wide as their
antipads. With `with_layer`, only one layer has it:

```python
from em_lab import via_25d

pair = via_3d.ViaConfig.from_preset("4_layer_through_hole_differential").replace(antipad_diameter_m=0.8 * MM)
slotted = pair.replace(antipad_shape="slot")
print([f"{via_25d.solve(via).tdr.z_ohms.min():.0f} ohm" for via in (pair, slotted)])
# ['83 ohm', '85 ohm']
print(slotted.slot_layers(), pair.with_layer(2, antipad_shape="slot").slot_layers())
# [0, 2, 4, 6] [2]
```

A barrel that runs past a feed layer leaves a stub, which notches S21 at its quarter wavelength.
`stubs()` lists them, and backdrilling or a blind drill shortens them:

```python
for preset in ("stub_6layer", "backdrilled_6layer", "blind_6layer"):
    stubs = getattr(via_3d.ViaConfig, preset)().stubs()
    print(preset, [f"{s.length_m / MM:.2f} mm, {s.quarter_wave_hz / 1e9:.0f} GHz" for s in stubs])
# stub_6layer ['1.60 mm, 22 GHz']
# backdrilled_6layer ['0.15 mm, 238 GHz']
# blind_6layer []
```

To make a TDR trace from waves you recorded yourself, use `tdr_profile` in
[`em_lab.rf_math`](./api/rf_math.md#tdr-profile).

## Matching a via

`optimise` finds the dimensions for you. It compares the whole TDR trace with the target, and tunes the
trace widths, the return ring, the antipads and a pair's pitch together:

```python
def worst_error(results):
    return max(abs(region.mean_ohms - 50.0) for region in results.tdr.regions)


best, matched = via_3d.optimise(context, via, target_ohms=50.0)
print(f"off by up to {worst_error(results):.0f} ohm, then {worst_error(matched):.0f}")
print(f"antipad: {via.antipad_diameter_m / MM:.1f} mm, then {best.antipad_diameter_m / MM:.1f}")
print(f"return vias: {via.return_vias.distance_m / MM:.1f} mm, then {best.return_vias.distance_m / MM:.1f}")
# off by up to 4 ohm, then 2
# antipad: 1.4 mm, then 1.6
# return vias: 1.1 mm, then 1.2
```

It takes up to `max_runs` simulations after the first, 10 unless you say otherwise. On a mesh fine
enough to trust, each can take a minute or more. The mesh shifts the answer here too, so simulate the
result once more with a smaller `resolution_m`.

`via_25d.optimise` does the same with the fast 2.5D solver, on the CPU in a second or two. It is less
accurate, but good for comparing many vias. `via_3d.optimise` starts from that solver's answer by
itself, so there is no need to run it first:

```python
from em_lab import via_25d

quick, estimate = via_25d.optimise(via, target_ohms=50.0)
print(type(quick).__name__, type(quick.via).__name__)
# Via25dConfig ViaConfig
```

Both tune the trace widths, the return vias and the antipads. `tune` names what to change instead, and all
else stays. It can also have the drills and the pad, `("thickness_m", layer)` for the height of one dielectric, and
`("antipad_diameter_m", layer)` or `("pad_diameter_m", layer)` for that of one copper layer:

```python
drilled = via_3d.ViaConfig.from_preset("6_layer_backdrilled")
wider, _ = via_25d.optimise(drilled, tune=[("antipad_diameter_m", 2), ("antipad_diameter_m", 6)])
print([round(wider.via.antipad_diameter_at(i) / MM, 1) for i in (0, 2, 4, 6)])
# [1.1, 1.5, 1.1, 1.5]
```

A pair's traces can be tuned by their gap in place of their width: `"trace_gap_m"` is the gap of the
entry traces, and `"exit_trace_gap_m"` that of the exit traces. The one you leave out stays as it is.

Check wide antipads in 3D. There the end of a trace has no ground below it, which raises its impedance, and
2.5D doesn't have that. `examples/demo_via_layers.py` shows how each layer changes a via, and the difference.

[How the optimiser works](../design/analysis/via_tuning.md#the-optimiser) explains what it does in each run.

### The circuit of a via

2.5D solves a via as a row of lines, capacitances and inductances. `circuit` has them in the order that the signal
passes them, with where each value comes from. So you can see what pulls the impedance down before you change a size:

```python
stubby = via_3d.ViaConfig.from_preset("6_layer_through_via_with_stub")
for part in via_25d.solve(stubby).circuit:
    if part.capacitance_f is not None:
        print(f"{part.kind} on layer {part.layer}: {part.capacitance_f * 1e15:.0f} fF, from the {part.source} view")
# pad on layer 0: 49 fF, from the side view
# pad on layer 2: 3 fF, from the side view
# pad on layer 4: 79 fF, from the side view
# stub on layer 4: 240 fF, from the side view
```

A stub is one part with more `parts` inside. The capacitance of a pad is what is left of `charge_f` without
`plain_barrel_f`, and `heights_m` says where in the side view it was counted. [The 2.5D
solver](../design/solver/via_25d.md) explains each kind.

### Tuning a via by hand

`measure_effects` changes each size of a via by 10 % and solves it again. So you see what a size does to this via, where
that shows in the TDR, and which part of the circuit does most of it:

```python
pair = via_3d.ViaConfig.from_preset("4_layer_through_hole_differential")
sizes = ["antipad_diameter_m", "pad_diameter_m", "via_pitch_m"]
for effect in via_25d.measure_effects(pair, sizes=sizes).sizes:
    part = effect.parts[0].before
    print(f"{effect.size}: {effect.ohms:+.1f} ohm at {effect.place}, mostly by the {part.kind} on layer {part.layer}")
# antipad_diameter_m: +1.3 ohm at via_start, mostly by the pad on layer 2
# pad_diameter_m: -2.2 ohm at via_end, mostly by the pad on layer 6
# via_pitch_m: +2.5 ohm at via_middle, mostly by the barrel on layer 3
```

`part_ohms` and `part_places` say where each part of `results.circuit` shows: how the TDR changes if only that part has
a 10 % higher value.

Leave out `sizes` for all that the via has. `with_size` gives the via with one size changed. The name of a size is the
same in both, and in `param_bounds` and `tune`.

A script can do more with `tdr_ohms`, the change along the whole curve. The curves of small changes add up, so a
least-squares fit finds the sizes that together bring the TDR closest to the target:

```python
def step(via, sizes, damping=5.0):
    effects = via_25d.measure_effects(via, sizes=sizes, step=0.05)
    root = len(effects.time_s) ** 0.5
    error = (via.port_ohms - effects.z_ohms) / root
    slopes = np.array([e.tdr_ohms / (e.after_m / e.before_m - 1) for e in effects.sizes]) / root
    changes = np.linalg.solve(slopes @ slopes.T + damping**2 * np.eye(len(sizes)), slopes @ error)
    for effect, change in zip(effects.sizes, changes):
        low, high = via.param_bounds(effect.size)
        via = via.with_size(effect.size, min(max(effect.before_m * (1 + change), low), high))
    return via, np.linalg.norm(error)


by_hand = pair
for _ in range(4):
    by_hand, error = step(by_hand, sizes)
    print(f"off by {error:.1f} ohm")
# off by 6.4 ohm
# off by 2.6 ohm
# off by 1.8 ohm
# off by 1.6 ohm
```

Keep the `damping`. A larger antipad and a smaller pad do nearly the same, so without it the fit asks for large changes
that cancel each other, and the via gets worse. A long stub rings, and its changes add up less well.

[Tuning a Via](../design/analysis/via_tuning.md) says which size to try for which fault in the TDR.

## Customising a design

A config only covers the common shapes. For anything else, take the scene it builds, change it, and hand
it back. This puts ground copper on one side of the trace, joined to the `gnd` net:

```python
from em_lab.electrostatic_2d import Shape2d

scene = line_2d.build(trace)
shapes = {scene.label_of(id): id for id in scene.shape_ids()}
(_, bottom), (edge, top) = scene.shape(shapes["trace"]).aabb

guard = Shape2d.rect((edge + 0.1 * MM, bottom), (edge + 0.6 * MM, top))
guard_id = scene.add_conductor("gnd", guard)
print(f"{line_2d.solve(trace, scene=scene).tem.z0_ohms:.1f} ohm")
# 43.0 ohm
```

Every design takes a `scene` like this, in `solve`, `simulate` and the simulation classes. The 3D ones
build a [`ContinuousScene`](./api/ec_fdtd_3d.md#continuousscene), with the ports and probes that the
results are read from. This adds a wide patch of copper to the via's top trace:

```python
from em_lab.ec_fdtd_3d import Material, Shape

board_3d = via.build()
shapes = {board_3d.label_of(id): id for id in board_3d.shape_ids()}
(_, y0, z), (end, y1, _) = board_3d.bounds_of(shapes["trace_top"])

patch = Shape.sheet_xy(z, (end - 1.5 * MM, end - 0.5 * MM), (y0 - 0.6 * MM, y1 + 0.6 * MM))
board_3d.add(Material.pec(), patch)
patched = via_3d.simulate(context, via, scene=board_3d)
before, after = (run.tdr.regions[0].min_ohms for run in (results, patched))
print(f"entry: {before:.0f} ohm, {after:.0f} with the patch")
# entry: 48 ohm, 34 with the patch
```

Things to watch:

- **The config still matters.** The results use it for the pulse, the reference impedance, the sections
  of the TDR path and a 2D via's inductance. Adding copper is fine, but to move a port, a trace or the
  barrel, change the config.
- **Small shapes need small cells.** The mesher refines around what the config describes, not around
  what you add. Pass your own, such as
  `mesher=line_2d.mesher(trace).refine(guard_id, 0.01 * MM)`.
- **Keep the labels.** The ports and probes are found by name, so keep the ones `build` made.
- **A hatched plane needs to know in 2D.** `scene` is the cut across the line, and what the openings change comes from
  `planar`. So give both the same copper:

```python
from em_lab.planar_mom import Strip

scene = line_2d.build(hatched)
shapes = {scene.label_of(id): id for id in scene.shape_ids()}
(_, bottom), (edge, top) = scene.shape(shapes["trace"]).aabb
left, right = edge + 0.1 * MM, edge + 0.6 * MM
scene.add_conductor("gnd", Shape2d.rect((left, bottom), (right, top)))

planar = line_2d.planar(hatched)
planar = planar.replace(strips=[*planar.strips, Strip(left, right)])
print(f"{line_2d.solve(hatched, scene=scene).tem.z0_ohms:.1f} ohm if only the scene has the guard")
print(f"{line_2d.solve(hatched, scene=scene, planar=planar).tem.z0_ohms:.1f} ohm")
# 54.9 ohm if only the scene has the guard
# 52.5 ohm
```

If the design's results are not the ones you want, stop using it after `build` and continue with
[your own scene](./scenes.md): mesh it, run it and read your own probes.

## An antenna

`antenna_3d` has a patch, an inverted-F and a slot. Each has a config that draws it, and all are measured the same way: S11 at
the port, and the far field around the board. This is an inverted-F for Bluetooth, with coarse cells to finish in a second:

```python
from em_lab import antenna_3d

antenna = antenna_3d.InvertedFConfig.bluetooth().replace(resolution_m=1.5 * MM, edge_cell_m=0.4 * MM)
results = antenna_3d.simulate(context, antenna)
resonance, far = results.resonance, results.far_field
print(f"{resonance.freq_hz / 1e9:.2f} GHz, {resonance.bandwidth_hz / 1e6:.0f} MHz wide")
# 2.45 GHz, 286 MHz wide
print(f"{results.worst_s11_db(2.402e9, 2.48e9):.0f} dB or less in the Bluetooth band")
# -19 dB or less in the Bluetooth band
print(f"gain {far.gain_dbi:.1f} dBi, {100 * far.efficiency:.0f} % radiated")
# gain 2.8 dBi, 92 % radiated
print(results.was_long_enough)
# True
```

`was_long_enough` is `False` if the antenna still rang at the end. Then the results are not to be trusted, so raise
`run_duration_s`. `far.xz_plane`, `far.yz_plane` and `far.sphere` have the directivity by direction.

`tune` changes the length until the antenna resonates at its `target_hz`. All else stays, so look at the match again afterwards:

```python
tuned, results = antenna_3d.tune(context, antenna.replace(target_hz=2.3e9))
print(f"arm of {tuned.shape.arm_length_m / MM:.1f} mm: {results.resonance.freq_hz / 1e9:.2f} GHz")
# arm of 22.5 mm: 2.30 GHz
```

What is near an antenna detunes it. To see how much, add it to the scene, here a lid of plastic 1 mm above the board:

```python
scene = antenna.build()
(x0, y0, _), (x1, y1, top) = scene.bounds()
lid = Shape.cuboid((x0, y0, top + 1 * MM), (x1, y1, top + 2 * MM))
scene.add(Material.dielectric("lid", 3.0), lid)
covered = antenna_3d.simulate(context, antenna, scene=scene)
print(f"{covered.resonance.freq_hz / 1e9:.2f} GHz under the lid")
# 2.37 GHz under the lid
```

### An antenna of your own

An antenna doesn't have to be one of these. `simulate` takes any object with the three methods of
[`AntennaDesign`](./api/antenna_3d.md#antennadesign): `build` draws it, `mesher` says how fine the cells are, and
`run_settings` at which frequencies to look. This is half a wavelength of strip in air, with a port in its middle:

```python
import numpy as np
from em_lab.ec_fdtd_3d import ContinuousScene, Mesher


class Dipole:
    def __init__(self, length_m):
        self.length_m = length_m
        self.half_wave_hz = 299_792_458 / (2 * length_m)

    def build(self):
        end, half = self.length_m / 2, 0.5 * MM
        scene = ContinuousScene()
        for side in ((-end, -half), (half, end)):
            scene.add(Material.pec(), Shape.sheet_xy(0.0, side, (-half, half)))
        gap = ((-half, -half, 0.0), (half, half, 0.0))
        port = scene.add_port(gap, "x", impedance_ohms=73.0)
        scene.label(port, antenna_3d.PORT_LABEL)
        box = scene.add_far_field(2, np.linspace(0.8, 1.1, 16) * self.half_wave_hz)
        scene.label(box, antenna_3d.FAR_FIELD_LABEL)
        return scene

    def mesher(self):
        return Mesher.rf_band(0.8 * self.half_wave_hz, 1.6 * self.half_wave_hz).resolution(1 * MM)

    def run_settings(self):
        return antenna_3d.AntennaRunSettings(
            f_max_hz=1.6 * self.half_wave_hz,
            run_duration_s=12 / self.half_wave_hz,
            band_hz=(0.6 * self.half_wave_hz, 1.4 * self.half_wave_hz),
            expected_resonance_hz=0.95 * self.half_wave_hz,
        )


dipole = Dipole(40 * MM)
results = antenna_3d.simulate(context, dipole)
_, z = results.match_at(results.resonance.freq_hz)
print(f"{z.real:.0f} ohm, {results.far_field.directivity_dbi:.2f} dBi")
# 73 ohm, 2.14 dBi
```

Textbooks give a thin dipole 73 ohm and 2.15 dBi.

The labels are how a run finds the port and the far-field box. Far fields are recorded only at the frequencies given to
`add_far_field`, and the one nearest to the resonance is used, so put them close together around it.

## Steering an array

`phased_array_3d` drives a grid of patches with a continuous sine and gives the pattern they radiate:

```python
from em_lab import phased_array_3d

array = phased_array_3d.PhasedArrayConfig(
    nx_elements=3, ny_elements=1, steer_theta_deg=25.0, resolution_m=1.5 * MM
)
results = phased_array_3d.simulate(context, array)
print(f"peak of {results.d_max_dbi:.0f} dBi, {results.theta_peak_deg:.0f} degrees off broadside")
# peak of 10 dBi, 20 degrees off broadside
```

The beam of three elements is so broad that its peak falls short of the 25 degrees asked for. More
elements bring it closer.

`elevation_dbi` and `azimuth_dbi` are cuts through the beam, next to the theoretical pattern in
`elevation_ref_dbi` and `azimuth_ref_dbi`.

## Running a design yourself

`simulate` hides the simulation. To watch one, stop it early or record more than it does, make the
simulation object instead:

```python
run = line_3d.TransmissionLineSimulation(context.stream(), line)
run.step(200)
partial = run.results()
print(partial.complete, run.simulation.current_step)
# False 200

results = run.run()  # the rest
print(results.complete)
# True
```

`run.simulation` is an ordinary [`Simulation`](./api/ec_fdtd_3d.md#simulation). You can add probes to
it, stream its fields or show it in a window, as the next pages describe.

An `AntennaSimulation` also has `evaluate`, which gives the far field of the run so far. `examples/demo_patch_antenna.py`
shows the radiation of a patch in a window as it builds up.
