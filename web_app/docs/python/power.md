# Power on a board

[`em_lab.board_power`](./api/board_power.md) finds what happens to a board when current flows through it: the voltage that is
lost on the way, how the vias share the current, and how warm the copper gets. It runs on the CPU, in about three seconds
for a small board. [Power on a Board](../design/analysis/board_power.md) has the details, and [2.5D Current and Heat](../design/solver/electrothermal_25d.md)
how it is solved. DC Power in the app does the same by mouse.

## A supply and its loads

Open a board, and say what is connected to which pins. A supply holds a voltage, and a load takes a current:

```python
from em_lab import board_power
from em_lab.board_power import HeatConfig, Limits, Place, Port, PowerConfig
from em_lab.pcb_import import PcbBoard

MM = 1e-3
# A board that comes with this repository. `from_kicad_pcb` opens one from KiCad
board = PcbBoard.from_gerber_dir("data/boards/olimex_esp32_poe_m2/gerbers")
config = PowerConfig(
    [
        Port.supply(3.3, "L2.2", "C1.2"),  # the output of the regulator, and its ground
        Port.load(0.5, "U6.2", ["U6.1", "U6.15", "U6.38", "U6.39"], heats_board=True),
        Port.load(1.0, "EXT1.2", "EXT1.3"),  # a header, whose load is somewhere else
    ]
)
results = board_power.solve(board, config)

for load in results.loads:
    print(f"{load.label}: {load.voltage_v:.3f} V, {1e3 * load.feed.lost_v:.1f} mV lost")
print(f"{1e3 * results.total_w:.0f} mW lost in the board, {results.heat.hottest.celsius:.0f} C at most")
# U6.2: 3.286 V, 14.4 mV lost
# EXT1.2: 3.287 V, 12.6 mV lost
# 20 mW lost in the board, 104 C at most
```

- **The first pins are where the current comes out of the part, the second where it goes back.** Without the second, ground
  has no resistance.
- **Several pins of one part share the current** by how well each is connected. `load.minus.pins` says how much each has.
- **`board.net_pins("+3.3V")`** lists the pins of a net. Leave out mounting pads such as `J1.MP`, which no wire goes to.
- **`heats_board`** turns what a load draws into heat at its pads, as a chip does.

A part that the current goes through, such as a ferrite or a fuse, is a `SeriesPart`. It leads the supply on to the net behind it.

## Vias and limits

`vias` has the busiest first. What is over a limit is in `problems`:

```python
for via in results.vias[:2]:
    print(f"{via.net}: {via.current_a:.2f} A of {via.limit_a:.2f} A")

strict = config.replace(limits=Limits(drop_v=8 * MM))
for problem in board_power.solve(board, strict).problems:
    print(problem)
# +3.3V: 0.89 A of 1.29 A
# GND: 0.78 A of 1.29 A
# 14.4 mV lost on the way to U6.2 and back, above 8.0 mV
# 12.6 mV lost on the way to EXT1.2 and back, above 8.0 mV
```

The usual limit of a via is the current that would warm it by 10 K according to IPC-2221. The holes of pins are in `vias` too. They carry more, as solder and the
lead take a part of the current (`wall_share` is what is left for the copper), unless the config has `has_soldered_pins=False`. `headroom` is how many times larger all
currents could be before the first limit.

## The resistance between two places

`PowerConfig.inject` puts a current into one place and takes it out at another. A `Place.spot` is anywhere on the copper, as if a
probe touched it. `heat=None` leaves the temperature out, which is faster:

```python
demo = PcbBoard.demo_4layer_single_ended()
probes = Place.spot((0.0, 0.0), layer=0), Place.spot((20 * MM, 2 * MM), layer=6)
probe = PowerConfig.inject(1.0, *probes, heat=None)
print(f"{1e3 * board_power.solve(demo, probe).resistance_ohm():.1f} mohm")
# 30.7 mohm
```

A `layer` is a row of `PcbStackup.layers`, which counts the dielectrics too.

## Maps as arrays

`layers` has a map for each net on a layer, and `heat.layers` one for each copper layer. They are NumPy arrays, indexed `[y, x]`,
with NaN where there is no copper:

```python
import numpy as np

ground = next(m for m in results.layers if m.net == "GND" and m.layer == 1)
row, column = np.unravel_index(np.nanargmax(ground.voltage_v), ground.voltage_v.shape)
print(f"{1e3 * ground.voltage_v[row, column]:.1f} mV at the far end of ground")
print(ground.grid.nx, ground.grid.ny, ground.voltage_v.shape)
# 6.8 mV at the far end of ground
# 275 795 (795, 275)
```

`ground.grid` has the `x` and `y` of the columns and rows, for `matplotlib.pyplot.pcolormesh` for instance.
`ground.resistors` is the network itself: the resistance and the current between each cell and the next.

## Changing the scene

`solve` does these steps, and each of them is there by itself:

```text
build(board, config) ──► mesher(config).mesh(scene.scene) ──► SceneSolver25d(mesh).solve(scene.point) ──► measure(config, scene, solution)
```

So take the scene, change it and hand it back. This puts a second via beside the one of the demo board:

```python
scene = board_power.build(demo, probe)
via = scene.scene.barrels[0]
scene.scene.add_barrel(via.replace(center=(via.center[0] - 0.15 * MM, via.center[1])))
two = board_power.solve(demo, probe, scene=scene)
print(f"{1e3 * two.resistance_ohm():.1f} mohm")
print([f"{via.current_a:.2f} A" for via in two.vias])
# 29.8 mohm
# ['0.50 A', '0.50 A']
```

`mesher` takes smaller cells in the same way. `board_power.mesh` shows the cells before anything is solved, and its `gaps` where they
are too large to keep copper apart.

One mesh can be solved for many currents, which takes less time than the first:

```python
from em_lab.electrothermal_25d import Cooling, Drive, OperatingPoint, SceneSolver25d

warm = probe.replace(heat=HeatConfig())
scene = board_power.build(demo, warm)
solver = SceneSolver25d(board_power.mesher(warm).mesh(scene.scene))
for amps in (1.0, 2.0, 3.0):
    solution = solver.solve(scene.point.replace(drives={0: Drive.current(amps)}))
    print(f"{amps:.0f} A: {solution.temperatures.hottest.celsius:.0f} C")
# 1 A: 31 C
# 2 A: 50 C
# 3 A: 88 C
```

## Choosing the solver

The same mesh can be solved in two ways. `"direct"` factorises its matrix, which is exact. `"multigrid"` corrects a guess, which
needs far less time and memory for a large board. Without a `method`, it goes by how large the mesh is, and the result says what was
used:

```python
mesh = board_power.mesher(warm).mesh(scene.scene)
direct = SceneSolver25d(mesh, method="direct").solve(scene.point)
multigrid = SceneSolver25d(mesh, method="multigrid").solve(scene.point)
apart = direct.differences(multigrid)
print(apart.voltage_v < 1e-8, apart.current_a < 1e-6, apart.celsius < 1e-4)

print(board_power.solve(demo, warm).heat_solved_by.method)
print(board_power.solve(demo, warm.replace(method="multigrid")).heat_solved_by.method)
# True True True
# direct
# multigrid
```

`multigrid_from` is the size where it switches, if nobody chose. The current and the heat each go by their own:

```python
mixed = board_power.solve(demo, warm.replace(multigrid_from=20_000))
for by in (mixed.current_solved_by, mixed.heat_solved_by):
    print(by.method, "-", by.reason)
# direct - 901 unknowns, fewer than 20,000
# multigrid - 68,565 unknowns, at least 20,000
```

`differences` has the largest ones in any place. So you can check a board of your own once, and then use the faster one.

`examples/demo_board_power.py` does all of this with the Olimex board.

## Without a board

What isn't a board starts at [`em_lab.electrothermal_25d`](./api/electrothermal_25d.md): a busbar, a shunt or a heat
spreader. Draw copper on layers, and say where the current goes in and out. This is a bar of 1 mm copper in still air:

```python
from em_lab.electrothermal_25d import Contact, ContinuousScene25d, Mesher25d, PlanarShape

bar = ContinuousScene25d()
sheet = bar.add_sheet("bar", 1 * MM)
bar.add_shape(sheet, "supply", PlanarShape.rect((0, 0), (100 * MM, 10 * MM)))
ends = [Contact("supply", (sheet, PlanarShape.rect((x, 0), (x + 5 * MM, 10 * MM)))) for x in (0, 95 * MM)]
port = bar.add_port("along", ends[0], ends[1])

mesh = Mesher25d(current_cell_m=0.5 * MM, heat_cell_m=1 * MM).mesh(bar)
point = OperatingPoint(drives={port: Drive.current(60.0)}, cooling=Cooling(25.0))
solution = SceneSolver25d(mesh).solve(point)
print(f"{1e3 * solution.ports[port].voltage_v:.1f} mV, {solution.temperatures.hottest.celsius:.0f} C")
# 10.7 mV, 57 C
```

Nets go by their name. Layers, ports and barrels go by the number that `add_...` returns, which is their place in the lists
of the scene and of the solution.
