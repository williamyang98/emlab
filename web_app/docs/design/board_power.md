# Power on a Board

How `engine/board_power` finds what happens when current flows through an imported board: the voltage drop, how the current
spreads over planes and vias, the power that is lost, and how hot that makes the board. It uses `engine/electrothermal_25d`,
which solves current and heat in stacked sheets of copper and knows no boards.

## In short

Say what is connected to which pins: supplies with a voltage, and loads with a current. Everything else is a result:

```rust
let config = PowerConfig {
    ports: vec![
        Port::supply(3.3, [Place::pin("L2.2")], [Place::pin("C22.2")]),
        Port::load(0.5, [Place::pin("U6.2")], ["U6.1", "U6.15", "U6.38", "U6.39"].map(Place::pin)),
    ],
    ..PowerConfig::default()
};
let results = analyze(&board, &config)?;
```

The second list of each is where the current returns, see [Ports](#ports). If it is empty for all of them, ground has no
resistance. Set `heats_board` of a load to turn its power into heat at its pads. For the resistance between two places,
`PowerConfig::inject(3.0, from, to)` puts 3 A into one and takes it out at the other.

| Result | What it says |
| --- | --- |
| `ports` | Voltage and current of each supply and load, and the current of each pin. A load also has a `feed`: its supply, and what is lost on the way there and back |
| `vias` | Current, limit, power and temperature of each via, with the busiest first |
| `layers` | Voltage and current density all over each net |
| `heat` | Temperature of each layer, the hottest place, and how much heat leaves at the top and bottom |
| `problems` | The limits that are broken: temperature, current of a via, voltage drop, or a board that heats up without end |
| `headroom` | How many times larger the currents could be before the first limit |

The supply of the [Olimex board](#how-close-it-is) takes about 2 s. A board of 100 × 80 mm with four full layers takes 8 s and 1.8 GB.

## Ports

A port is something outside of the copper that current flows through: out of it at the plus side, through the board, and back
into it at the minus side. Either its voltage or its current is known, and the other is a result:

| | Known | Result |
| --- | --- | --- |
| Supply | Voltage between its sides | Current |
| Load | Current, negative as it flows the other way | Voltage |
| Probe, with both sides on one net | Either of them | Resistance |

- **A voltage and a current ask the same of one port alone**, as twice the current has twice the voltage. With several ports they
  differ: a supply holds its voltage whatever flows, and a load takes its current whatever voltage is left.
- **Each side has one or more pins**, which are on one net. They have the same voltage, since the part joins them. How they
  share the current is a result. A chip on the Olimex board sends 0.5 A back through four ground pins, which carry 18, 247, 26 and
  208 mA.
- **A port isn't a wave port.** At DC no field carries the power between a trace and its plane, so a port needs no gap and no
  reference plane, only two places on copper.
- **Every supply has its voltage between its own sides.** Two supplies on one ground each hold their own, even if the ground
  between them isn't at one voltage. In the results, 0 V is at the minus side of the first supply.
- **What flows in has to get back.** A load without a minus side is refused if its supply has one, and so is a load on another ground.

Two supplies on one rail are refused, as their own resistance would decide how they share the current.

## Step by step, or without a board

`analyze` only combines public steps, and each of them can be changed or looked at:

```rust
let board_scene = BoardScene::new(&board, &config)?;       // board, pins and nets become shapes, ports and barrels
let mesh = config.mesher().mesh(&board_scene.scene)?;      // the two networks, for current and for heat
let mut solver = config.solver(mesh);                      // by a factorisation or by multigrid
let solution = solver.solve(&board_scene.point)?;          // voltages, currents and temperatures
let results = PowerResults::new(&config, &board_scene, solution); // limits of vias, problems, headroom
```

What isn't a board starts at the scene, such as a busbar, a shunt or a heat spreader. A `ContinuousScene25d` has layers from
the top, shapes of copper on them, barrels that join them, and the ports and the places where heat goes in. All of it is in metres and
has no cells:

```rust
let mut scene = ContinuousScene25d::new();
let copper = scene.add_material(Material25d::copper());
let bar = scene.add_sheet("bar", copper, MaterialId::AIR, 1e-3);
let net = scene.add_net("supply");
scene.add_shape(bar, net, PlanarShape::rect([0.0, 0.0], [100e-3, 10e-3]));
let end = |x: f64| vec![Contact { net, pads: vec![(bar, PlanarShape::rect([x, 0.0], [x + 5e-3, 10e-3]))] }];
let port = scene.add_port("along", end(0.0), end(95e-3));
```

- **The currents, voltages and the cooling are not in the scene**, but in an `OperatingPoint`. One `SceneSolver25d` solves many of
  them, and keeps what it can of the work.
- **Shapes have a net.** Copper of two nets never conducts to each other, however close it is. Without a net, a shape or a barrel conducts only
  heat.
- **Without a dielectric, only copper is cooled.** With `MaterialId::AIR` between all shapes, the faces are those of the copper. Otherwise
  they are the whole `outline`.

The documentation of the crate has a whole example.

A barrel that is added to the scene of a board, such as one more via, is in the results too. Its `ViaResult::drill` is `None`, as the board
has no hole for it.

**From Python**, `em_lab.board_power` and `em_lab.electrothermal_25d` have the same steps, see [Power on a board](../python/power). There
`analyze` is called `solve`, and takes a changed scene or mesher.

## On the page

DC Power on the PCB Import page does the same without code. On its Viewer tab:

1. Click the pad that feeds a net, such as the output of a regulator. Then click the pad of each part that takes current from it.
   The lists beside the board do the same by name.
2. Check what was filled in: the voltage, from the name of the net, the current of each load, and the pins. A part has all of its pins on
   that net, and returns through all of its ground pins. One without a ground pin returns at the closest capacitor on the net. To change that, select the
   row and click: on a pin to leave it out or add it, or on a ground pin of another part to return there.
3. If the current goes through an inductor, a ferrite or a fuse, add it under Parts on the Way. The net behind it is then fed
   too.
4. Press Calculate. The verdict is beside the board, and the loads, vias and problems are in tables below it. A click on a
   row shows its place.
5. Pick a map above the board: the voltage, the current density or the temperature. The pointer reads its value.
6. Switch to 3D to see the same maps on the copper of every layer. Clicks work there too.

**Two Places** measures the resistance of a path instead: click where the current goes in, then where it comes out. Any copper of
a net works, as if a probe touched it.

The rings of the vias are green up to 80 % of their limit, yellow up to it, and red above. A click on a via or on a row of the
problems shows it on the board. In 3D, each part of a via between two layers has the colour of its own current. Cooling, limits and the plating of the vias are in Cooling and Limits.

The colours of the temperature start at that of the air, and span at least 10 K. A board that hardly warms up is all in one
colour.

From above, the map of the temperature is that of the upper layer that is shown, since each layer covers the whole board. The
others show the layers through each other. In 3D it is only on the copper. A pad of a supply or load is grey in the map of the
current, as its copper is one node. The scale of the current density is logarithmic, from its peak down to a hundredth. It leaves out the
0.2 % of the copper with the most, as the peak has no limit at a sharp corner.

`analyze` and `mesh` run as the jobs `AnalyzePower` and `MeshPower`, so the window stays free. The page only fills in a `PowerConfig` and shows
what comes back.

**The Results tab** has the same tables with more room, and two more: the current of each pin, and the power that is lost in
each net on each layer. Each has a chart. A click on a row goes back to the board and shows its place.

Beside them is whether the numbers can be trusted. What the supplies give has to be what the loads take and the board loses, and the
heat has to be what goes to the air (`PowerResults::balance`). The solver stops when it is close enough, so a little is missing, but more than that
means that the result is wrong.

**The Solver panel** beside the board chooses [how the equations are solved](#the-current). It is automatic, and says for the current and for the
heat which method the next result will use and why, such as `120,994 unknowns, at least 100,000`. After Calculate, it says what was used.
The size to switch at can be changed, or one method chosen for both. A result is only outdated if something would be solved in another way.

To know the size, the page splits the board into cells while the panel is open. `PowerMesh::unknowns` has it.

**The Profiler tab** opens at the last run, and shows how long each step of it took.

## The mesh

The copper is solved as a network of resistors, and the result has it: `SheetMap::resistors` for the layers and
`ViaResult::stretches` for the vias. `mesh(&board, &config)` makes the same
network without solving it. The Mesh tab has it as soon as a pad is chosen, and shows the cells in place of the copper, in 2D and 3D. Copper that isn't part
of the network is left out. Each cell has the colour of its layer, and is darker the less of it is copper (paler in the light theme):

- From about 3 pixels for each cell there are lines between them. Where nothing flows from one to the next, such as at the edge of the copper, the line stands out.
- Cells that a pad or a via joins into one node have a colour of their own, without lines between them.
- From about 10 pixels the nodes and resistors show too, in the colour of their current once it is solved. **Zoom to cells** goes there. In 3D they fade
  in from about 3 to 7 pixels, so at a steep angle the far side of a layer shows only its cells.

Only the uppermost cell is drawn where several are behind each other. Hide a layer to see the one below.

A click on a resistor shows its resistance, current, voltage and power, and how much copper it stands for. A click on a node shows
its voltage and what flows to each side, which adds up to nothing unless it is joined to others.

**Thermal** shows the network for the heat instead (`PowerMesh::heat`). It has larger cells, and covers the whole board where that has a
dielectric, not only the copper. The colour of a cell is how well it conducts to the next one, and that of a resistor is the heat in it. A node also
has one that leads through the board to the layer below. The page finds the heat from the temperatures on both sides and the resistance between them, so it
should add up to nothing at a node that is neither heated nor cooled.

**Closed gaps** are those within a net that are too narrow for the cells, so current crosses them in the result but not on the board. They are listed
beside the board with a ring at each. If one is on the way of the current, set `cell_m` lower.

**In narrow copper** is the part of the power that is lost where the copper has fewer than 3 cells across. Straight traces are exact
at any width, but there a corner or a small gap has few cells to be right with. If it is large and the result matters,
set `cell_m` to half and compare. In a script it is `PowerResults::narrow_share`:

```rust
let [nodes, resistors] = results.network_size();
let resistor = results.layers[0].sheet.resistor(node, false); // to the next node in x
println!("{nodes} nodes, {resistors} resistors, {:.0} % in narrow copper", 100.0 * results.narrow_share(3.0));
```

## The current

**Each layer is a flat sheet.** Copper is about 35 µm thick, and hardly any of it is narrower than 100 µm, so the voltage is the
same through its thickness. That leaves $\nabla \cdot (\sigma t\, \nabla V) = 0$ on each layer, and vias join the layers.

**The cells know how wide the copper is.** The sheet is cut into cells of 0.1 mm, but copper rarely ends between two of them. So the
conductance from a cell to the next is that of a whole cell, times how much of the line between them copper covers. This
is measured exactly, from the shapes of the board. The resistance of a trace is then exact at any angle, even if it is narrower
than a cell. Counting each cell as copper or not was up to 14 % off on the Olimex board.

**A gap has to be wider than 1.42 cells**, which is the diagonal of one. A narrower gap within a net may be bridged.
`Mesher25d::bridged_gaps` finds where, with the longest first. Next to where copper meets at a sharp angle there is always one that
is a cell or two long, and only longer ones matter. Two nets never touch, as each has cells of its own.

**A via touches a layer along its rim.** The current spreads out from there evenly, so the first cells around it follow the formula
for a ring instead of a straight line. Without that, the result would depend on the size of the cells. Between two layers, the via is
the resistance of its barrel. `DrillHole::drill_diameter_m` is taken to be the outside of the barrel, and its copper is 20 µm thick
unless `plating_m` says otherwise.

**A pin has one voltage all over its pad**, since solder and the lead of the part carry the current across it. All pins on one side
of a port are one node too.

**A voltage between two places** isn't a fixed value of a node. So the network is solved once for all currents that are given, and once for 1 A
through each port with a voltage. A small dense system then finds how much of each there is.

**The solver can be swapped.** A scene becomes one mesh, and a mesh has one set of equations. Only the last step, to solve
them, is there twice:

```text
ContinuousScene25d ──► DiscreteScene25d ──┬─► Method::Direct ─────┬─► Solution25d
                                          └─► Method::Multigrid ──┘
```

- **Choose it** with `SceneSolver25d::with_method`, or with `PowerConfig::method` for a board. Python has the same as `method`. It applies to the current
  and to the heat.
- **Without a choice it is automatic**, and each of the two networks goes by its own size: `Method::Multigrid` from
  `MethodChoice::multigrid_from` unknowns on, and `Method::Direct` below. That is 100,000 unless you set it. At that
  size both take about as long on one thread, such as in a browser, and multigrid takes half as long on 8.
- **The result says what was used and why**, in `current_solved_by` and `heat_solved_by`. `DiscreteScene25d::unknowns` tells the sizes
  beforehand. On the page, both are in the Solver panel.
- **To compare them**, solve one mesh with each. `Solution25d::differences` then has the largest difference in voltage, current and
  temperature in any place. It needs the same mesh, as other cells are another approximation.

A scenario on the Tests page does that for three boards, and the solver's own tests do it for smaller ones, see [Direct or
multigrid](../validation/power#direct-or-multigrid). Another way to solve them, such as on the GPU, would be one more `Method`.

**Multigrid is for large boards.** A factorisation, which is the direct method, is exact, and
then quick for other currents. But its factor grows faster than the board, and every round with warmer copper needs a new one. For
a board of 100 × 80 mm with four layers, 1.4 million unknowns for the heat and 2.4 million for the current:

| | Factorisation | Multigrid |
| --- | ---: | ---: |
| All rounds, on 8 threads | 24 s, as it only uses one | 8 s |
| On one thread, as in the browser | 24 s | 19 s |
| Largest memory | 5.5 GB | 1.8 GB |

Multigrid corrects a guess in 30 to 40 steps, until it is within about $10^{-8}$. How many it takes hardly depends on the size of the board. In each
step, smaller networks that stand for the large one find the part of the error that reaches all over the board. They come from
the matrix alone, so vias and gaps need nothing special. Later rounds start from the last one, and keep the smaller networks. `engine/multigrid` says how it works.

- **They are in single precision**, as they only say how to correct. How far off the result is comes from the matrix in double precision.
- **All solves share the threads of the computer.** 8 threads are about 3 times as fast as one, as they wait for the memory.
- **Not on the GPU so far.** It would make the steps faster, but the browser and CI need a CPU version anyway.

## The heat

Heat follows the same equation as current, with the temperature in place of the voltage. So the same solver finds it, with
other sheets:

- **Every layer covers the whole board**, with the copper of all nets and the dielectric right next to it.
- **A dielectric that is thick has up to three layers of its own**, compared with the cells. Heat spreads sideways in all of it, but
  has to go down first. They are thinnest next to the copper, where the heat of a narrow trace crowds. Without them, a trace
  on a bare board was up to 36 % too cool. With them it is within 5 % of 40 even slices.
- **Heat gets from layer to layer** through the dielectric, and through all plated holes. That is how stitching vias
  and a ground plane cool a part.
- **It leaves to the air** at the top and the bottom, by `to_air_w_m2k` for each square metre and degree. The edges of the board don't
  count.
- **It comes from** the current in the copper, vias and series parts, from loads with `heats_board`,
  and from `sources`, such as a regulator.

Warm copper resists more: 0.39 % for each degree. So the current and the temperature are solved in turn until no place
changes by more than 0.05 K. If each round changes more than the one before, the board would heat up without end, which is
`Problem::Runaway`.

## What to be careful with

- **The air decides most.** `to_air_w_m2k` is 10 by default, but 5 to 15 are all possible in still air, and a fan gives far more. The
  temperature rise is nearly in proportion to it. Try both ends of the range before trusting a temperature.
- **The limit of a via is a rule of thumb.** Without `via_current_a`, it is the current of IPC-2221 for a rise of 10 K, which doesn't
  know the planes that cool the via. The temperature in the results does.
- **The peak of the current density has no limit at a sharp inner corner.** Smaller cells give a higher one. Its map shows where
  the current crowds, but compare the temperature with a limit instead.
- **Narrow traces need small cells for the temperature.** With cells of 0.4 mm, a trace of 0.25 mm was 14 % less warm than with 0.1 mm.
  With 0.2 mm, the default, it was within 3 %.
- **So does a trace close to a plane.** What it is warmer than a plane 0.2 to 0.5 mm away is up to 17 % off with cells of 0.2 mm, and 7 % with
  0.05 mm. The plane itself is much closer, and is most of the rise in a board without a fan.
- **FR-4 differs.** The default of `dielectric_w_mk` is what IPC-2152 measured. [Other laminates](../validation/power#an-imported-board) make a trace
  without copper around it a fifth less warm.
- **A load that heats the board keeps its heat.** `headroom` then only counts the vias, as the temperature doesn't follow the
  currents alone.
- **Left out:** the housings and heat sinks of parts, other boards and the case nearby, the wind of a fan along the board, and
  anything that changes over time. Holes that aren't plated count as board.

## How close it is

| Compared with | Largest difference |
| --- | --- |
| Formula of a straight trace, at any angle and width | 0.1 % |
| Formula of the corner of a trace | 0.5 % |
| Formula of a round contact, from a tenth of a cell to 4 cells in radius | 1.5 % |
| Trace, via and trace, added up by hand | 1.4 % |
| Ports: two supplies on one ground, and pins that share a current, by hand | 0.2 % |
| `em_lab.electrostatic_2d`, for the current between two round spots on a plane | 0.01 % |
| Formula of a cooling fin, for the heat along a board | 4 % |
| Formula of a stripline, for the heat from a trace to the planes around it, with cells of 0.05 mm | 7 % |
| Formula of a bare busbar that heats itself in still air | 0.1 % |
| Olimex board, 3.3 V supply and ground: cells of 0.1 and 0.05 mm | 0.1 % |

In all of them, the power that goes in, the power lost in the copper and the heat that leaves to the air are the same to 0.1 %.

The electrostatic solver is code of its own, but current in a sheet follows the same equation as the field between two conductors. Both
have square cells here, so this finds mistakes in the code rather than errors that all such cells have. Those show when the cells get smaller:
from 0.1 to 0.025 mm the result changes by 0.02 %.

How warm a trace gets is within 24 % of the charts of IPC-2152, which are measured, and 15 % up to a rise of 30 K. It is within 9 % of a 3D solver, or
18 % for [boards with four layers](../validation/power#boards-with-four-layers). See [Validation](../validation/power).
