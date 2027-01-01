# Power on a board

How warm a trace gets when a current flows through it. That depends on everything in [the solver of current and heat](../design/solver/electrothermal_25d): the resistance of the copper, which grows with its temperature, how heat spreads in the board, and how it gets to the air. Checks with a formula are [with its design](../design/solver/electrothermal_25d#how-close-it-is).

IPC-2152 is the standard for how much current a trace on a circuit board can carry. Its charts are from measurements, and they are what most calculators of trace width use. Agreeing with them says that our results are right, not that a board complies with anything.

## Against the charts of IPC-2152

The boards that the charts are from, with one trace that has a current. We take the current that warms it by 10, 20, 30 or 60 K in the charts, and find how warm it gets here. As on the real board, that is from how much the resistance of the middle 6 inches goes up.

| Trace | At 10 K | At 20 K | At 30 K | At 60 K |
| --- | ---: | ---: | ---: | ---: |
| On the top, 2 oz, 25 mil wide | −4 % | −1 % | +4 % | +18 % |
| 50 mil | −5 % | −1 % | +3 % | +17 % |
| 100 mil | −8 % | −5 % | −1 % | +13 % |
| 200 mil | −15 % | −12 % | −9 % | +2 % |
| On the top, 3 oz, 25 to 100 mil wide | −8 to −5 % | −5 to −1 % | −1 to +3 % | +12 to +17 % |
| Halfway down, 2 oz, 25 to 200 mil wide | −5 to 0 % | −2 to +4 % | +2 to +8 % | +16 to +24 % |
| **Limit** | −20 to +15 % | −20 to +15 % | −20 to +15 % | −20 to +25 % |

**Nothing is fitted to the charts.** The boards are 1.79 mm of polyimide, which conducts 0.54 W/mK along the board, as was measured for the standard. The air takes 10 W/m²K from both sides, which is what we use for still air everywhere.

**Too cool at first and too warm in the end** is what a constant number for the air does. A warm board is cooled better, by convection and by radiation. With 11 to 13 W/m²K instead of 10, the traces that should be 60 K warmer are. So the limit is wider there.

The standard also says what other boards do to the same trace. Against 1.79 mm of polyimide:

| Board | IPC-2152 | Here |
| --- | --- | --- |
| FR-4 of the same thickness | About 2 % warmer | 6 to 7 % warmer |
| FR-4, 1.50 mm | 10 to 20 % warmer | 10 % |
| FR-4, 0.965 mm | 30 to 40 % warmer | 28 to 30 % |

All have to be within 6 points of its range. The first may be off because of how well polyimide conducts through the board. We don't know what the standard has for that, so we use the ratio of FR-4.

## Against a 3D solver

Brooks and Adam simulated a trace with TRM, a 3D solver for heat. It is 200 mil wide and 6 inches long, on a board of 1.6 mm, and carries 15 A. They don't say how well their board conducts heat, so we chose that to fit the first row. All others follow from it. The limit is −15 to +10 %.

| Trace | TRM | Here | |
| --- | ---: | ---: | ---: |
| 6 in long | 94.7 K | 95.4 K | Fitted |
| 2 in long | 81.5 K | 78.8 K | −3 % |
| 1 in long | 64.6 K | 58.9 K | −9 % |
| Cooled with 14 instead of 11 W/m²K | 78.9 K | 79.1 K | +0.3 % |
| Cooled with 17 W/m²K | 68.3 K | 68.4 K | +0.1 % |
| Copper that resists 24 % more | 122.0 K | 128.7 K | +6 % |
| Plane on the bottom | 47.9 K | 46.5 K | −3 % |
| Plane 10 mil below | 33.7 K | 32.2 K | −4 % |
| That plane | 28.1 K | 28.6 K | +2 % |
| 8 mil beside another trace, without a current | 84.9 K | 81.0 K | −5 % |
| That other trace | 51.5 K | 54.1 K | +5 % |
| Beside that trace and above the plane | 33.4 K | 31.3 K | −6 % |
| On the test board of IPC-2152 | 96.0 K | 95.6 K | −0.4 % |
| The same with 2 oz and 12 A | 24.9 K | 26.3 K | +6 % |

## Boards with four layers

Planes take the heat of a trace and spread it. These boards are of FR-4, with a trace of 1 oz and two planes.

**We found no measurement to compare with.** It would need planes, and enough said about the board to repeat it. So each of these three has
another kind of reference.

### A trace sandwiched between planes, against a formula

The trace is halfway between two planes, 0.2 or 0.5 mm from each, and warms by 20 K in the formula. Heat goes from the trace to the planes as the
field of a stripline does, which has an exact formula, and from there through the outer dielectric to the air.

| Trace | 0.2 mm from the planes | 0.5 mm from them | Limit |
| --- | ---: | ---: | ---: |
| 0.5 mm wide | +1.6 % | −0.2 % | ±5 % |
| 1 mm | +2.2 % | +0.5 % | ±5 % |
| 2 mm | +2.3 % | +0.7 % | ±5 % |
| 4 mm | +1.9 % | +0.5 % | ±5 % |
| **Only from the trace to the planes**, 0.5 to 4 mm | −9 to −4 % | −6 to −4 % | −10 to +5 % |

The last row has the effect of the sandwich on its own. In the formula each plane has one temperature, but here it is warmest right at the trace, so
less is left between them. The cells are 0.05 mm, and [larger ones are further off](../design/analysis/board_power#what-to-be-careful-with).

### A trace above planes, against IPC-2152

The standard says how much narrower a trace can be with a plane below it. We start with 350 mil on a bare board, make it as much narrower as the standard
allows, and give both the same current. They should be as warm. The limit is ±15 %.

| The nearest plane | With one plane | With two, as on four layers |
| --- | ---: | ---: |
| 5 mil below | +3 % | −7 % |
| 20 mil below | +8 % | −2 % |
| 40 mil below | +7 % | −3 % |

The numbers of the standard are for one plane. We don't know whether they were measured or simulated.

### A trace above planes, against a 3D solver

J. Adam, who wrote TRM, gives the rise of a trace on several boards. The limit is −20 to +15 %.

| Board | TRM | Here | |
| --- | ---: | ---: | ---: |
| 2 layers, without a plane | 53 K | 44.9 K | −15 % |
| 2 layers, with a plane on the bottom | 26 K | 21.4 K | −18 % |
| 4 layers, copper of 17 µm, 1 mm wide | 20 K | 16.3 K | −18 % |
| 5 mm wide | 20 K | 21.5 K | +7 % |
| 4 layers, copper of 35 µm, 1 mm wide | 20 K | 17.0 K | −15 % |
| 5 mm wide | 20 K | 20.9 K | +4 % |

**How deep his planes are is a guess.** He doesn't say, so we spaced all four layers evenly. With planes 0.2 mm deep, these would be 5 to
36 % too cool. So this shows that the effect has the right size, and not more.

## Direct or multigrid

The equations of a board can be [solved in two ways](../design/solver/electrothermal_25d#solving-it), which have to find the same. This only compares the two with each other. That
both are right is what the sections above are for.

| 60 × 40 mm, 2 mm trace with 5 A | Hottest | Voltage | Largest difference, anywhere |
| --- | ---: | ---: | --- |
| 1 layer | 25.546357 K | 53.836878 mV | 3.8e-6 K, 3.7e-9 V, 3.0e-8 A |
| 4 layers, trace on the top | 8.297950 K | 50.795690 mV | 1.9e-6 K, 3.7e-9 V, 3.0e-8 A |
| 4 layers, trace inside | 7.653201 K | 50.685355 mV | 1.9e-6 K, 3.7e-9 V, 3.0e-8 A |

Both find all digits of the first two columns. The maps are in single precision, and the differences are about its last digit.

The limit is $10^{-5}$ of the rise, of the voltage across the trace, and of its current.

## An imported board

It is solved in the same way as the boards here, with nothing set by hand. A trace on FR-4 of 1.6 mm without other copper, with the current that warms
it by 20 K in the charts:

| How well the board conducts heat along it | 10 mil | 25 mil | 100 mil |
| --- | ---: | ---: | ---: |
| 0.49 W/mK, which the standard measured and is the default | 19.1 K | 22.1 K | 21.0 K |
| 0.8 W/mK, as another measurement has | 15.2 K | 17.6 K | 17.2 K |

**Laminates differ that much.** If the temperature of a board with little copper is close to a limit, set `dielectric_w_mk` to what the maker of the laminate
says. With planes it matters less, as they spread the heat then.

## What is missing

- **A measured board with planes and vias.** The charts are of a single trace on a bare board, which is the worst case. Real boards are cooler, and only formulas and 3D solvers cover that.
- **Traces narrower than 25 mil and 1 oz of copper.** The formulas that we have for the charts are for 2 and 3 oz.
- **The currents that vias can carry.**

## Where the numbers are from

IPC-2152 isn't free, so its charts aren't here. What they say is from formulas that others fitted to them.

- D. Brooks and J. Adam, [Trace Currents and Temperatures Revisited](https://www.mathscinotes.com/wp-content/uploads/2016/06/pcbtempr.pdf), 2015: the formulas, which are within about 5 % of the charts, the drawing of the test board, and the simulations with TRM.
- [Determining current-carrying capacity](https://pcdandf.com/pcdesign/index.php/2009-archive-articles/5731-determining-current-carrying-capacity): how well polyimide and FR-4 conduct heat along the board.
- J. Olson, [a guide to IPC-2152](https://frontdoor.biz/HowToPCB/HowToPCB-extra/HowTo2152.pdf): how the standard corrects for a plane.
- J. Adam, [Current Carrying Capacity of PCB Traces](https://www.adam-research.de/pdfs/BodosPower_2011_10_Adam.pdf), Bodo's Power Systems, 2011: the boards with two and four layers in a 3D solver.
- J. E. Graebner, [Thermal Conductivity of Printed Wiring Boards](https://www.electronics-cooling.com/1995/10/thermal-conductivity-of-printed-wiring-boards/), 1995: the 0.8 W/mK.
- Á. Csapody and A. Géczy, [Current carrying capacity of PCB traces on PLA/Flax biodegradable substrates](https://real.mtak.hu/232091/1/ISSE2025_Paper_I_Csapody_GA_final_KORREKTED.pdf), ISSE 2025: what the standard says of other boards.

## Where

| Where | What | In CI? |
| --- | --- | --- |
| `engine/electrothermal_25d_scenarios/src/ipc_2152.rs` | Against the charts, and other boards | Yes |
| `engine/electrothermal_25d_scenarios/src/brooks_adam.rs` | Against the 3D solver | Yes |
| `engine/electrothermal_25d_scenarios/src/multilayer.rs` | Boards with four layers | Yes |
| `engine/electrothermal_25d_scenarios/src/methods.rs` | Direct or multigrid | Yes |
| `engine/em_lab_py/tests/test_trace_heating.py` | One trace of the charts, from Python | No, CI runs no tests of the Python library |

All but the last are on [the list of validation tests](../guide/testing#the-list-of-validation-tests), so they are on the Tests page too: search for `heat`, `4 layers` or `multigrid`.
