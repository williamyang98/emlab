# Power on a board

How warm a trace gets when a current flows through it. That depends on everything in [the solver of current and heat](../design/board_power): the resistance of the copper, which grows with its temperature, how heat spreads in the board, and how it gets to the air. Checks with a formula are [with its design](../design/board_power#how-close-it-is).

IPC-2152 is the standard for how much current a trace on a circuit board can carry. Its charts are from measurements, and they are what most calculators of trace width use. Agreeing with them says that our results are right, not that a board complies with anything.

## Against the charts of IPC-2152

The boards that the charts are from, with one trace that has a current. We take the current that warms it by 10, 20, 30 or 60 K in the charts, and find how warm it gets here. As on the real board, that is from how much the resistance of the middle 6 inches goes up.

| Trace | At 10 K | At 20 K | At 30 K | At 60 K |
| --- | ---: | ---: | ---: | ---: |
| On the top, 2 oz, 25 mil wide | −9 % | −5 % | −2 % | +11 % |
| 50 mil | −8 % | −4 % | −1 % | +13 % |
| 100 mil | −11 % | −8 % | −4 % | +8 % |
| 200 mil | −16 % | −13 % | −10 % | +0.3 % |
| On the top, 3 oz, 25 to 100 mil wide | −11 to −8 % | −8 to −5 % | −5 to −1 % | +7 to +12 % |
| Halfway down, 2 oz, 25 to 200 mil wide | −7 to −2 % | −4 to +2 % | 0 to +6 % | +13 to +21 % |
| **Limit** | −20 to +15 % | −20 to +15 % | −20 to +15 % | −20 to +25 % |

**Nothing is fitted to the charts.** The boards are 1.79 mm of polyimide, which conducts 0.54 W/mK along the board, as was measured for the standard. The air takes 10 W/m²K from both sides, which is what we use for still air everywhere.

**Too cool at first and too warm in the end** is what a constant number for the air does. A warm board is cooled better, by convection and by radiation. With 11 to 13 W/m²K instead of 10, the traces that should be 60 K warmer are. So the limit is wider there.

The standard also says what other boards do to the same trace. Against 1.79 mm of polyimide:

| Board | IPC-2152 | Here |
| --- | --- | --- |
| FR-4 of the same thickness | About 2 % warmer | 6 to 7 % |
| FR-4, 1.50 mm | 10 to 20 % warmer | 11 to 12 % |
| FR-4, 0.965 mm | 30 to 40 % warmer | 28 % |

All have to be within 6 points of its range. The first may be off because of how well polyimide conducts through the board. We don't know what the standard has for that, so we use the ratio of FR-4.

## Against a 3D solver

Brooks and Adam simulated a trace with TRM, a 3D solver for heat. It is 200 mil wide and 6 inches long, on a board of 1.6 mm, and carries 15 A. They don't say how well their board conducts heat, so we chose that to fit the first row. All others follow from it. The limit is −15 to +10 %.

| Trace | TRM | Here | |
| --- | ---: | ---: | ---: |
| 6 in long | 94.7 K | 94.6 K | Fitted |
| 2 in long | 81.5 K | 78.2 K | −4 % |
| 1 in long | 64.6 K | 58.3 K | −10 % |
| Cooled with 14 instead of 11 W/m²K | 78.9 K | 78.5 K | −0.5 % |
| Cooled with 17 W/m²K | 68.3 K | 67.8 K | −0.7 % |
| Copper that resists 24 % more | 122.0 K | 127.5 K | +5 % |
| Plane on the bottom | 47.9 K | 46.8 K | −2 % |
| Plane 10 mil below | 33.7 K | 32.2 K | −4 % |
| That plane | 28.1 K | 28.6 K | +2 % |
| 8 mil beside another trace, without a current | 84.9 K | 77.2 K | −9 % |
| That other trace | 51.5 K | 54.1 K | +5 % |
| Beside that trace and above the plane | 33.4 K | 31.3 K | −6 % |
| On the test board of IPC-2152 | 96.0 K | 94.4 K | −2 % |
| The same with 2 oz and 12 A | 24.9 K | 26.1 K | +5 % |

## What these boards have that an imported one doesn't

**A board with little copper gets warmer than DC Power says.** Two things in the tests are set by hand:

- **Slices.** The solver gives each layer of copper the dielectric next to it, in which heat spreads without going down first. In the tests, empty layers cut the board into four slices.
- **How well the board conducts heat.** FR-4 conducts 0.8 W/mK along the board by default. The standard measured 0.49.

A trace on FR-4 of 1.6 mm without other copper, with the current that warms it by 20 K in the charts:

| | 10 mil | 25 mil | 100 mil |
| --- | ---: | ---: | ---: |
| With slices and the FR-4 of the standard | 20.4 K | 21.8 K | 20.6 K |
| With slices only | 16.2 K | 17.3 K | 16.7 K |
| With the FR-4 of the standard only | 16.7 K | 18.5 K | 19.1 K |
| With neither, as for an imported board with two layers | 13.0 K | 14.5 K | 15.4 K |

So that is 25 to 35 % too cool. Planes make the difference smaller, as they spread the heat then and not the dielectric. [What is left to do](../todo/board_power) has both.

## What is missing

- **A measured board with planes and vias.** The charts are of a single trace on a bare board, which is the worst case. Real boards are cooler, and only the 3D solver covers that.
- **Traces narrower than 25 mil and 1 oz of copper.** The formulas that we have for the charts are for 2 and 3 oz.
- **The currents that vias can carry.**

## Where the numbers are from

IPC-2152 isn't free, so its charts aren't here. What they say is from formulas that others fitted to them.

- D. Brooks and J. Adam, [Trace Currents and Temperatures Revisited](https://www.mathscinotes.com/wp-content/uploads/2016/06/pcbtempr.pdf), 2015: the formulas, which are within about 5 % of the charts, the drawing of the test board, and the simulations with TRM.
- [Determining current-carrying capacity](https://pcdandf.com/pcdesign/index.php/2009-archive-articles/5731-determining-current-carrying-capacity): how well polyimide and FR-4 conduct heat along the board.
- Á. Csapody and A. Géczy, [Current carrying capacity of PCB traces on PLA/Flax biodegradable substrates](https://real.mtak.hu/232091/1/ISSE2025_Paper_I_Csapody_GA_final_KORREKTED.pdf), ISSE 2025: what the standard says of other boards.

## Where

| Where | What | In CI? |
| --- | --- | --- |
| `engine/electrothermal_25d_scenarios/src/ipc_2152.rs` | Against the charts, and other boards | Yes |
| `engine/electrothermal_25d_scenarios/src/brooks_adam.rs` | Against the 3D solver | Yes |
| `engine/em_lab_py/tests/test_trace_heating.py` | One trace of the charts, from Python | No, CI runs no tests of the Python library |

All but the last are on [the list of validation tests](../guide/testing#the-list-of-validation-tests), so they are on the Tests page too: search for `heat`.
