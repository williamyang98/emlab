# Power on a Board

`engine/board_power` finds the voltage drop, the current in the vias and the temperature of a board. How that works is in
[Power on a Board](../design/board_power).

- **Cancel leaves the solver running** on native, until it is done with what it does. Where: `SceneSolver25d::settle`,
  which needs a way to ask `JobContext::check_stop` in each round. Done when a stopped job frees its thread within a second.
- **Two Places takes one pin for each side.** A port can have several, but that mode of DC Power only picks one. Where: `path_port` in
  `engine/page_pcb/src/power/setup.rs`. Done when a connector with several pins can be measured as one.
- **A trace on a thick board without other copper is 7 to 18 % too cool**, and a narrow one the most. A sheet gets the dielectric next to it, in
  which heat then spreads without going down first. In the [tests against IPC-2152](../validation/power), empty sheets cut the board into
  slices, the thinnest next to the trace. Where: `engine/electrothermal_25d/src/mesher/thermal.rs`, which could cut thick dielectrics by
  itself. Done when those tests pass without empty sheets, and DC Power isn't much slower.
- **The default FR-4 conducts too well along the board**, which makes the same trace about another 20 % too cool. It has 0.8 W/mK, and
  0.49 was measured for IPC-2152. Where: `Material25d::fr4` in `engine/electrothermal_25d/src/scene/material.rs`. Done when the default
  has a source.
- **Constant cooling.** Convection and radiation grow with the temperature, but `to_air_w_m2k` is a number. Where: the loop in
  `engine/electrothermal_25d/src/solver.rs`, which solves again with warmer copper anyway. Done when still air needs no number from the user,
  and a rise of 60 K is as close to [the charts of IPC-2152](../validation/power) as one of 20 K.
- **Cooling is one number for each face.** A scene can't have a heat sink on a part of a face, or a place that is held at a temperature. Where:
  `Cooling` in `engine/electrothermal_25d/src/operating_point.rs`. Done when both are in a scene and checked with a formula.
