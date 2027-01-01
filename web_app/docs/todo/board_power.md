# Power on a Board

`engine/board_power` finds the voltage drop, the current in the vias and the temperature of a board. How that works is in
[Power on a Board](../design/board_power).

- **Cancel leaves the solver running** on native, until it is done with what it does. Where: `SceneSolver25d::settle`,
  which needs a way to ask `JobContext::check_stop` in each round. Done when a stopped job frees its thread within a second.
- **Two Places takes one pin for each side.** A port can have several, but that mode of the Power tab only picks one. Where: `path_port` in
  `engine/page_pcb/src/power/setup.rs`. Done when a connector with several pins can be measured as one.
- **No Python bindings.** Where: `engine/em_lab_py/src`. Done when a script can call `analyze` and get the maps as arrays.
- **Nothing measured to compare with.** All checks are formulas, or our own results with smaller cells. Done when the
  rise of a trace is compared with the charts of IPC-2152 or a published measurement, and is in [Validation](../validation/).
- **Constant cooling.** Convection and radiation grow with the temperature, but `to_air_w_m2k` is a number. Where: the loop in
  `engine/electrothermal_25d/src/solver.rs`, which solves again with warmer copper anyway. Done when still air needs no number from the user.
- **Cooling is one number for each face.** A scene can't have a heat sink on a part of a face, or a place that is held at a temperature. Where:
  `Cooling` in `engine/electrothermal_25d/src/operating_point.rs`. Done when both are in a scene and checked with a formula.
