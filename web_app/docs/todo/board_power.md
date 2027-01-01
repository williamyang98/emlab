# Power on a Board

`engine/board_power` finds the voltage drop, the current in the vias and the temperature of a board. How that works is in
[Power on a Board](../design/board_power).

- **Two places only on the page.** `analyze` takes any number of terminals, series parts and heat sources, but the Power tab has one place
  where the current goes in and one where it comes out, on one net. Where: `engine/page_pcb/src/power/mod.rs`. Done when a
  supply with several loads, and its way back through ground, can be set up on the board.
- **The page shows the mesh only with a result**, and not which gaps within a net it bridges. `Mesher25d` in
  `engine/electrothermal_25d` gives both without solving. Where: `engine/page_pcb/src/power/mesh_view.rs`. Done when the Mesh map is
  there before Calculate for the net that is chosen, with the bridged gaps marked.
- **Cancel leaves the solver running** on native, until it is done with what it does. Where: `SceneSolver25d::settle`,
  which needs a way to ask `JobContext::check_stop` in each round. Done when a stopped job frees its thread within a second.
- **No Python bindings.** Where: `engine/em_lab_py/src`. Done when a script can call `analyze` and get the maps as arrays.
- **Nothing measured to compare with.** All checks are formulas, or our own results with smaller cells. Done when the
  rise of a trace is compared with the charts of IPC-2152 or a published measurement, and is in [Validation](../validation/).
- **Constant cooling.** Convection and radiation grow with the temperature, but `to_air_w_m2k` is a number. Where: the loop in
  `engine/electrothermal_25d/src/solver.rs`, which solves again with warmer copper anyway. Done when still air needs no number from the user.
- **Cooling is one number for each face.** A scene can't have a heat sink on a part of a face, or a place that is held at a temperature. Where:
  `Cooling` in `engine/electrothermal_25d/src/operating_point.rs`. Done when both are in a scene and checked with a formula.
- **Heat of a load.** A load only takes current. What it turns into heat has to be given as a source too. Done when a terminal can say
  so.
