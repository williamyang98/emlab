# Power on a Board

`engine/board_power` finds the voltage drop, the current in the vias and the temperature of a board. How that works is in
[Power on a Board](../design/board_power).

- **Two places only on the page.** `analyze` takes any number of terminals, series parts and heat sources, but the Power tab has one place
  where the current goes in and one where it comes out, on one net. Where: `engine/page_pcb/src/power/mod.rs`. Done when a
  supply with several loads, and its way back through ground, can be set up on the board.
- **The mesh is only there with a result.** Nobody can look at it before Calculate, and it doesn't show which gaps within a net it
  bridges. Where: `Electrical::new` in `electrical.rs` makes it together with the solver. Done when a function gives the network
  without solving it, with the bridged gaps marked, and the page shows it for the net that is chosen.
- **Cancel leaves the solver running** on native, until it is done with what it does. Where: `run.rs`, which should ask
  `JobContext::check_stop` in each round. Done when a stopped job frees its thread within a second.
- **No Python bindings.** Where: `engine/em_lab_py/src`. Done when a script can call `analyze` and get the maps as arrays.
- **Nothing measured to compare with.** All checks are formulas, or our own results with smaller cells. Done when the
  rise of a trace is compared with the charts of IPC-2152 or a published measurement, and is in [Validation](../validation/).
- **Constant cooling.** Convection and radiation grow with the temperature, but `to_air_w_m2k` is a number. Where: the loop in
  `run.rs`, which solves again with warmer copper anyway. Done when still air needs no number from the user.
- **Heat of a load.** A load only takes current. What it turns into heat has to be given as a source too. Done when a terminal can say
  so.
