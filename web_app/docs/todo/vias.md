# Vias

What the [Via page](../design/via_page) and its two solvers leave out.

- **Losses.** The stackup has a loss tangent for each dielectric, but both via solvers ignore it, and copper is
  lossless too. So long or fast vias show too little |S21| loss. Where: `engine/via_25d/src/`, and `ViaConfig::build` in
  `engine/via_design/src/config.rs` for 3D. Done when both agree on the loss of a via in FR-4, and the tables of the page
  have a column for it.
- **Slots on imported boards.** The importer measures one round opening for each layer, so a slot round both vias of a
  pair is lost. Where: `measure_ground_radius_m` in `engine/pcb_import/src/board.rs` and `via_plan.rs`. Done when a pair
  with no copper between its vias on a board gets `AntipadShape::Slot`.
