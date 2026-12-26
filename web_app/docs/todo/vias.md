# Vias

What the [Via page](../design/via_page) and its two solvers leave out.

- **Losses.** The stackup has a loss tangent for each dielectric, but both via solvers ignore it, and copper is
  lossless too. So long or fast vias show too little |S21| loss. Where: `engine/via_25d/src/`, and `ViaConfig::build` in
  `engine/via_design/src/config.rs` for 3D. Done when both agree on the loss of a via in FR-4, and the tables of the page
  have a column for it.
