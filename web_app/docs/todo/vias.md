# Vias

What the [Via page](../design/via_page) and its two solvers leave out.

- **Losses.** The stackup has a loss tangent for each dielectric, but both via solvers ignore it, and copper is
  lossless too. So long or fast vias show too little |S21| loss. Where: `engine/via_25d/src/`, and `ViaConfig::build` in
  `engine/via_design/src/config.rs` for 3D. Done when both agree on the loss of a via in FR-4, and the tables of the page
  have a column for it.
- **Coupling of a pair over a thin strip of ground.** On imported boards, the capacitance between the pads of a pair
  depends on how far away the ground is halfway between the vias. That is looked up at one point, so 0.04 mm of copper
  between two antipads counts as a whole plane: 1.5 fF on each side instead of 7.4 fF, and 2.5D then shows 1.2 Ω less
  for a slot there where 3D shows 0.8 Ω more. Where: `via_coupling_f` and `surroundings` in
  `engine/pcb_import/src/stubs.rs`. Done when a thin strip changes the coupling by little.
