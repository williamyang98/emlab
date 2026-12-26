# Vias

What the [Via page](../design/via_page) and its two solvers leave out.

- **Losses.** The stackup has a loss tangent for each dielectric, but both via solvers ignore it, and copper is
  lossless too. So long or fast vias show too little |S21| loss. Where: `engine/via_25d/src/`, and `ViaConfig::build` in
  `engine/via_design/src/config.rs` for 3D. Done when both agree on the loss of a via in FR-4, and the tables of the page
  have a column for it.
- **Antipads that aren't round**, such as one slot round both vias of a pair, which is common for fast pairs. Every
  antipad is a circle round each barrel. Where: `ViaLayer` in `config.rs`, and the side solve in 2.5D. Done when a pair
  with such a slot can be drawn, and 2.5D is as close to 3D as for one without.
- **A pad diameter for each layer.** All layers share `pad_diameter_m`, but boards often have smaller pads on inner
  layers. Where: `ViaLayer`, and the importer in `engine/pcb_import/src/via_plan.rs`. Done when an imported board keeps
  the pads of each layer.
