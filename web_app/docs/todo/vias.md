# Vias

What the [Via page](../design/via_page) and its two solvers leave out.

- **Loss in the copper.** Copper is lossless in both via solvers, so long or fast vias show too little |S21| loss. The
  loss of the dielectrics has [a plan of its own](./dielectric_loss). Where: `engine/via_25d/src/`. Done when 2.5D has
  the loss of smooth copper, checked against a formula for a line.
