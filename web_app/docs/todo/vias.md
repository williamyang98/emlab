# Vias

What the [Via page](../design/via_page) and its two solvers leave out.

- **Loss in the copper.** Copper is lossless in both via solvers, so long or fast vias show too little |S21| loss: about
  0.3 dB at 20 GHz for the 14 mm of traces of a preset. In 2.5D it is a formula. In 3D it is a project of its own.
  Where: `engine/via_25d/src/`. Done when 2.5D has the loss of smooth copper, checked against a formula for a line.
