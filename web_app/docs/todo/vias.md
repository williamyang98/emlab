# Vias

What the [Via page](../design/via_page) and its two solvers leave out.

- **Loss of the copper in 3D.** Only [2.5D has it](../design/via_25d_solver#loss-in-the-copper), so |S21| in 3D is too
  high: by about 0.14 dB at 20 GHz for the 14 mm of traces of the 4-layer preset with smooth copper, and 0.28 dB with a
  roughness of 3 µm. The skin is far thinner than a cell, so the edges of the copper need its surface impedance, which
  changes with the frequency. Where: the update of the electric field in `engine/ec_fdtd_3d/src/shaders/`. Done when a
  long line in 3D loses as much as in 2.5D.
