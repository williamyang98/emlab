# Vias

What the [Via page](../design/via_page) and its two solvers leave out.

- **Loss of the copper in 3D.** Only [2.5D has it](../design/via_25d_solver#loss-in-the-copper), so |S21| in 3D is too
  high: by about 0.14 dB at 20 GHz for the 14 mm of traces of the 4-layer preset with smooth copper, and 0.28 dB with a
  roughness of 3 µm. The 3D solver [can do it](../derivations/3d_ec_fdtd#copper-loss), and lines use it. What is left is to
  set `ContinuousScene::copper_surface` for vias too, and to check it. Where: `engine/via_3d`. Done when a via with long
  traces loses as much as in 2.5D.
