# To do

Work that is known about and deliberately left for later.

## 3D via designer (`engine/via_3d`)

The via designer is being reworked in phases: layer spans, backdrilling and stubs; copper pour on
the signal layers; a ring of return vias whose angles can be set so through-hole vias clear the
traces; a coarse stitching fence tying the pour to the planes; feed widths from the
`transmission_line_2d` solver; then the page, search, optimiser and Python bindings.

- **Microvias.** Laser-drilled microvias, stacked or staggered, are out of scope for now. They
  need their own drill model: a tapered (frustum) barrel one dielectric deep, a capture pad and a
  landing pad, and stacks of them joined by filled or offset vias. `ViaSpan` only describes one
  mechanically drilled, straight barrel.
- **Python bindings.** `em_lab_py` does not expose the new layer settings yet (`entry_layer`,
  `exit_layer`, `drill`, `backdrill_top`, `backdrill_bottom`, `non_functional_pads`) or the stub
  presets. They will be brought up to date once the rework settles.
