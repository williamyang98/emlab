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
  `exit_layer`, `drill`, `backdrill_top`, `backdrill_bottom`, `non_functional_pads`), the ground
  `pour` or the stub presets. The Rust `StitchingCage` is gone: the return vias are now a
  `ReturnViaRing` (radius, via size, round or square shape, drill span, and auto or explicit
  angles). Python's `StitchingCage` still works through a shim in `em_lab_py/src/via_3d.rs` that
  turns it into an evenly spaced ring buried between the core planes, so it can't express a
  through-hole ring with gaps, square vias or auto placement. They will be brought up to date once
  the rework settles.
