# To do

Work that is known about and deliberately left for later.

## 3D via designer (`engine/via_3d`)

The via designer covers layer spans, backdrilling and stubs; ground pour on any signal layer the
stackup marks "Sig + GND", which is all the ground a 2-layer board has; a ring of return vias
whose angles can be set so through-hole vias clear the traces; a coarse stitching fence tying the
pour to the other ground; and feed widths from the `transmission_line_2d` solver. Python has all
of it (`em_lab.via_3d`).

- **Microvias.** Laser-drilled microvias, stacked or staggered, are out of scope for now. They
  need their own drill model: a tapered (frustum) barrel one dielectric deep, a capture pad and a
  landing pad, and stacks of them joined by filled or offset vias. `ViaSpan` only describes one
  mechanically drilled, straight barrel.
