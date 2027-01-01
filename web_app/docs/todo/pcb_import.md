# PCB Import

The import page (`engine/page_pcb`) shows KiCad boards, and Gerber and drill files, and
calculates the impedance along a trace. How that works is in [Trace Impedance](../design/analysis/trace_impedance).

## Trace Impedance

- **Gaps under a pair aren't shown.** A pair's profile has no `plane_gaps`, so the page has no outline or section for a
  gap, and nothing says why the impedance goes up. Where:
  `Tracer::plane_gaps` in `trace_plan.rs`. Done when a pair's gaps are marked on the board, with the impedance of
  the cuts and without a detour.

## Layout of the page

- **Show the cross-section beside the board.** Moving along the trace and looking at the field means switching tabs.
  The timeline is on both. Where: `impedance_tab_ui` in
  `engine/page_pcb/src/impedance.rs` and `field_view_ui` in `field_view.rs` beside it. Done when a click on the trace updates a small field view on the
  Viewer tab, and the Cross-Section tab is no longer needed.
- **3D Sim doesn't simulate.** It only makes the scene of a crop and its mesh, and has no ports, run or results. Where: `engine/page_pcb/src/fdtd.rs`.
  `Trace3dScene` in `engine/pcb_import/src/trace_3d.rs` already has the ports of a trace. Done when a trace can be simulated there and compared with its
  calculated impedance, with the same tabs as Via and Transmission Line.

## Analyses from the stackup

These need only the stackup and what is imported already.

- **Width for a target impedance.** For each signal layer, the trace width, and the gap for a pair, that gives for
  example 50, 90 and 100 Ω. Where: the solver and search are in `transmission_line_2d`. Done when the Stackup panel has
  a table of them.
- **Impedance of every net.** A table of all nets with length, vias, lowest and highest impedance, and the share within
  the tolerance, sorted by the worst. Where: a loop over `TraceAnalysis`, with one `SliceCache` for all. Done when a row
  opens that net in Trace Impedance.
- **Length and delay matching.** Length and delay of each net from `total_length_m` and `vp_m_s`, and the skew within a
  pair and a group. Done when a group can be picked and shows its longest difference in ps.
- **Tolerance of the board maker.** Impedance with the dielectric thickness, permittivity, width and copper thickness at
  their limits. Done when the plot can show the range beside the nominal value.
- **Return path check.** Places on the whole board where a trace crosses a gap in its plane, or changes layers with no
  ground via near. Trace Impedance shows the gaps under the one trace that was calculated. Where: `find_gaps` and
  `ViaStep::return_vias` find them without solving any fields. Done when the crossings of every net are listed and marked
  on the board, without a profile.
- **Crosstalk.** Near and far-end coupling between a trace and its neighbours, from the capacitance matrix of the same
  cut. Where: `build_cross_section_scene` holds other nets at 0 V now. Done when the closest aggressor of a trace is
  named with its coupling.

## Accuracy of the trace impedance

- **The edge of the board.** The 3D simulation has dielectric up to the edge of the crop, also beyond the board's outline
  and in its notches. Only cut-outs are air. The cross-sections of a trace have dielectric everywhere, also in a cut-out.
  Where: step 1 of `build_fdtd_scene` in `fdtd3d.rs`, and `build_cross_section_scene` in `slicer.rs`. Done when a trace
  beside a slot or the edge has air there in both.
- **Losses.** Lines are lossless, so long traces show too little |S21| loss. The stackup has the loss tangent of a KiCad
  board or job file (`StackupLayer::loss_tangent`), but no copper roughness. Its vias can have the loss of the
  dielectrics, but are solved without it until the traces have it too. The [2.5D via
  solver](../design/solver/via_25d#loss-in-the-dielectric) shows how, also for the copper. Where: `PathElement::abcd` in
  `cascade.rs`, and `without_loss` in `via_plan.rs`. Done when |S21| of a long line agrees with a measured or published
  board.
- **Pairs that aren't side by side.** A pair whose nets change layers at different places is refused, and one with an
  uneven number of vias too. Where: `TracePlan::differential`. Done when the stretches that are side by side are
  solved as a pair, and the rest as two single traces.
