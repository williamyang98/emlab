# PCB Import

The import page (`engine/pcb_import`) reads KiCad boards, and Gerber and drill files, shows the board, and
calculates the impedance along a trace. How that works is in [Trace Impedance](../design/trace_impedance).

## Reading the files

- **Copper that is repeated or turned by a command.** `%SR`, `%AB`, `%LM`, `%LR` and `%LS` only give a warning. KiCad
  doesn't write them. Where: `unsupported_command` in `gerber.rs`. Done when a panel with `%SR` has all its copies.
- **Pads without a net in Gerber files.** KiCad gives them all the net `N/C`, so they count as one net, and the page
  lists it. A KiCad board gives each its own name. Where: `parse_gerber`, which could leave the net out. Done when
  two such pads have two names.
- **Text on the copper of a KiCad board.** It is left out with a warning, as its shape needs KiCad's font. Where:
  `Import::graphic` in `kicad.rs`. Done when the text is there as in the Gerber files, or it is decided that a warning
  is enough.

## Drawing the board

- **Large pours are filled wrongly.** Some pours with more than about 3,000 corners get triangles over their gaps or
  outside the board, on 11 of 16 of KiCad's demo boards. Only the 2D and 3D views use them, not the solvers. Where:
  `triangulate_ring` in `triangulate.rs`. Done when the triangles of every pour have the same area as the pour.
- **Copper over a cut-out.** The 2D view hides it and the 3D simulation takes it away, but the 3D view shows it. A board
  that passes KiCad's checks has none. Where: `build_board_mesh_3d` in `preview3d/mesh.rs`.

## Impedance tab

- **Gaps under a pair aren't shown.** A pair's profile has no `plane_gaps`, so the page has no outline or section for a
  gap, and nothing says why the impedance goes up. Where:
  `Tracer::plane_gaps` in `trace_plan.rs`. Done when a pair's gaps are marked on the board, with the impedance of
  the cuts and without a detour.

## Layout of the page

- **Decide where more analyses go.** The page has four tabs, and two of them, Impedance and 2D Cross-Section, are one
  tool. That is fine for now. The [style guide](../guide/egui_style_guide) allows no third row of navigation, so there
  are two ways to grow:
  - Views of the same trace go in the strip above the plots, next to Impedance & TDR and S-Parameters.
  - Questions about the whole board go in one new "Analysis" tab, with a list of the analyses at the left.

  Where: `PcbImportPage::ui` in `page/mod.rs`, and `plots_ui` in `page/plots.rs`. Do this with the
  first analysis below that doesn't fit next to the plots. Done when that one is in and the view bar has at most five tabs.
- **Show the cross-section beside the board.** Moving along the trace and looking at the field means switching tabs.
  The timeline is on both. Where: `impedance_tab_ui` in
  `page/impedance.rs` and `field_view_ui` in `page/field_view.rs`. Done when a click on the trace updates a small field view on the
  Impedance tab, and the 2D Cross-Section tab is no longer needed.
- **Open a cross-section or via in its own page.** The 2D Transmission Line and Via 2.5D pages have the optimisers, and
  this page shouldn't get copies. Where: `ViaJumpPlan::model` already makes the via's design. Done when a button
  on a section opens the other page with its stackup, widths and gap filled in.

## Analyses from the stackup

These need only the stackup and what is imported already.

- **Width for a target impedance.** For each signal layer, the trace width, and the gap for a pair, that gives for
  example 50, 90 and 100 Ω. Where: the solver and search are in `transmission_line_2d`. Done when the Stackup panel has
  a table of them.
- **Impedance of every net.** A table of all nets with length, vias, lowest and highest impedance, and the share within
  the tolerance, sorted by the worst. Where: a loop over `TraceAnalysis`, with one `SliceCache` for all. Done when a row
  opens that net in the Impedance tab.
- **Length and delay matching.** Length and delay of each net from `total_length_m` and `vp_m_s`, and the skew within a
  pair and a group. Done when a group can be picked and shows its longest difference in ps.
- **Tolerance of the board maker.** Impedance with the dielectric thickness, permittivity, width and copper thickness at
  their limits. Done when the plot can show the range beside the nominal value.
- **Return path check.** Places on the whole board where a trace crosses a gap in its plane, or changes layers with no
  ground via near. The Impedance tab shows the gaps under the one trace that was calculated. Where: `find_gaps` and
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
  board or job file (`StackupLayer::loss_tangent`), but no copper roughness. Where: `PathElement::abcd` in
  `cascade.rs`. Done when |S21| of a long line agrees with a measured or published board.
- **Pairs that aren't side by side.** A pair whose nets change layers at different places is refused, and one with an
  uneven number of vias too. Where: `TracePlan::differential`. Done when the stretches that are side by side are
  solved as a pair, and the rest as two single traces.
- **One pour clearance for all layers.** The via model has a single `CoplanarPour`, so it gets the mean of the clearances
  on the layers that the via is drilled through, and the trace gap of the entry side. Where: `pour_radius` and
  `trace_pour_gap` in `via_plan.rs`. Done when a via whose layers have different clearances gets each of them.
- **Backdrills in Gerber files.** They are used when a board has them (`DrillHole::backdrill_to_layer`), but only a
  KiCad board or one in JSON can: `load_gerber_bundle` reads a backdrill file as one more set of holes. Where: step 4 in
  `gbrjob.rs`. Done when a backdrill file sets `backdrill_to_layer` on the vias it drills into.
