# PCB Import

The import page (`engine/pcb_import`) reads Gerber and drill files, shows the board, and calculates the impedance
along a trace. How that works is in [Trace Impedance](../design/trace_impedance).

## Impedance tab

In this order, each in its own commit:

1. **Split `page.rs`.** It has over 3,000 lines with all four tabs. Done when the board canvas, the layer panel and the
   Impedance tab are in files of their own, with nothing changed on screen.
2. **The layout of the other solver pages.** Left: the layer and display panel of the Board Inspector, with the same
   settings in both tabs. Right: Calculate, the result, the sections, and details of the selected one, with a small
   impedance plot and a small S-parameter plot. A button expands the plots under the board, so that a click on them
   still shows the place on the board. Where: `impedance_tab_ui`. Done when the plots are only under the board while
   expanded.
3. **3D view.** The board canvas has a 2D and 3D switch in the Board Inspector only. Where: `board_canvas_ui` and
   `preview3d`. Done when the Impedance tab has it too, with the sections coloured and each via's region as a see-through
   volume between its entry and exit layers, and its stub in another colour.
4. **Impedance labels on the board.** One per section. Labels that don't fit are hidden until there is room, except the
   selected section's and the worst one's. Done in 2D and 3D, with a switch in the display panel.
5. **Keep the results of several nets.** So that traces can be compared, and coloured together on the board. Where:
   `PcbImportPage::solved` holds one. Done when a list of calculated nets and pairs switches between them, and an edit
   of the stackup marks all of them as outdated.

## Layout of the page

- **Decide where more analyses go.** The page has four tabs, and two of them, Impedance and 2D Cross-Section, are one
  tool. That is fine for now. The [style guide](../guide/egui_style_guide) allows no third row of navigation, so there
  are two ways to grow:
  - Views of the same trace go in the strip above the plots, next to Impedance & TDR and S-Parameters.
  - Questions about the whole board go in one new "Analysis" tab, with a list of the analyses at the left.

  Where: `PcbImportPage::ui` and `plots_and_summary_ui` in `page.rs`. Do this with the
  first analysis below that doesn't fit next to the plots. Done when that one is in and the view bar has at most five tabs.
- **Show the cross-section beside the board.** Moving along the trace and looking at the field means switching tabs.
  Where: `impedance_tab_ui` and `slice_inspector_ui`. Done when a click on the trace updates a small field view on the
  Impedance tab, and the 2D Cross-Section tab is no longer needed.
- **Open a cross-section or via in its own page.** The 2D Transmission Line and Via 2.5D pages have the optimisers, and
  this page shouldn't get copies. Where: `TraceAnalysis::via_config` already makes the via's design. Done when a button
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
- **Return path check.** Places where a trace crosses a gap in its plane, or changes layers with no ground via near.
  Where: `SliceSignature` and `find_return_vias` have what is needed. Done when the crossings are listed and marked on
  the board without solving any fields.
- **Crosstalk.** Near and far-end coupling between a trace and its neighbours, from the capacitance matrix of the same
  cut. Where: `build_cross_section_scene` holds other nets at 0 V now. Done when the closest aggressor of a trace is
  named with its coupling.

## Accuracy of the trace impedance

- **Losses.** Lines are lossless, so long traces show too little |S21| loss. The stackup needs a loss tangent and copper
  roughness first. Where: `PathElement::abcd` in `profile.rs`. Done when |S21| of a long line agrees with a measured or
  published board.
- **Ends of a branched net.** The leftmost and rightmost ends are used unless the board has ports. Where:
  `extract_trace_path` takes hints for both ends, but the page has no way to pick them. Done when both ends can be
  clicked on the board, and the branches on the way are in the cascade as stubs.
- **Pairs that aren't side by side.** A pair whose nets change layers at different places is refused, and one with an
  uneven number of vias too. Where: `TraceAnalysis::differential`. Done when the stretches that are side by side are
  solved as a pair, and the rest as two single traces.
- **Impedance of a via.** The list shows its barrel's impedance alone. The KiCad test board's via says 141 Ω, while the
  TDR curve stays between 100 and 104 Ω. Where: `ViaJumpResult::core_z_ohms`. Done when the list shows a
  number that can be compared with the target.
- **One pour clearance for all layers.** The via model has a single `CoplanarPour`, so it gets the mean of the clearances
  on the layers that the via is drilled through, and the trace gap of the entry side. Where: `pour_radius` and
  `trace_pour_gap` in `profile.rs`. Done when a via whose layers have different clearances gets each of them.
- **Backdrills in Gerber files.** They are used when a board has them (`DrillHole::backdrill_to_layer`), but only a
  board in JSON can: `load_gerber_bundle` reads a backdrill file as one more set of holes. Where: step 4 in
  `gbrjob.rs`. Done when a backdrill file sets `backdrill_to_layer` on the vias it drills into.
