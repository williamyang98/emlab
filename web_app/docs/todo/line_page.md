# One Page for Lines

A plan, to be done in the order below. The pages Transmission Line 2D and Transmission Line 3D become one page, as the
two via pages [did](../design/via_page): one design, solved in 2D and in 3D, with both results beside each other.

**Why.** The two solvers already share the design, `LineConfig` in `engine/line_design`, but each page keeps its own
copy of it. To compare them, you set up the same line twice.

**What stays apart.** 2D follows every edit, as it needs well under 0.1 s. 3D runs when you ask for it, and takes
seconds. 2D gives impedances and the effective εr. 3D adds S-parameters, dispersion and stitching vias.

## The mesher and the 3D solver

- **Broadside traces in 3D.** Nothing in the method prevents them: `Line3d::build` only draws one signal layer, with a
  source and a port between a trace and its plane. Start with one trace per layer, right above each other. That needs
  two signal layers, and a source and a port from one trace to the other. With planes, the common mode also needs a
  port to them. Shifted and mirrored traces stay in 2D, and the page says so. Done when a broadside pair agrees with
  2D.

## The page

- **The page itself.** The views are Calculator, Curves, 2D Workbench, 3D Workbench and Profiler.
  - The table has the columns 2D, 3D and the formula. It marks what changed since the 3D run, and can restore that
    design.
  - The 🔍 that finds a size for a target impedance always uses 2D.
  - Following edits, running 3D and showing the status work as on the Via page: move `cuts.rs`, `fdtd.rs` and
    `status.rs` of `engine/page_via` to code that both pages use, without the parts that only vias have.
  - There is no TDR, as a line has the same impedance everywhere.

  Done when one design gives both results without setting anything up twice.
- **The old pages and their Parameter Search go.** Curves replace the search: one size against the impedance, in 2D.
  Then nothing uses `engine/search_ui`. Done when the crate is gone and the old addresses open the new page.
- **Loss of a line in 2D.** The dB/m from the dielectrics and from the copper with its roughness, as the traces of a
  via [have it](../design/via_25d_solver#loss-in-the-copper). Where: `feed2d.rs` in `engine/via_design` works both
  out. Done when the table, the Curves and Python have it.
- **Tables and drawings like those of the Via page.** One table with the traces and one with the layers, drawings with
  letters, units in the headings, and highlights on hover. Done when the page has a design page of its own in the
  docs, and the Python demo solves one line in 2D and in 3D.

## At the end

- **The slow tests, once.** The steps above only run what they change. Afterwards, run the ignored tests of
  `engine/via_3d/tests/via_optimiser.rs`, about 45 minutes, as slanted copper changed the cells around the pads of a
  pair. Done when they pass, or their limits are explained.
