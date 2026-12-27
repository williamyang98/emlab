# One Page for Lines

A plan, to be done in the order below. The pages Transmission Line 2D and Transmission Line 3D become one page, as the
two via pages [did](../design/via_page): one design, solved in 2D and in 3D, with both results beside each other.

**Where it is.** The page Transmission Line is there (`engine/page_line`), with one design for both solvers. The two old
pages are still beside it.

**What stays apart.** 2D follows every edit, as it needs well under 0.1 s. 3D runs when you ask for it, and takes
seconds. 2D gives impedances and the effective εr. 3D adds S-parameters, dispersion and stitching vias.

## The page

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
