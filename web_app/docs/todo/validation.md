# Validation Tests

Tests that would show more than the ones we have. What is compared now, and how close it is, is in
[Validation](../validation/). Measurements that would help are listed there too.

## Exact formulas in 3D

- **A rectangular waveguide with a slab of dielectric in it.** Exact: the frequency below which nothing gets through,
  the phase, and what the slab reflects. It tests waves that aren't alike at all frequencies, which no line does. Done
  when it is on the list of tests.
- **Crosstalk between two striplines.** Follows from the even and odd mode. At the far end there should be almost none,
  as both modes are equally fast, so a mistake is easy to see. Done when both ends are compared.
- **The exact dipole test isn't on the list.** `core/dipole` only checks that some radiation arrives and that it is
  absorbed. The one that compares the pattern with the formula only runs in cargo. Where:
  `gpu_hertzian_dipole_ntff_matches_analytic_directivity_pattern_and_poynting_power` in `ec_fdtd_3d/tests/ntff.rs`. Done
  when `core/dipole` compares them, and the validation page of antennas names it.

## The formula for stripline pairs of thick copper

- **The differential impedance is too high, most of all for close pairs.** With 35 µm of copper between planes 0.8 mm
  apart, by 2.4 % for traces of 0.28 mm with a gap of 0.3 mm, by 6 % with a gap of 0.15 mm, and by 12 % for traces and
  a gap of 0.1 mm. The common impedance is 1 to 4 % too low. Without thickness, both are exact. We only scale both modes
  as the thickness changes a single trace, which leaves out the sides that face each other. Cohn (1955) has another rule
  for close gaps, which adds `2 t / (η₀ s)` for them, and is 0.6 to 2.1 % too high in the same cases. Where:
  `coupled_stripline_cohn` in `rf_math/src/lib.rs`. Done when a test compares it with 2D for several gaps, to
  within 2.5 %.

## Hatched planes in a solver that isn't ours

- **Solve a few hatched lines with [Palace](https://github.com/awslabs/palace)**, which is free and uses finite elements. It would
  show who is right where [2D and 3D differ](../validation/lines#hatched-planes): 2.6 % for the even mode of a pair, and
  2 to 3 % for a flexible pair over the openings. For bars at 45°, we only have one line that others solved with CST.
  - **What to solve:** half a period of the hatch, once for the electric field and once for the magnetic one. That gives the
    capacitance and the inductance without ports or a pulse, which are what we don't trust in our 3D.
  - **Try it on two lines first:** over a solid plane, and over the openings of a hatch at 0°. Both should be within 0.5 % of
    what we have. Then a microstrip and a pair at 45°, the flexible pair at two places, and a stripline with both planes
    hatched, each with finer meshes until the result stays the same.
  - **The inductance is the hard part.** The current has to come in through a gap in the trace, which adds some of its own.
    Solving two lengths and taking the difference should remove it.
  - **It has no Windows version**, but can be built in WSL. The tests only need its numbers, so CI doesn't need Palace.

  Where: a folder in `data/simulated`, as `data/README.md` says, with the script that makes the numbers. The tests go beside
  those in `board_scenarios/src/hatched_published.rs`. Done when 2D is compared with it for these lines.

## Curved dielectrics in 2D

- **The effective εr is too high where a boundary between dielectrics is curved**, by 0.9 % in a cable with two of them
  and 16 cells across the radius of the inner conductor. It halves with the size of the cells. Each cell on the boundary
  gets the average εr of both, which is only right for a field along the boundary. Where: `rasterise` in
  `electrostatic_2d/src/mesher/mod.rs`, and `layered_coax` in `electrostatic_2d_scenarios/src/exact.rs`. Boards have
  flat boundaries, which are on grid lines, so this matters little. Done when the cable is within 0.2 %.

## Copper in 3D that doesn't follow the grid

- **Straight traces of a board read low in 3D.** Their edges are on grid lines, where copper acts as if it were a bit
  wider: 1.6 % too low with cells of 0.04 mm, and 5 % with 0.1 mm. A trace at 45° cuts through the cells and is within
  1 % with 0.04 mm, so the two are 2.2 % apart. With its edges a third of a cell from a line, as etched lines have
  them (`Line3d::cut_edges`), a straight one was 1.4 % too low with 0.1 mm instead of 5 %. Where: `mesher` in
  `pcb_import/src/trace_3d.rs`. The saved curves have to be simulated again after it. Done when a line at 45° has the
  same impedance as a straight one to within 1 %.
- **A round cable is slightly too slow.** Its effective εr is 2.0 % too high with 8 cells across the inner conductor,
  as small faces get more inductance to stay stable. Where: `CutCopper::stable_with` in
  `ec_fdtd_3d/src/cut_copper.rs`. A method that borrows area from the next cell instead may be closer. Done when it is
  within 1 %.

## Tests that pass too easily

- **The capacitance of a via's side view** may be anything from 50 to 2000 fF, and the impedance of a pair seen from
  above 40 to 160 Ω. Where: `build_via_side` and `build_via_top_core` in `electrostatic_2d_scenarios/src/cases.rs`. Done
  when each has a reference, or a limit just above what it gives now.
- **The bus of 8 traces** only checks signs and symmetry. Where: `build_coupled_bus_8` in the same file. Done when the
  coupling of two neighbours is compared with something.
- **The impedance of a via with only two return vias** isn't what the 2D cut says: 3D is 10 % below it for a single via,
  and 18 % for a pair. With 6 return vias it is 3 %, and with 8 it is 1 %. So the check in the 3D Workbench of the Via
  page fails for the first two. Where: `coax_z0_2d` and `coax_z0_tolerance` in `via_design/src/config.rs`. Done when the
  page only checks vias that look like a coaxial cable, or when it is known why the two differ.

## Speed

- **The backdrilled via takes three times as long as the same via with its stub** (46 s and 14 s). One slice of its mesh
  is 7.5 µm thick, and the thinnest cell of the other is 25 µm, so it needs 2.7 times as many steps. To see it:
  `bench_scenarios -s via_25d_3d/six_layer_backdrilled --reps 1 --warmup 0`. Done when it takes about as long as the
  other, with the same result.
- **CI runs nothing in 3D**, as its machines have no GPU. Done when the quick ones run there on a software GPU, or when
  it is known that they can't.
