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

## Exact formulas in 2D

These take milliseconds and run in CI. Where: `electrostatic_2d_scenarios/src/cases.rs`.

- **A round wire over a plane, and two wires.** Tests round copper, and how much air around them is enough.
- **A coaxial cable that is off-centre.** The same without the open edge.
- **A coaxial cable with two dielectrics.** Tests a curved boundary between them.
- **Two spheres, one in the other.** Tests the axisymmetric solver with a boundary that is curved in both directions.
- **A disc over a plane**, with Kirchhoff's formula. It is approximate, but it is the only one for the capacitance of a
  pad.
- **A stripline without thickness.** Cohn's formula is exact then. It would show if the 2 to 4 % that ours are off are
  from us or from what the formula adds for the thickness.
- **A coplanar line.** `grounded_cpw_z0` in `rf_math` has the formula, but the validation page says that there is none.
  It is for copper without thickness: tried on three lines, 2D is 0.2 to 1.6 % below it with copper of 1 µm, and 5 to 12
  % with 35 µm.

## Copper in 3D that doesn't follow the grid

- **Slanted tracks and polygons are still made of steps.** Only round copper cuts through cells: cylinders, discs,
  spheres and cones. At 45° a trace differs by less than 3 % from a straight one. Where: `Round::new` in
  `ec_fdtd_3d/src/mesher/cut.rs`. Done when a line at 45° has the same impedance as a straight one to within 1 %.
- **A round cable is slightly too slow.** Its effective εr is 2.0 % too high with 8 cells across the inner conductor,
  as small faces get more inductance to stay stable. Where: `CutCopper::stable_with` in
  `ec_fdtd_3d/src/cut_copper.rs`. A method that borrows area from the next cell instead may be closer. Done when it is
  within 1 %.

## Tests that pass too easily

- **The capacitance of a via's side view** may be anything from 50 to 2000 fF, and the impedance of a pair seen from
  above 40 to 160 Ω. Where: `build_via_side` and `build_via_top` in `electrostatic_2d_scenarios/src/cases.rs`. Done when
  each has a reference, or a limit just above what it gives now.
- **The bus of 8 traces** only checks signs and symmetry. Where: `build_coupled_bus_8` in the same file. Done when the
  coupling of two neighbours is compared with something.
- **The effective εr of the 3D stripline** is 0.2 % off with a limit of 8 %. Where: `expectations` in
  `ec_fdtd_scenarios/src/cases/stripline.rs`.

- **The impedance of a via with only two return vias** isn't what the 2D cut says: 3D is 10 % below it for a single via,
  and 18 % for a pair. With 6 return vias it is 3 %, and with 8 it is 1 %. So the check on the Via 3D page fails for the
  first two. Where: `coax_z0_2d` and `coax_z0_tolerance` in `via_design/src/config.rs`. Done when the page only checks
  vias that look like a coaxial cable, or when it is known why the two differ.

## Slow tests that fail

- **Three of the nine slow tests of the 3D via optimiser.** Its designs are good, but the tests are out of date. Two say
  that there is no warm start without a core, and now there always is one, from the 2.5D solver. Setting the parameters
  back to compare them with the original also leaves an antipad of its own at the exit. And the pair from the top to an
  inner layer now uses up its 10 runs, with a better result than before (1.7 Ω instead of 3.0 Ω). Where: `check` and the
  three tests in `via_3d/tests/via_optimiser.rs`. Done when all nine pass.

## Speed

- **The backdrilled via takes three times as long as the same via with its stub** (46 s and 14 s). One slice of its mesh
  is 7.5 µm thick, and the thinnest cell of the other is 25 µm, so it needs 2.7 times as many steps. To see it:
  `bench_scenarios -s via_25d_3d/six_layer_backdrilled --reps 1 --warmup 0`. Done when it takes about as long as the
  other, with the same result.
- **CI runs nothing in 3D**, as its machines have no GPU. Done when the quick ones run there on a software GPU, or when
  it is known that they can't.
