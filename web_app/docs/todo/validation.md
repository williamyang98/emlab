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

## Round copper in 3D

- **Its steps make the impedance too low.** A round coaxial cable is 7.1 % low with 8 cells across its inner conductor,
  and 2.0 % with 32. The capacitance of vias is too high too. Where: `solid_pec_edges` and `sample_volume` in
  `ec_fdtd_3d/src/mesher/rasterise.rs`, which make each cell either copper or not. Done when cells can be partly copper,
  and the round cable is about as close as the square one.

## Tests that pass too easily

- **The capacitance of a via's side view** may be anything from 50 to 2000 fF, and the impedance of a pair seen from
  above 40 to 160 Ω. Where: `build_via_side` and `build_via_top` in `electrostatic_2d_scenarios/src/cases.rs`. Done when
  each has a reference, or a limit just above what it gives now.
- **The bus of 8 traces** only checks signs and symmetry. Where: `build_coupled_bus_8` in the same file. Done when the
  coupling of two neighbours is compared with something.
- **The effective εr of the 3D stripline** is 0.2 % off with a limit of 8 %. Where: `expectations` in
  `ec_fdtd_scenarios/src/cases/stripline.rs`.

## Speed

- **The time step in 3D is smaller than it has to be**, up to 1.7 times when the smallest cell is as long in all three
  directions. It is `1 / (c (1/dx + 1/dy + 1/dz))`, but the limit is `1 / (c √(1/dx² + 1/dy² + 1/dz²))`. Where:
  `try_calculate_cfl_timestep` in `ec_fdtd_3d/src/grid.rs`. Done when all 3D tests pass with the limit, with absorbers,
  thin copper and lumped parts, or when it is known why they can't.
- **The backdrilled via takes three times as long as the same via with its stub** (70 s and 24 s). One slice of its mesh
  is 7.5 µm thick, and the thinnest cell of the other is 25 µm, so it needs 2.4 times as many steps. To see it:
  `bench_scenarios -s via_25d_3d/six_layer_backdrilled --reps 1 --warmup 0`. Done when it takes about as long as the
  other, with the same result.
- **CI runs nothing in 3D**, as its machines have no GPU. Done when the quick ones run there on a software GPU, or when
  it is known that they can't.
