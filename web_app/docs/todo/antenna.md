# Antennas

The Antenna page (`engine/page_antenna`) has a patch, an inverted-F for Bluetooth and a phased array. The first two are designs
of `engine/antenna_3d`: an `AntennaConfig` in, S11 and the far field out. Still missing are a slot, and help with getting an antenna
to where it should be. The steps below are in the order in which to do them.

## Step D: a slot on a board

- **Add a slot in the ground plane, fed by a microstrip that crosses it on the other side.** The test that we have, in
  `ec_fdtd_scenarios/src/cases/slot_antenna.rs`, is a slot in a bare metal plate in air, fed in its middle. Move it to
  `antenna_3d` as well, as it can be compared with a formula. Done when both are slots of `antenna_3d`, and the one on a board is a type on the page.

## Step E: extras

- **Tune to a frequency.** A button that changes the length until the antenna resonates at the target. The resonance follows the length closely, so a few
  runs should do. Where: `ParamSearch` in `rf_math` searches for one size. Done when an inverted-F that is 10 % off gets to
  within 0.5 % of its target.
- **Gain and efficiency.** A small antenna on FR4 turns part of its power into heat, which the directivity doesn't show. The solver has the loss of
  dielectrics and copper, and the power that arrives in the far field. Where: `FarFieldResult::realized_gain_dbi` in `ec_fdtd_3d/src/ntff.rs`, which
  nothing but Python calls, and `PatchConfig::build`, which has no loss. The inverted-F has that of its board. Done when the results have both, and the efficiency of an antenna without loss is 100 % to within 3 %.
- **A meandered inverted-F**, which takes less of the board. Where: a shape of `InvertedFShape` in `antenna_3d/src/inverted_f.rs`. Texas Instruments
  and NXP publish some with their sizes. Done when it has a measurement beside it like the straight one.
- **Python.** `em_lab` has the array, but not the antennas of `antenna_3d`, which breaks a rule of the
  [Architecture](../guide/architecture#the-python-library). Done when `em_lab.antenna_3d` has every step of the pipeline, and
  `demo_patch_antenna.py` uses it instead of its own patch.
