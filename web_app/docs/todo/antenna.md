# Antennas

The Antenna page (`engine/page_antenna`) has a patch, an inverted-F, a slot and a phased array. The first three are designs of
`engine/antenna_3d`: an `AntennaConfig` in, S11 and the far field out. "Tune length" changes the length until the antenna resonates
at the target. Still missing are the losses, an antenna that takes less room, and Python.

## Step E: extras

- **Gain and efficiency.** A small antenna on FR4 turns part of its power into heat, which the directivity doesn't show. The solver has the loss of
  dielectrics and copper, and the power that arrives in the far field. Where: `FarFieldResult::realized_gain_dbi` in `ec_fdtd_3d/src/ntff.rs`, which
  nothing but Python calls, and `PatchConfig::build`, which has no loss. The inverted-F and the slot have that of their board. Done when the results have both, and the efficiency of an antenna without loss is 100 % to within 3 %.
- **A meandered inverted-F**, which takes less of the board. Where: a shape of `InvertedFShape` in `antenna_3d/src/inverted_f.rs`. Texas Instruments
  and NXP publish some with their sizes. Done when it has a measurement beside it like the straight one.
- **Python.** `em_lab` has the array, but not the antennas of `antenna_3d`, which breaks a rule of the
  [Architecture](../guide/architecture#the-python-library). Done when `em_lab.antenna_3d` has every step of the pipeline, and
  `demo_patch_antenna.py` uses it instead of its own patch.
