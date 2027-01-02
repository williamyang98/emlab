# Antennas

The Phased Array 3D page (`engine/phased_array_3d`) steers the beam of a patch array. It should become an **Antenna** page for
antennas made of traces on a board: a patch, an inverted-F for Bluetooth, a slot, and the array. The first questions are then
whether the antenna resonates at the right frequency and whether it matches 50 Ω. The pattern comes after that.

`engine/antenna_3d` has the patch without a page: `PatchConfig` in, S11 and the far field out. The steps below build on it, in this order.

## Step B: an inverted-F for Bluetooth

- **Add an inverted-F for 2.45 GHz.** The ground is part of the antenna, so the size of the board, the area without copper and the
  place of the antenna on the board are sizes of the design. Start with a straight arm. A meandered one is smaller, and can follow.
  - **What it shares with the patch** is the run, S11 and the far field. `AntennaRun` in `antenna_3d/src/runner.rs` only knows
    `PatchConfig` now. The patch is fed by a line with a port halfway, and the inverted-F by a port between its feed and the ground.
  - **How long a run has to be** differs between antennas. `AntennaRun::total_steps` is a fixed time from the config. The tests stop when the energy has
    decayed, with `RunToStop` in `ec_fdtd_scenarios/src/run_to_stop.rs`, which designs can't use where it is now. A run that is too short makes the band look too wide.
  - **The peak of its pattern can be anywhere**, and not only above the board as for a patch. So `AntennaFarField::peak_dbi`
    has to look at the whole sphere.
  - **What it costs:** in a trial with 0.8 mm of FR4 and a board of 30 × 48 mm, 3 to 4 ns were enough. That took 8 s on an RTX 5060 Ti with
    cells of 0.8 mm, and 19 s with 0.4 mm, whose resonance was 0.3 % lower. An arm of 20 mm resonated at 2.70 GHz, and one of 24 mm
    at 2.19 GHz.
  - **Compare it with a measurement.** [Validation](../validation/antennas) has none of an antenna yet. Texas Instruments and others publish
    the dimensions and the measured S11 of such antennas. Check that the board they measured is described too.

  Done when a published antenna is on the list of tests, with its measured resonance and bandwidth beside ours.

## Step C: the page

- **Replace the Phased Array 3D page with an Antenna page**, which works like the Via and Transmission Line pages, as
  [Designing a Page](../guide/designing_a_page) says.
  - **Tabs:** Calculator with the type, the target frequency, the sizes, a drawing and the main results. Measurements with S11, the impedance at
    the feed, a Smith chart and the pattern. Then the 3D Workbench and the Profiler.
  - **3D runs when the user presses Run.** The page of today starts by itself.
  - **The array is one of the types**, and keeps its live steering, which only shows for that type. Its checks against theory belong on the
    Tests page.
  - **The far field is missing in the driver.** `PulsedDriver` in `visualiser_ui/src/pulsed_driver.rs` has to call
    `PulsedRun::eval_far_field` at the end of a run, without waiting for it, and give the pattern to the 3D scene.
  - **Where:** a new crate beside the other pages, `page_antenna`, as it needs `antenna_3d` and `phased_array_3d`, and two designs never depend on
    each other. What the other pages share is in `design_runs`.
  - **The address** of the page is `#/phased-array-3d` now, and the website links to it in `web_app/src/views/HomeView.vue`.

  Done when a patch, an inverted-F and an array can be edited and simulated on one page, and the old one is gone.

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
  nothing but Python calls, and `PatchConfig::build`, which has no loss. Done when the results have both, and the efficiency of an antenna without loss is 100 % to within 3 %.
- **Python.** `em_lab` has the array, but not the antennas of `antenna_3d`, which breaks a rule of the
  [Architecture](../guide/architecture#the-python-library). Done when `em_lab.antenna_3d` has every step of the pipeline, and
  `demo_patch_antenna.py` uses it instead of its own patch.
