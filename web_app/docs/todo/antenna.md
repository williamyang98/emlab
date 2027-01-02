# Antennas

The Phased Array 3D page (`engine/phased_array_3d`) steers the beam of a patch array. It should become an **Antenna** page for
antennas made of traces on a board: a patch, an inverted-F for Bluetooth, a slot, and the array. The first questions are then
whether the antenna resonates at the right frequency and whether it matches 50 Ω. The pattern comes after that.

`engine/antenna_3d` has the patch and the inverted-F without a page: an `AntennaConfig` in, S11 and the far field out. The steps below build on it, in
this order.

## Step C: the page

- **Replace the Phased Array 3D page with an Antenna page**, which works like the Via and Transmission Line pages, as
  [Designing a Page](../guide/designing_a_page) says.
  - **Tabs:** Calculator with the type, the target frequency, the sizes, a drawing and the main results. Measurements with S11, the impedance at
    the feed, a Smith chart and the pattern. Then the 3D Workbench and the Profiler.
  - **3D runs when the user presses Run.** The page of today starts by itself.
  - **The array is one of the types**, and keeps its live steering, which only shows for that type. Its checks against theory belong on the
    Tests page.
  - **The inverted-F** has two shapes, `InvertedFShape`: one with a straight arm of any size, and the one of Texas Instruments, which is fixed. Offer both.
    The size of the board belongs beside the sizes of the antenna, as its ground is part of it.
  - **Say so if the run was too short.** It covers a fixed time from the config, which is long enough for the defaults. An antenna that is lower or
    narrower rings longer, and then its band looks too wide. `RunToStop` in `ec_fdtd_scenarios/src/run_to_stop.rs` stops when the energy has decayed, but
    designs can't use it where it is now.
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
  nothing but Python calls, and `PatchConfig::build`, which has no loss. The inverted-F has that of its board. Done when the results have both, and the efficiency of an antenna without loss is 100 % to within 3 %.
- **A meandered inverted-F**, which takes less of the board. Where: a shape of `InvertedFShape` in `antenna_3d/src/inverted_f.rs`. Texas Instruments
  and NXP publish some with their sizes. Done when it has a measurement beside it like the straight one.
- **Python.** `em_lab` has the array, but not the antennas of `antenna_3d`, which breaks a rule of the
  [Architecture](../guide/architecture#the-python-library). Done when `em_lab.antenna_3d` has every step of the pipeline, and
  `demo_patch_antenna.py` uses it instead of its own patch.
