# Real Board Stress Test

The trace impedance analysis (see [Trace Impedance](../design/trace_impedance)) on a real, untidy board: the Olimex
ESP32-PoE, revision M2, in `engine/pcb_import/tests/fixtures/olimex_esp32_poe_m2`. It has four layers, branches,
through-hole pins, vias without ground vias near them, and planes that aren't all ground.

What was decided:

- Every check runs from a Rust test or a Python script, without any UI code. The page calls the same functions.
- What is expected comes from the KiCad board file or from the 3D solver, never from an earlier result of ours.
- A net either has a full profile, or its results say what was left out.

## Branches and parts

- **Parts on the way.** The ESD protection chip and the 49.9 Ω resistors hang off the Ethernet pairs. Done when a
  capacitance or resistance can be given to a pin.
- **Continue through a part in series.** The SD card's clock goes through R40 and becomes another net. Done when a path
  can go on from one pin of a part to another.

## Accuracy

- **The way round a plane gap.** The return current goes round the gap, so in 3D the bump lasts longer. Over the 2 mm
  long, 4 mm wide gap of the demo board the profile peaks at 77 Ω and 3D at 86 Ω, and 20 ps later it is 62 against 73 Ω.
  Pairs hardly show it. Where: `synthesize_profile` cascades each cut as a line, and could add the inductance of the
  detour. Done when the whole curve is within 10% in
  `a_gap_in_the_plane_gives_as_high_a_bump_as_in_3d`, or a caveat says which gaps are affected.
- **A trace beside the other's via.** Each trace of `/TD±` passes 0.15 mm from the via pad of the other one. The
  capacitance between them is in neither the cuts nor the via model, so the profile is 11.5% too high at that via without
  pads and branches, and 9.7% with them. Where: `patches.rs` can solve it, and `record_via` in `profile.rs` is where it
  would be added. Done when `an_ethernet_pair_is_as_in_3d` passes at 10%.
- **A short trace between planes that end.** `/RD±` has no place for a 3D port, since its planes stop or change within
  0.3 mm all along. Where: `TraceSetup::between_ports`. Done when it can be simulated with a stretch of line added at each
  end, or this is ruled out.
- **How even the board's own impedance is.** Whether each net stays within 10% of its mean, weighted by length, and how
  far it is from its target: 100 Ω for Ethernet, 90 Ω for USB. This is a finding about the board, not a test. Where:
  `TraceProfileResults::share_within`. Done when it can be read from Rust and Python.
