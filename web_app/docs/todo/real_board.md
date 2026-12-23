# Real Board Stress Test

The trace impedance analysis (see [Trace Impedance](../design/trace_impedance)) on a real, untidy board: the Olimex
ESP32-PoE, revision M2, in `engine/pcb_import/tests/fixtures/olimex_esp32_poe_m2`. It has four layers, branches,
through-hole pins, vias without ground vias near them, and planes that aren't all ground.

What was decided:

- Every check runs from a Rust test or a Python script, without any UI code. The page calls the same functions.
- What is expected comes from the KiCad board file or from the 3D solver, never from an earlier result of ours.
- A net either has a full profile, or its results say what was left out.

## Branches and parts

- **Branches as stubs.** Branches off the path are named in a caveat but left out of the cascade. Where:
  `note_branches` in `profile.rs`. Done when each is an open stub in the cascade, and a pad on the way adds its
  capacitance.
- **Parts on the way.** The ESD protection chip and the 49.9 Ω resistors hang off the Ethernet pairs. Done when a
  capacitance or resistance can be given to a pin.
- **Continue through a part in series.** The SD card's clock goes through R40 and becomes another net. Done when a path
  can go on from one pin of a part to another.

## Accuracy

- **Compare with the 3D solver.** Three small crops: a straight pair, a trace over a gap in the plane, and a via. The via
  is compared by its TDR curve at the same rise time, since its barrel's impedance has no equal in 3D. Where:
  `build_fdtd_scene` cuts out the crops. Done when both agree within 10%, in slow `gpu_` tests.
- **How even the board's own impedance is.** Whether each net stays within 10% of its mean, weighted by length, and how
  far it is from its target: 100 Ω for Ethernet, 90 Ω for USB. This is a finding about the board, not a test. Where:
  `TraceProfileResults::share_within`. Done when it can be read from Rust and Python.
