# Real Board Stress Test

The trace impedance analysis (see [Trace Impedance](../design/trace_impedance)) on a real, untidy board: the Olimex
ESP32-PoE, revision M2, in `engine/pcb_import/tests/fixtures/olimex_esp32_poe_m2`. It has four layers, branches,
through-hole pins, vias without ground vias near them, and planes that aren't all ground.

What was decided:

- Every check runs from a Rust test or a Python script, without any UI code. The page calls the same functions.
- What is expected comes from the KiCad board file or from the 3D solver, never from an earlier result of ours.
- A net either has a full profile, or its results say what was left out.

## On the page

- **Look at the board in the app.** Gaps in the planes, branches and the pads of vias were only looked at on the demo
  board, or tested without the page. Many small gaps close together could crowd the labels and the list of sections. To
  see it: load the Gerber files, and calculate `/TD+` and the USB pair. Done when both can be read in 2D and 3D, in the
  dark and light theme, and what is wrong has its own item.

## Branches and parts

- **Parts on the way.** The ESD protection chip and the 49.9 Ω resistors hang off the Ethernet pairs. Done when a
  capacitance or resistance can be given to a pin.
- **Continue through a part in series.** The SD card's clock goes through R40 and becomes another net. Done when a path
  can go on from one pin of a part to another.

## Accuracy

- **A plane that is split right across the board.** The way of the return current round it isn't counted if the gap goes
  on for more than 6 mm beside the trace, and a caveat says so. To see it: a trace over the slot between two supply
  planes. Where: `find_gaps` in `plane_gaps.rs`. A pulse only sees the first few millimetres of the slot, so it could be
  cut off there. Done when such a slot is within 10% of a 3D simulation.
- **A short trace between planes that end.** `/RD±` has no place for a 3D port, since its planes stop or change within
  0.3 mm all along. Where: `TraceSetup::between_ports`. Done when it can be simulated with a stretch of line added at each
  end, or this is ruled out.
- **How even the board's own impedance is.** Whether each net stays within 10% of its mean, weighted by length, and how
  far it is from its target: 100 Ω for Ethernet, 90 Ω for USB. This is a finding about the board, not a test. Where:
  `TraceProfileResults::share_within`. Done when it can be read from Rust and Python.
