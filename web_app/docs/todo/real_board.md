# Real Board Stress Test

What is left of testing the trace impedance on the Olimex ESP32-PoE, in
`engine/pcb_import/tests/fixtures/olimex_esp32_poe_m2`. How it is compared with 3D, and how close it is, is in
[2.5D Trace Impedance](../design/trace_impedance#how-far-to-trust-it).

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

## Speed

- **A pair takes 10 to 20 s.** The demo board takes 0.2 s, as most of its cuts look the same. Few do on this board. To see
  it: profile `/TD±`. The USB pair takes 6 s for 28 cuts, 8 stubs and one via: 0.1 s for each cut close to ground and 0.3 s
  for the others, and about as long again for the stubs, several at once. Where: `TraceAnalysis::poll` solves one cut at
  a time, and `StubSolver` is the other large part. Done when
  `/TD±` takes less than 5 s with the same result.

## Accuracy

- **A plane that is split right across the board.** The way of the return current round it isn't counted. To see it: a
  trace over the slot between two supply planes, which has a caveat. Where: `find_gaps` in `plane_gaps.rs`. A pulse only
  sees the first few millimetres of the slot, so it could be cut off there. Done when such a slot is within 10% of a 3D
  simulation.
- **A short trace between planes that end.** `/RD±` has no place for a 3D port, since its planes stop or change within
  0.3 mm all along. Where: `TraceSetup::between_ports`. Done when it can be simulated with a stretch of line added at each
  end, or this is ruled out.
- **How even the board's own impedance is.** Whether each net stays within 10% of its mean, weighted by length, and how
  far it is from its target: 100 Ω for Ethernet, 90 Ω for USB. This is a finding about the board, not a test. Where:
  `TraceProfileResults::share_within`. Done when it can be read from Rust and Python.
