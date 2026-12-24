# Real Board Stress Test

What is left of testing the trace impedance on the Olimex ESP32-PoE, in
`engine/pcb_import/tests/fixtures/olimex_esp32_poe_m2`. How it is compared with 3D, and how close it is, is in
[2.5D Trace Impedance](../design/trace_impedance#how-far-to-trust-it).

## On the page

- **Nothing says why a trace that starts beside its plane is so high.** The planes are cleared around the pins of the
  Ethernet jack, so `/TD+` has 144 Ω in its second millimetre, and about 83 Ω after it. There is no gap on the board and
  no caveat, as `find_gaps` in `plane_gaps.rs` needs a plane before and after a gap. The value wasn't compared with 3D.
  Done when the stretch is marked, and compared.

## Branches and parts

- **Parts on the way.** The ESD protection chip and the 49.9 Ω resistors hang off the Ethernet pairs. Done when a
  capacitance or resistance can be given to a pin.
- **Continue through a part in series.** The SD card's clock goes through R40 and becomes another net. Done when a path
  can go on from one pin of a part to another.

## Accuracy

- **A plane that is split right across the board.** The way of the return current round it isn't counted. To see it: a
  trace over the slot between two supply planes, which has a caveat. Where: `find_gaps` in `plane_gaps.rs`. A pulse only
  sees the first few millimetres of the slot, so it could be cut off there. Done when such a slot is within 10% of a 3D
  simulation.
