# Real Board Stress Test

What is left of testing the trace impedance on the Olimex ESP32-PoE, in
`data/boards/olimex_esp32_poe_m2`. How it is compared with 3D, and how close it is, is in
[2.5D Trace Impedance](../design/trace_impedance#how-far-to-trust-it).

## Branches and parts

- **Parts on the way.** The ESD protection chip and the 49.9 Ω resistors hang off the Ethernet pairs. Done when a
  capacitance or resistance can be given to a pin.
- **Continue through a part in series.** The SD card's clock goes through R40 and becomes another net. Done when a path
  can go on from one pin of a part to another.

## Accuracy

- **Traces beside a single trace count as ground.** Their voltage isn't 0, so the impedance reads too low. In 3D, a trace
  of 0.15 mm with a quiet one 0.15 mm beside it, matched at both ends, is half-way between a cut that holds the other at
  0 V and one that lets it float:

  | Height over the plane | At 0 V | Floating | Half-way, less the 4.5 % that 3D reads low | 3D |
  | --- | --- | --- | --- | --- |
  | 0.2 mm | 68.6 Ω | 72.8 Ω | 67.5 Ω | 67.0 Ω |
  | 0.48 mm | 85.6 Ω | 102.2 Ω | 89.7 Ω | 89.0 Ω |
  | 1.2 mm | 96.1 Ω | 135.8 Ω | 110.7 Ω | 109.9 Ω |

  Without a plane, as at the start of `/TD+`, it was closer to floating: the pulse sees 95 to 115 Ω in 3D, 82 to 86 Ω at
  0 V, and 98 to 111 Ω floating. Such stretches have a caveat now. Where: `build_scene` in `slicer.rs`. Done when a trace
  beside a quiet one is within 10 % of 3D at all three heights, and at the start of `/TD+`.
- **3D doesn't see a long branch properly.** The cells are only fine at the tested trace, not at its branches and their
  pads. With an open stub of 8.35 mm (`data/measured/antmicro_si_board`), the resonance in 3D was anywhere from 4 to
  8.6 GHz, depending on the grid. With cells of `resolution_m` at the stub and the pad at its end, it was 4.65 GHz, and
  4.67 GHz with smaller cells. Where: `mesher` in `trace_3d.rs`. Done when this stub is within 2 % of the profile at two
  cell sizes, and the curves in `data/simulated/trace_3d` are simulated again.
- **A plane that is split right across the board.** The way of the return current round it isn't counted. To see it: a
  trace over the slot between two supply planes, which has a caveat. Where: `find_gaps` in `plane_gaps.rs`. A pulse only
  sees the first few millimetres of the slot, so it could be cut off there. Done when such a slot is within 10% of a 3D
  simulation.
