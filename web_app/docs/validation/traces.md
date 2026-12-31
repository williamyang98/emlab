# Traces on imported boards

The impedance along a trace comes from many 2D cuts, with a 2.5D via wherever it changes layers: see [2.5D trace impedance](../design/trace_impedance). It is compared with a 3D simulation of the same copper, and with one measurement.

## Against 3D

The largest difference between the two TDR curves, anywhere along the trace. All have to stay within 10 %, which is also the usual tolerance of a board maker.

| Case | The board | Bare traces | With branches and pads |
| --- | --- | ---: | ---: |
| Straight line | Made up | 3.2 % | |
| Gap in the plane, 2 × 4 mm | Made up | 5.1 % | |
| Gap of 2 × 8 mm with ground vias beside it | Made up | 8.0 % | |
| Pair over a gap of 2 × 4 mm | Made up | 3.9 % | |
| USB pair, with one via and 3 mm without a plane | Olimex ESP32-PoE | 3.0 % | 3.0 % |
| Ethernet pair, with bends and one via | Olimex ESP32-PoE | 3.3 % | 5.9 % |
| One trace of that pair, with a via from ground to a supply plane that no via joins | Olimex ESP32-PoE | 9.3 % | |
| Line with an open stub of 8.35 mm | Antmicro | | 9.3 % |
| Short branch to a pad that is half over an opening | Made up | | 6.8 % |
| Short branch through a via to a pad on the bottom | Made up | | 10.0 % |

The last one is only just within the limit: its capacitance is 10 % more than in 3D. No short branch of a real board is here, as on the Olimex board [the line itself is up to 33 % off](../todo/board_features#vias-on-a-dense-board) where there is one.

The 3D curves are saved in `data/simulated`, so these tests need no GPU. How the two are compared, and what can go wrong in 3D, is at the top of `engine/board_scenarios/src/traces.rs`.

**Slanted traces [cut through the cells](../derivations/3d_ec_fdtd#round-copper) in 3D.** The straight line above, simulated at 0° and at 45°, is 3.2 and 1.0 % from 2.5D, with a limit of 5 %. The two are 2.2 % apart in 3D, mostly because the one at 0° [reads low](../todo/validation#copper-in-3d-that-doesn-t-follow-the-grid). When slanted traces were made of steps, the largest difference was 5.7 % for the bare Ethernet pair and 8.1 % for the open stub.

## Against a measurement

The 50 Ω line with an open stub, on a test board by Antmicro:

| | Measured | 2.5D | 3D | Limit |
| --- | --- | --- | --- | --- |
| The stub is a quarter of a wave long at | About 5.1 GHz | 4.65 GHz | 4.65 GHz | 12 % |
| Size of S11, 0.3 to 6 GHz | | Off by 0.12 (RMS) | | 0.15 |

2.5D and 3D agree, so the difference isn't from the 2.5D model. Its cause isn't known. `data/measured/antmicro_si_board/README.md` has the setup, what we know about the board and what we don't.

## What is missing

- **A second measured board**, best of all with a pair. The files of Antmicro's board have more measurements that aren't converted yet: a longer stub, two meanders and a filter.
- **Losses.** The profile has none, so a measured reflection is weaker than ours.
- **Other traces nearby.** A single trace beside its neighbours reads too low. That is on the [to-do list of the real board](../todo/real_board), and a meander would test it.
- **Parts on the trace**, such as a resistor in series.

## Where

| Where | What | In CI? |
| --- | --- | --- |
| `engine/board_scenarios/src/traces.rs` | Against the saved 3D curves, and a line at 0° and 45° in 3D | Yes, but not the line in two directions, which needs a GPU |
| `engine/board_scenarios/tests/saved_curves.rs` | Simulates the saved curves again | No, needs a GPU |
| `engine/board_scenarios/src/measured.rs` | Against the measurement | Yes |

| Files | Case |
| --- | --- |
| `data/boards/olimex_esp32_poe_m2` | The board with the USB and Ethernet pairs |
| `data/measured/antmicro_si_board/stub_short` | The board with the open stub, and its measurement |
| `data/simulated/trace_3d/line.json` | Straight line |
| `data/simulated/trace_3d/plane_gap.json` | Gap in the plane |
| `data/simulated/trace_3d/gap_with_vias.json` | Gap with ground vias beside it |
| `data/simulated/trace_3d/pair_over_gap.json` | Pair over a gap |
| `data/simulated/trace_3d/usb.json` | USB pair, bare |
| `data/simulated/trace_3d/usb_as_built.json` | USB pair, with branches and pads |
| `data/simulated/trace_3d/ethernet.json` | Ethernet pair, bare |
| `data/simulated/trace_3d/ethernet_as_built.json` | Ethernet pair, with branches and pads |
| `data/simulated/trace_3d/supply_via.json` | One trace of the Ethernet pair, with its via from ground to a supply plane |
| `data/simulated/trace_3d/open_stub.json` | Line with an open stub |
| `data/simulated/trace_3d/short_branch.json` | Short branch to a pad |
| `data/simulated/trace_3d/branch_via.json` | Short branch through a via |
