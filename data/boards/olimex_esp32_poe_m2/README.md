# Olimex ESP32-PoE, revision M2

A test board for `pcb_import`: a real four-layer design, used read-only.

- **Made by** OLIMEX Ltd, <https://github.com/OLIMEX/ESP32-POE>
- **Copied from** `HARDWARE/ESP32-PoE-hardware-revision-M2/Gerbers` at commit
  `a48aefca610ede3c000a1c92d3aa2effb6c1650e`
- **Licence** Apache License 2.0, in `LICENSE`. This folder is not under the MIT licence of the rest of this repository.

| File | From |
| --- | --- |
| `gerbers/*.gbr`, `gerbers/*.drl` | Olimex, unmodified. Silkscreen and paste are left out. They are named "Rev_M" and are a little older than the M2 board file: they lack its resistor R23. All other pins, traces and vias are the same. |
| `gerbers/ESP32-PoE_Rev_M.gbrjob` | Written for this repository, as Olimex publishes none. It has the stackup of `ESP32-PoE_Rev_M2.kicad_pcb`, whose three equal dielectrics look like nominal values. |
| `kicad_nets.json` | Made from `ESP32-PoE_Rev_M2.kicad_pcb` with `kicad_nets.py`: the trace lengths, vias and pins of each net, which the tests compare with. |

Don't edit or reformat Olimex's files. A test checks that they are as published.
