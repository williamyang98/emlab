# Antmicro signal integrity test board

A four-layer board with simple structures between SMA connectors, measured with a network analyser (VNA).

- **Made and measured by** Antmicro: [the board](https://github.com/antmicro/signal-integrity-test-board), and
  [gerber2ems](https://github.com/antmicro/gerber2ems), whose examples have the measurements
- **Converted from** gerber2ems at commit `61136c9299acc6f844f48b40b02c4dbb6ff01b14`, with `convert.py`
- **Licence** Apache License 2.0, in `LICENSE`. This folder is not under the MIT licence of the rest of this repository.

## Cases

| Folder | What it is | Measured | Good for | Not for |
| --- | --- | --- | --- | --- |
| `stub_short` | A 50 Ω microstrip, 0.185 mm wide, with an open branch of 8.35 mm | S11, 0.2 to 6 GHz | Branches: where the reflection is and how strong | Losses, and impedance to better than about 10 % |

Antmicro also measured a long stub, two meanders and a filter. They aren't converted yet.

```text
 SMA J9                                                             SMA J10
   |---- 4 mm ----+== 9.5 mm ==+========= 28.1 mm ==========+---- 4 mm ----|
              port 1           |                         port 2
                               |  1.99 mm
                                \  1.58 mm
                                 ------ 4.79 mm ------[R4, not fitted]  GND
```

The files hold the part between the two ports (`=`), as Antmicro cut it out for its own simulation. The whole board has
nothing else on the top layer near the trace.

## Files of a case

| File | What it is |
| --- | --- |
| `gerbers/*.gbr` | Antmicro's, unchanged. Silkscreen and position files are left out. |
| `gerbers/*.drl` | Antmicro's, moved to the zero of the Gerber files |
| `gerbers/*.gbrjob` | The stackup, written by `convert.py` |
| `measured.s1p` | S11 at port 1 as published, with the same digits. Not smoothed, and nothing is taken out of it. |
| `case.json` | The net to test, its layer, and where the ports are |

## Stackup

| Row | Value | Where it is from |
| --- | --- | --- |
| Copper, all four layers | 0.035 mm | Nominal, from the board file |
| FR4 between F.Cu and In1.Cu | 0.12 mm, εr 4.18, loss tangent 0.02 | Nominal, from the board file |
| FR4 between In1.Cu and In2.Cu | 1.2 mm, the same FR4 | Nominal, from the board file |
| FR4 between In2.Cu and B.Cu | 0.12 mm, the same FR4 | Nominal, from the board file |
| Solder mask | 0.01 mm | Nominal, from the board file |
| Solder mask, εr | 3.5 | **Assumed by us.** Antmicro doesn't give one. |

Nobody has published the measured thickness or εr of this board. Don't adjust a solver until it fits these numbers.

## What we know about the measurement

- **R4 isn't fitted**, so the branch is open at its end. The schematic says so ("DNP"), and the curve agrees.
- **Port 1 of the curve is close to that of the files.** The reflection from the branch comes back after 112 ps, and ours
  after 116 ps. So the delay of the connector was taken out. We found this from the curve; Antmicro doesn't say it.
- **There is a ripple** of about ±0.06 in S11 that repeats every 0.26 GHz. That is a reflection from 1.9 ns away, far
  beyond the board, so it is probably a cable. A moving average over 0.26 GHz removes most of it.

## What we don't know

- How the analyser was calibrated, and which one it was
- What was connected to the far end, J10. The curve looks like about 50 Ω, behind a cable.
- What the two connectors add. Only their delay seems to be gone. Their pads are 2.3 × 4.2 mm and are not in the files.
- How many boards were measured

## How our profile compares

| | Measured | 2.5D profile | 3D simulation |
| --- | --- | --- | --- |
| Quarter wave of the branch | about 5.1 GHz | 4.65 GHz | 4.65 and 4.67 GHz, with two cell sizes |
| Highest reflection, without the ripple | 0.86 at 5.1 GHz | 1.00 at 4.65 GHz | 1.00 at 4.7 GHz |
| Difference of the size of S11, 0.3 to 6 GHz | | 0.12 (RMS) | |

- **Profile and 3D agree**, so the 10 % in frequency is not from the profile. It is as if the branch was 0.8 mm shorter on
  the real board. εr alone would have to be about 20 % lower, and the long stub of the same board doesn't fit that: its
  resonance is where the formula has it, to about 2 %. The connectors are our best guess, but nothing here proves it.
- **The reflection is weaker** because the real board has losses, and the profile has none.
- The measured frequencies are from fitting a simple branch to the curve. The fit is rough, so take them as ±5 %.
