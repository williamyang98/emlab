# A trace over a meshed plane, in CST

One microstrip over a hatched plane at 45°, at two places, simulated by others with a 3D solver for the whole field. That
solver shares no code or method with ours, but these are **not measurements**.

- **Source:** Z. Sun, J. Liu, X. Xiong, D. Kim, D. Beetner and V. Khilkevich, "Characterization of a Microstrip Line
  Referenced to a Meshed Return Plane Using 2-D Analysis", IEEE Transactions on Signal and Power Integrity, vol. 3, 2024,
  pp. 13 onwards, [doi 10.1109/TSIPI.2023.3339445](https://doi.org/10.1109/TSIPI.2023.3339445)
- **Solved by them with** CST Studio Suite, in the frequency domain
- **Licence:** the paper belongs to the IEEE. So there is no figure or text of it here, only its dimensions and numbers
  that we read off two figures.

## The line

```text
 |← 1.72 mm →|←————————— 47.8 mm, 26 periods —————————→|← 1.72 mm →|
 port 1      |                                          |      port 2
 ============================ trace ================================
 ██ solid ███ ◇ ◇ ◇ ◇ ◇ ◇ ◇ ◇ hatched ◇ ◇ ◇ ◇ ◇ ◇ ◇ ◇ ███ solid ██
```

| | Value | Known from |
| --- | --- | --- |
| Trace | 0.25 mm wide | The paper |
| Between trace and plane | 0.08 mm of air | The paper |
| Copper, trace and plane | 0.03 mm thick | The paper |
| Bars | 0.3 mm | The paper |
| Openings | 1 mm | The paper, which calls it the pitch. Its period of 1.84 mm along the trace is only right for openings of 1 mm between bars of 0.3 mm. |
| Length | 51.24 mm, with 1.72 mm of solid plane at each end | The paper |
| Ports | 50 Ω | The paper |
| Copper | 5.8·10⁷ S/m and smooth | **Assumed by us.** The paper doesn't say. |

`centred` has the trace above the middle of the openings, so also above where bars cross. `shifted` has it 0.35 mm further.

## The numbers

- **`s21_db`** is the size of S21 in dB at a frequency in GHz: the markers for CST in the figure that `figure` names. They
  were found in the picture by their shape. A pixel is about 0.006 dB. Those that another curve hides are left out.
- **`fitted`** is the hatched part of the line that explains them best, by `fit.py`: impedance, effective permittivity and
  loss of the copper at `loss_ghz`. It leaves 0.01 to 0.02 dB. The solid ends are from our own 2D solver. With an impedance
  of 5 % more or less there, the impedance of the hatched part changes by 0.1 Ω, the permittivity by up to 0.014, and the
  loss by up to 0.07 dB/m.

## What we don't know

- How fine their mesh was, and by how much its result still changed
- What the steps between solid and hatched plane add. The fit has none.

## Good for

The impedance, delay and copper loss that 2D gives for a single trace at 45°, with thick copper on a thin gap. Not for
dielectrics, pairs or guards, as there are none.
