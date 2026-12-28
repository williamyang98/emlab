# Okayama University's flexible board

The impedance of a differential pair over a hatched plane, **measured** on a flexible board at three places.

- **Source:** Chenyu Wang, "A Study on Signal Integrity Improvement and Common-Mode Noise Suppression of Differential
  Transmission Lines for High-Speed PCB Layout", doctoral thesis, Okayama University, March 2020, section 3.4, Figures 3.8
  and 3.13 and Table 3.2,
  [full text](https://ousar.lib.okayama-u.ac.jp/files/public/5/58507/20200602161744371082/K0006191_fulltext.pdf)
- **Licence:** the thesis has all rights reserved. So there is no figure, text or curve of it here, only its dimensions and
  three numbers that we read off Figure 3.13.

## What was measured

Straight pairs of 9.6 mm, with a network analyser (Keysight E5071C) and probes on both ends, from 0.1 to 20 GHz. The thesis
gets the differential impedance as √(B/C) of the ABCD matrix of the whole pair. The figure has the largest and the
smallest over seven places on the hatch, for seven angles.

```text
 45°, over a crossing        0°, over the openings       0°, over a bar

   ╲ ║ ║ ╱                    █   ║ ║   █                   ║ █ ║
    ╲║ ║╱                     ███████████                 ███████████
     ║╳║                      █   ║ ║   █                   ║ █ ║
    ╱║ ║╲                     █   ║ ║   █                   ║ █ ║
```

`hatched_pair/case.json` has the three where the pair is centred on the hatch, which are the ones that our 2D solver
can do. `shift_mm` is from the middle of a bar, or of a crossing.

| | Impedance | In the figure |
| --- | ---: | --- |
| 0°, over the openings | 97.4 Ω | Largest at 0° |
| 0°, over a bar | 87.2 Ω | Smallest at 0° |
| 45°, over a crossing | 88.4 Ω | Smallest at 45° |

We can read the figure to about 0.3 Ω.

## The board

From the top. The hatched plane is the only one.

| Layer | Value | Known from |
| --- | --- | --- |
| Polyimide | 12.5 µm, εr 3.4, loss tangent 0.007 | Nominal, Table 3.2 |
| Adhesive | 25 µm, εr 3.3, loss tangent 0.025 | Nominal, Table 3.2 |
| Copper of the pair | 15 µm | Nominal, Table 3.2 |
| Polyimide | 25 µm, εr 3.2, loss tangent 0.005 | Nominal, Table 3.2 |
| Copper of the hatched plane | 15 µm | Nominal, Table 3.2 |
| Adhesive | 25 µm, εr 3.3, loss tangent 0.025 | Nominal, Table 3.2 |
| Polyimide | 12.5 µm, εr 3.4, loss tangent 0.007 | Nominal, Table 3.2 |
| Traces | 0.07 mm wide, 0.1 mm apart | Nominal, Figure 3.8 |
| Bars and openings | 0.105 mm and 0.395 mm | Nominal, Figure 3.8 |
| Sides of the copper | Upright | **Assumed by us** |
| Adhesive above the traces | As thick there as beside them | **Assumed by us** |

## What we don't know

- **What the etching left.** Nobody has published a cut through this board. On 25 µm of polyimide, traces that are
  10 µm wider have 3 to 5 Ω less.
- What the pads for the probes add, and if they were taken out. On 9.6 mm of line they can matter.
- How many boards were measured

## Good for

**What the place of the pair changes**, as it is the same board each time, so most of what we don't know cancels. The
impedance itself is only good to 10 or 20 %. Don't adjust a solver until it fits these numbers.
