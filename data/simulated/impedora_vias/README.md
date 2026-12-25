# Impedora's vias

Twelve vias, simulated by someone else with a 3D finite-element solver. That solver shares no code or method with ours, but
these are **not measurements**.

- **Simulated by** [Impedora](https://impedora.com), with [Palace](https://github.com/awslabs/palace) 0.19
- **Converted from** [impedora/validation](https://github.com/impedora/validation) at commit
  `30e23c5e58441ec6ac533a0107921cb37255cf0c`, with `convert.py`
- **Licence** CC BY 4.0, in `LICENSE`. Credit: "Impedora validation data, impedora.com". This folder is not under the MIT
  licence of the rest of this repository.

## What we changed

Impedora solved **half** of a via each time: from the end of a trace to a coaxial port in the hole of a ground plane. Our
solvers need a trace at both ends. So `convert.py`

1. takes the port and the trace out of each half, using Impedora's runs of the same trace without a via,
2. joins two halves with the same drill and hole where their coaxial ports are.

```text
 port ==== trace ====+           1st half: ms1
 ------------ plane  |  plane --
                     |
 ------------ plane  o  plane --  joined here: two planes of 0.035 mm become one of 0.07 mm
                     |
 ------------ plane  |  plane --
                     +==== trace ==== port     2nd half: ms1, upside down
```

The curves go from the middle of the barrel on one layer to the middle of the barrel on the other, with no trace. So a
trace has to be added up to the middle of the via, not up to the edge of its pad.

Impedora never simulated a whole via like these. That joining works is our conclusion: our 3D solver gets closer to the
joined curves with finer cells (see `web_app/docs/validation/vias.md`).

## Cases

The names are those of Impedora's two halves.

| Name | From the top layer to | Drill, pad, hole (mm) |
| --- | --- | --- |
| `ms1_ms1` | The bottom layer | 0.25, 0.5, 0.7 |
| `ms1a_ms1a`, `ms1b_ms1b` | The same, with smaller and larger holes in the planes | 0.25, 0.5, 0.5 and 1.0 |
| `ms2_ms2` | The bottom layer of a thinner board | 0.2, 0.45, 0.6 |
| `ms2a_ms2a`, `ms2b_ms2b` | The same, with smaller and larger holes in the planes | 0.2, 0.45, 0.45 and 0.85 |
| `ms1_bl1`, `ms2_bl2`, `ms2_bl5` | An inner layer, where the barrel ends | As `ms1` or `ms2` |
| `ms1_th1`, `ms2_th2` | An inner layer. The barrel goes on to the bottom as a stub. | As `ms1` or `ms2` |
| `md1_md1` | The bottom layer, as a pair 0.8 mm apart | 0.25, 0.5, 0.6 |

The single vias have four return vias, 0.8 or 1.0 mm away. The pair has two.

## Files

| File | What it is |
| --- | --- |
| `cases.json` | The layers from the top, all sizes in mm, and how uncertain each curve is |
| `*.s2p` | S-parameters at 1 to 30 GHz with 50 Ω ports. For the pair: Sdd with 100 Ω ports |

## How it was simulated

- Copper and dielectrics have **no losses**. Traces and pads have no thickness, planes have 0.035 mm.
- εr is 4.2 everywhere, above the top layer is air.
- The planes end 2.5 to 3 mm from the via, in an absorbing boundary.
- Vias are solid copper cylinders. Three more ground vias stand round the port of each inner trace.

## How uncertain it is

`uncertainty` in `cases.json` is the most that S11, S21 or S22 could be off, up to that frequency. It adds up

- the difference between Impedora's two finest meshes,
- how well the port and the trace could be taken out,
- **S22 of each half, which Impedora doesn't have.** It follows from S11 and S21 if nothing is lost. What is radiated is the
  error.

It is 0.005 to 0.011 up to 10 GHz and 0.012 to 0.05 up to 20 GHz. At 30 GHz it is up to 0.26, so don't test there. What
joining itself adds isn't included.

## Good for, and not for

- **Good for** the inductance and capacitance of a via, its delay, and where a stub notches S21
- **Not for** losses, or vias with two return vias or fewer
- Impedora also has halves that aren't used here: backdrilled vias (a hole filled with dielectric, ours is filled with air),
  vias with low-loss dielectric (no half with a microstrip fits them), and vias with coaxial ports on both sides.

The project is young, and nobody else has checked its results as far as we know.
