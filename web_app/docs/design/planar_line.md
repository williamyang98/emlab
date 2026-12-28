# Hatched Planes in 2D

How the 2D results of a line get a hatched plane. A cut through such a line has a bar in one place and an opening in the
next, so no cut shows what the line is like. `engine/planar_line` looks at the planes from above instead.

## In short

1. **2D solves the line with solid planes**, with its thick copper, slanted sides and solder mask, as always.
2. **A planar solver solves one period of the hatch twice**: with the openings, and with solid planes. All copper is flat
   there, and everything is cut into the same pixels.
3. **What the openings change is applied to the 2D result**: one factor for the capacitance and one for the inductance
   of each mode.

Only a ratio is taken from the planar solver. What it leaves out, such as the thickness of the copper, is nearly the same in
both of its solves and drops out. It takes 5 to 50 ms, so a search for a size and the curves work for hatched lines too.

## Why one period without a frequency is enough

- **The hatch repeats along the line**, and so do the charge and the current.
- **It is much finer than the wave.** Within a period, all of the line is at nearly the same moment of the wave, so the
  charge can be solved as if it stood still, and the current as if it were steady. This stops being true at about an
  eighth of a wavelength per period, where [3D also stops](./line_page#hatched-planes-in-3d). Above that, the line has no
  single impedance.

A general planar solver (method of moments) also has the frequency, radiation, and vias as currents that go up. A straight
line needs none of these, and without them it is small and fast.

## What is solved

**The layers are known, only the copper isn't.** In flat layers without copper, a wave-shaped pattern of charge on one sheet
gives the same pattern of voltage on every other. How strong it is only depends on the wavelength of the pattern, and is
worked out from layer to layer (`layers.rs`). An FFT turns the pixels into such patterns and back. So the
dielectrics and the air need no cells, at any thickness.

| | Charge, for the capacitance | Current, for the inductance |
| --- | --- | --- |
| **Unknown** | The charge of each pixel with copper | The current around each pixel, as the height of a hill that it flows around |
| **In an opening** | No charge | The hill is flat: no current, but some may flow around the whole opening |
| **On copper** | The voltage is that of the trace or of ground | No field goes through |
| **Layers** | With their εr | As if all were air |

Both are the same kind of problem, so they share their code (`solve.rs`): conjugate gradients, with 10 to 30 steps.

- **A solid plane has no unknowns.** It ends the layers, and what is behind it doesn't matter. What is behind a hatched one
  does, so the whole board is there.
- **Up to three sheets have some**: the traces, and a hatched plane on either side.
- **Guards and planes share the return current** in the way that takes the least energy. The guards are at ground
  everywhere, as in all of 2D.
- **A pair is solved for each of its modes.** The even mode changes more than the odd one, whose return current is mostly in
  the other trace.
- **Pixels that are only partly copper count partly.** Otherwise the impedance would jump when an edge gets to the next
  pixel, and a search for a size would stop there. The constants are at the top of `solve.rs`.

## What it doesn't have

- **The loss of the copper.** The current crowds at the edges of the bars, more than a sheet without thickness can tell. The
  loss of the dielectrics is there.
- **Fields to look at.** The 2D Workbench shows those with solid planes, and says so.
- **The sides of thick bars.** With copper of 35 µm, the change from the hatch comes out up to 1.6 % too large.

How far it is from 3D and from a solve of the whole volume is in [Lines and Pairs](../validation/lines#hatched-planes).

## In the code

| File | What it has |
| --- | --- |
| `engine/planar_line/src/line.rs` | `PlanarLine`, its checks, and `HatchEffect`: what comes out |
| `engine/planar_line/src/layers.rs` | What flat layers do to a pattern of each wavelength |
| `engine/planar_line/src/pixels.rs` | How many pixels, and what is copper |
| `engine/planar_line/src/solve.rs` | The charge and the current |
| `engine/transmission_line_2d/src/hatched.rs` | Makes the `PlanarLine` of a design, and applies the effect |

It runs [as a job](./web_workers) of its own beside those of the fields, so it doesn't hold up the page.
