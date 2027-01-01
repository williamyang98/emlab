# Lines and pairs

A straight line is the best tested structure: there are formulas for it, and both the 2D and the 3D solver can do it. None has been compared with a measurement.

## Impedance

| Structure | Solver | Formula | Difference | Limit |
| --- | --- | --- | --- | --- |
| Microstrip | 2D | Hammerstad-Jensen | 1.9 % | 6 % |
| Microstrip, thick copper, 33 to 82 Ω | 3D | Hammerstad-Jensen | −2.5 to −7.7 % | 8 % |
| Microstrip, copper without thickness, 50 and 85 Ω | 3D | Hammerstad-Jensen | −0.5 and −1.5 % | 6 % |
| Stripline, copper of 35 µm, normal cells | 2D | Wheeler and Cohn | −0.4 % | 0.5 % |
| Stripline, copper of 18 to 200 µm, traces of 0.08 to 1.6 mm, fine cells | 2D | Wheeler and Cohn | −0.02 to −0.16 % | 0.2 % |
| Stripline, copper without thickness | 3D | Cohn | −2.0 % | 2.5 % |
| Microstrip pair, 100 Ω | 2D | Kirschning-Jansen | −0.5 % | 7 % |
| Microstrip pair, 85 to 130 Ω | 3D | Kirschning-Jansen | −2.0 to −2.3 % | 8 % |
| Stripline pair, copper of 35 µm | 2D | Cohn | −2.6 % | 3 % |
| Stripline pair, copper without thickness | 3D | Cohn | −3.8 % | 4.5 % |

Pairs have their differential impedance here. The tests also check the common mode and the coupling.

**Finer cells help.** With cells of 0.4, 0.2 and 0.1 mm, a 3D line is off by −2.1 %, −0.3 % and +0.6 %. The formula itself is only good to about 1 %. For the striplines it is exact, as their copper has no thickness, so all of the difference is from the cells and the ports:

| Cells | Stripline | Pair, differential | Pair, common |
| ---: | ---: | ---: | ---: |
| 0.15 mm, as in the tests | −2.0 % | −3.8 % | −1.9 % |
| 0.1 mm | −1.4 % | −2.3 % | −1.2 % |
| 0.05 mm | −0.9 % | −1.4 % | −0.9 % |

**For a pair of thick copper, the formula is only close.** It takes the thickness into account as if each trace were alone, without the sides that face each other. In 2D, the pair is 0.4 % off without thickness, and 2.6 % with 35 µm. Closer pairs are [off by more](../todo/validation#the-formula-for-stripline-pairs-of-thick-copper).

**For a single trace, we take the better of two.** The exact formula for thin copper, with a trace as much wider as Wheeler says that thick copper makes it, is for narrow traces. Cohn's formula for wide traces is better for very thick copper. Together they are within 0.35 % of a very fine 2D solve, for traces wider than a tenth of the space between the planes and copper of up to a fifth of it.

## The same line in 2D and 3D

No formula has etched sides, solder mask or coplanar copper of 35 µm. Our two solvers do, and they work in different ways. So each preset of the Transmission Line page also runs in 3D, except for the mirrored broadside ones, which 3D can't do. This is how far 3D is from 2D, with cells of 0.025 mm:

| Line | Impedance | Effective εr |
| --- | ---: | ---: |
| Microstrip | −0.6 % | +0.8 % |
| Microstrip pair, differential and common | −0.7 and −0.7 % | +1.0 and +0.8 % |
| Coplanar microstrip | −1.0 % | +1.4 % |
| Coplanar microstrip pair, differential and common | −1.5 and −0.9 % | +0.8 and +1.6 % |
| Stripline | −0.7 % | 0.0 % |
| Stripline pair, differential and common | −1.3 and −0.7 % | 0.0 and 0.0 % |
| Coplanar stripline | −0.7 % | 0.0 % |
| Coplanar stripline pair, differential and common | −1.4 and −0.9 % | 0.0 and 0.0 % |
| Broadside pair without ground, differential | −0.9 % | +0.9 % |
| Coplanar broadside pair without planes, differential and common | −1.8 and −0.3 % | −0.4 and +0.5 % |
| Broadside stripline pair, differential and common | −0.8 and −0.1 % | +0.1 and +0.3 % |
| Coplanar broadside stripline pair, differential and common | −0.9 and −0.9 % | 0.0 and −0.3 % |
| Flexible pair in polyimide, cells of 0.01 mm, differential and common | −1.3 and −1.1 % | +1.1 and +1.4 % |

The limit is 2 % for all of them. Three things matter for how close they are:

- **Sides.** Etched copper has the same slanted sides in both. In 3D they [cut through the cells](../derivations/3d_ec_fdtd#round-copper), with the bottom edges a third of a cell from a grid line. With these edges on grid lines, the microstrips read up to 1.2 % lower.
- **Cells.** With cells of 0.017 mm, all impedances of the microstrips get 0.2 to 0.8 % higher.
- **Frequency.** 2D is for low frequencies, and the impedance of a microstrip really rises with frequency. 3D takes the median over its band. The band of a board of 0.2 mm goes up to 89 GHz. The test uses a quarter of it. With half, the microstrips read up to 0.9 % higher, and their εr up to 0.4 % higher.

**Guards need their vias in 3D.** In 2D they are at ground all along the line. In 3D, guards without vias float, and a single coplanar microstrip reads 7 % too high. The presets have a via every 0.5 mm.

**Without planes, each broadside trace is measured from its own guard.** Between two vias, the guards of the two layers have slightly different voltages. With both traces measured from the lower guard, some of the differential mode looked like a common mode, and the εr of the common mode read 2.9 % too high.

## Hatched planes

There is no formula for them. But our two solvers work in very different ways: 3D cuts the openings into the plane, and 2D
[solves a period from above](../design/solver/planar_mom). Two papers have numbers from [others](#against-what-others-published).

**2D and 3D agree within 1 % for single traces.** This microstrip is 0.34 mm wide and 0.2 mm above its plane, with cells of
0.025 mm in 3D:

| Bars and gaps | 2D | To solid | 3D | 3D to 2D |
| --- | ---: | ---: | ---: | ---: |
| Solid | 50.2 Ω | | 49.9 Ω | −0.5 % |
| 0.1 and 0.2 mm, 45° | 52.7 Ω | +5 % | 53.2 Ω | +1.0 % |
| 0.1 and 0.3 mm, 45° | 55.0 Ω | +10 % | 55.2 Ω | +0.3 % |
| 0.2 and 0.6 mm, 45° | 60.3 Ω | +20 % | 60.0 Ω | −0.5 % |
| 0.2 and 0.6 mm, 0°, trace over a bar | 56.3 Ω | +12 % | 56.0 Ω | −0.6 % |
| 0.2 and 0.6 mm, 0°, trace over the openings | 63.4 Ω | +26 % | 63.2 Ω | −0.3 % |

- **The second and third hatch have the same share of copper**, 44 %, but not the same impedance.
- **The copper is 35 µm thick**, and what a hatch changes depends on that. The planar solver has flat sheets, and
  [corrects them for the thickness](../design/solver/planar_mom#the-thickness-of-the-copper).
- **More of 3D changes little.** For 0.2 and 0.6 mm, cells from 0.016 to 0.035 mm, more board and air around it, and ports
  further apart all change the result by less than 0.5 %.

**With thin copper, pairs, guards and striplines agree too.** What a hatch adds to the impedance is within 1.2 % of 3D for 11 of
15 lines and modes. The even mode of a microstrip pair is 2.6 % off, with and without guards, and a stripline with
both planes hatched 1.9 %. All of them are in [Hatched Planes in 2D](../design/solver/planar_mom#compared-with-3d), with the capacitance
and inductance apart. There 3D is the less certain one: between two planes, it reads up to 3 % higher if its ports measure from
the hatched one instead of the solid one.

**Tests check this for six lines.** They have bars of 0.2 mm and gaps of 0.6 mm, 0.2 mm of FR-4, copper of 5 µm without loss,
and cells of 0.04 mm in 3D, or 0.028 mm for the trace over the openings and the pair without vias. Each line is solved with solid planes too, over the same frequencies. This is what the hatch adds
to the impedance:

| Line | 2D | 3D | 3D to 2D | Limit |
| --- | ---: | ---: | ---: | ---: |
| Microstrip, 0°, over a bar | +12.5 % | +12.4 % | −0.1 % | 2 % |
| Microstrip, 0°, over the openings | +28.8 % | +29.9 % | +0.9 % | 2 % |
| Microstrip with a via fence, 45° | +8.5 % | +8.7 % | +0.2 % | 2 % |
| Microstrip pair, 45°, odd | +7.3 % | +7.4 % | +0.1 % | 3.5 % |
| Microstrip pair, 45°, even | +23.0 % | +26.4 % | +2.8 % | 3.5 % |
| Pair with a via fence, 45°, odd | +4.3 % | +4.8 % | +0.4 % | 3.5 % |
| Pair with a via fence, 45°, even | +15.7 % | +19.0 % | +2.9 % | 3.5 % |
| Stripline, both planes hatched, 45° | +20.8 % | +23.3 % | +2.1 % | 3 % |

- **The capacitance and the inductance have the same limits**, each on its own, so that two mistakes can't cancel.
- **Finer cells bring 3D closer to 2D.** With 0.04 mm, the hatch adds 31.1 % over the openings, and 27.1 % for the even mode of the
  pair. The inductance alone would be 2.4 and 3.7 % apart, which is over the limit.
- **The impedance itself may be 5.5 % lower or 3 % higher in 3D.** With these cells, 3D reads the odd mode of a pair 4 % low, and does so
  with solid planes too. Cells of 0.03 mm leave about 3 %.
- **Without its vias, the line with the fence reads 12 % higher in 3D**, as guards that float carry no current back. 2D always has
  them at ground, so only 3D can compare the two.

**The charge agrees with a third way to solve it.** Finite differences in the whole volume, without any FDTD or port, with cells
of 0.05 and 0.025 mm that line up with the copper and extrapolated from there. The capacitance over a hatch at 0°, as a part of
that over a solid plane:

| Line | Volume | Planar | Limit |
| --- | ---: | ---: | ---: |
| Single trace over a bar | 0.880 | within 0.2 % | 0.5 % |
| Pair over a bar, odd and even | 0.888 and 0.830 | within 0.2 % | 0.5 % |
| Pair over the openings, odd and even | 0.940 and 0.803 | within 0.2 % | 0.5 % |

**With thick copper, 2D is within 2 % of the volume.** Here it also has the real thickness of the traces and the bars, and both
fields. The cells were made finer until about 0.3 % is left. This is what a hatch at 0° adds to the impedance:

| Line | Volume | Flat copper | 2D | 2D to volume | Limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 35 µm on 0.2 mm, bars of 0.2 and gaps of 0.6 mm, over a bar | +11.7 % | +12.8 % | +11.8 % | +0.1 % | 2.1 % |
| The same, over the openings | +26.3 % | +29.5 % | +26.9 % | +0.5 % | 2.1 % |
| 35 µm on 0.2 mm, bars of 0.1 and gaps of 0.2 mm, over a bar | +4.9 % | +6.1 % | +5.1 % | +0.1 % | 2.1 % |
| 35 µm on 0.2 mm, bars of 0.05 and gaps of 0.15 mm, over a bar | +4.8 % | +6.1 % | +5.0 % | +0.2 % | 2.1 % |
| [Flexible pair](#against-what-others-published), 15 µm on 25 µm, over bars | +37.5 % | +42.9 % | +37.9 % | +0.3 % | 2.1 % |
| The same, over the openings | +52.2 % | +58.2 % | +55.3 % | +2.0 % | 2.1 % |

"Flat copper" is the planar solver without its [correction](../design/solver/planar_mom#the-thickness-of-the-copper). The capacitance and
the inductance have limits of their own, from 0.5 to 3 %. The last line is the worst that we know: a first correction isn't quite
enough for thick traces that are close to each other.

**The current over a solid plane has to fit the charge** in air, as waves go at the speed of light there. It does, to within
0.4 %.

**The loss of the copper is up to 7 % too high.** The reference is again the whole volume in finite differences, now for the
magnetic field and with bars of real thickness. All copper is made 2 % of its thickness thinner and thicker there, and the
change of the inductance gives the loss. This is by how much a hatch at 0° raises the resistance of a microstrip of
0.34 mm on 0.2 mm, trace and plane together:

| Bars and gaps, copper | Volume | Planar | Difference of the total | Limit |
| --- | ---: | ---: | ---: | ---: |
| 0.2 and 0.6 mm, over a bar, 35 µm | +17.4 % | +20.3 % | +2.4 % | −1 to +7 % |
| 0.2 and 0.6 mm, over the openings, 35 µm | +22.9 % | +29.5 % | +5.4 % | −1 to +7 % |
| 0.2 and 0.6 mm, over a bar, 18 µm | +18.8 % | +22.1 % | +2.7 % | −1 to +7 % |
| 0.2 and 0.6 mm, over the openings, 18 µm | +26.5 % | +33.1 % | +5.2 % | −1 to +7 % |
| 0.1 and 0.3 mm, over a bar, 35 µm | +19.3 % | +27.3 % | +6.7 % | −1 to +7 % |
| 0.1 and 0.3 mm, over the openings, 18 µm | +26.6 % | +33.1 % | +5.2 % | −1 to +7 % |
| 0.3 and 0.3 mm, over a bar, 35 µm | +6.5 % | +7.9 % | +1.3 % | −1 to +7 % |
| 0.3 and 0.3 mm, over the openings, 35 µm | +10.8 % | +14.5 % | +3.4 % | −1 to +7 % |

- **The volume itself is good to about 1 %.** Cells of half the size move its values by less than that, which we tried for the first two rows.
- **Narrower bars are worse.** With bars of 0.05 mm, gaps of 0.15 mm and copper of 35 µm, the total is 12 % too high.
- **The sides of the bars explain it.** They carry some of the current, which the loss doesn't know. We leave it at that, as the
  roughness of copper is known less well.
- **For hatches at 45°, 3D is the reference.** With bars of 0.2 mm and gaps of 0.6 mm under the same microstrip, copper of
  18 µm and cells of 0.04 mm, the squares per metre of 3D are 13 % below those of 2D, with limits of −15 and +10 %. With
  cells of 0.028 mm that is only 6 %. Over solid copper, 3D is 1 and 2 % above 2D there.

**In 3D, it doesn't matter which plane is hatched.** A stripline in the middle between two planes is the same line with either
one hatched. But our ports measure from the lower one, so any mistake at the ports would make the two differ. With bars of
0.2 mm and gaps of 0.6 mm at 45°:

| | Ours | Compared with | Difference | Limit |
| --- | ---: | ---: | ---: | ---: |
| Lower plane hatched, to upper plane hatched | 52.2 Ω | 51.6 Ω | +1.2 % | 2 % |
| Effective εr, to that of the board | 4.47 | 4.40 | +1.6 % | 2 % |
| Lower plane hatched, to 2D | 52.2 Ω | 52.1 Ω | +0.2 % | 2 % |
| The microstrip above, without solder mask and with copper of 18 µm, to 2D | 62.6 Ω | 62.6 Ω | 0.0 % | −3 to +2 % |

### Against what others published

Both are only solved in 2D, so they need no GPU and run in CI. Their numbers are quoted from papers, mostly read off figures.
The READMEs beside them say how well they can be read, and what isn't known.
Lines that we solve ourselves with someone else's solver are [still to do](../todo/validation#hatched-planes-in-a-solver-that-isn-t-ours).

**A single trace, in CST.** Someone else's 3D solver, on 51 mm of line: a trace of 0.25 mm, 0.08 mm of air, copper of 30 µm,
bars of 0.3 mm and openings of 1 mm at 45°. The trace is above the middle of the openings, or 0.35 mm beside it:

| | Ours, middle | CST | Difference | Ours, beside | CST | Difference | Limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Impedance | 104.7 Ω | 104.4 Ω | +0.3 % | 90.2 Ω | 90.0 Ω | +0.2 % | 1.5 % |
| Delay, to that in air | 1.160 | 1.153 | +0.6 % | 1.136 | 1.134 | +0.2 % | 1.5 % |
| Loss of the copper at 8 GHz | 4.24 dB/m | 4.35 dB/m | −2.6 % | 5.71 dB/m | 5.95 dB/m | −4.0 % | 8 % |
| Size of S21 up to 10 GHz, largest difference | | | 0.12 dB | | | 0.04 dB | 0.2 dB |

- **The first three aren't in the paper.** We fitted a line to its S21. The last row is compared with S21 itself.
- **The copper is more than a third as thick as the gap below it.** Without the correction for its thickness, our impedance is
  about 2 % too high.
- **The paper doesn't say how well its copper conducts.** We took the usual 5.8·10⁷ S/m.

**A pair on a flexible board, measured.** Traces of 0.07 mm, 0.1 mm apart, on 25 µm of polyimide, with copper of 15 µm, bars
of 0.105 mm and openings of 0.395 mm. The pair is at three places of the hatch:

| | 2D | Measured | Difference | Limit |
| --- | ---: | ---: | ---: | ---: |
| 0°, over a bar | 95.4 Ω | 87.2 Ω | +9.4 % | −5 to +15 % |
| 0°, over the openings | 107.5 Ω | 97.4 Ω | +10.3 % | −5 to +15 % |
| 45°, over a crossing | 95.6 Ω | 88.4 Ω | +8.1 % | −5 to +15 % |
| Over the openings, to over a bar | +12.6 % | +11.7 % | +0.8 % | 3 % |
| Over a crossing, to over a bar | +0.1 % | +1.4 % | −1.2 % | 3 % |

**What the place changes says more than the impedance itself**, as the dimensions are only nominal. Traces that are 10 µm
wider than drawn already have 3 to 5 Ω less.

**3D is as far above the measurement.** We solved the same pair once with it, with cells of 0.0125 mm. No test repeats that:

| | Measured | 3D | 2D | 2D to 3D |
| --- | ---: | ---: | ---: | ---: |
| 0°, over a bar | 87.2 Ω | 93.9 Ω | 95.4 Ω | +1.6 % |
| 0°, over the openings | 97.4 Ω | 104.3 Ω | 107.5 Ω | +3.0 % |
| 45°, over a crossing | 88.4 Ω | 95.8 Ω | 95.6 Ω | −0.2 % |

- **3D isn't exact here either.** There are two cells across the polyimide. With cells of 0.0093 mm, over the openings, it has
  105.7 Ω, and 2D is 1.7 % above that. The volume above has about the same, so most of what is left is ours.
- **Both have the order of the three places right.** 3D is 7 to 8 % above the measurement at each of them, and 2D 8 to 10 %. That
  can be the etching or the pads for the probes. We don't know which.

## Coaxial cable

In 3D, with PTFE. All of them have an exact formula, so all of the difference is ours. The square one follows the cells. The round one, and a square one that is turned by 45°, [cut through them](../derivations/3d_ec_fdtd#round-copper).

| Cells across the inner conductor | Round, 51.83 Ω | Limit | Square, 25.40 Ω | Limit | Turned square, 32.70 Ω | Limit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | +1.2 % | 1.4 % | −2.2 % | 3 % | −0.9 % | 1.5 % |
| 16 | +0.7 % | 0.88 % | −0.8 % | 1.5 % | −0.4 % | 0.75 % |
| 32 | +0.4 % | 0.56 % | −0.3 % | 0.75 % | | |

The turned one has more space between its conductors, 0.7 instead of 0.5 mm, so that there is room for the upright loop that measures the current.

**The round cable is a bit too slow.** Its effective εr is 2.0, 1.2 and 0.8 % too high with 8, 16 and 32 cells, with limits of 2.3, 1.45 and 0.91 %. Cells that the copper leaves only a small corner of would need a shorter time step. We give them some inductance instead, and that is also why the impedance is too high. The εr of the square cable is that of PTFE to within 0.02 %, and of the turned one to within 0.1 %, with a limit of 0.2 %.

Before cells could be cut, round copper was made of steps, and the impedance was 7.1, 4.2 and 2.0 % too low.

### With loss

The round cable with 8 cells, filled with FR-4 instead: εr 4.4 with a loss tangent of 0.02. This is the loss over 5 mm:

| Frequency | Exact | Ours | Difference | Limit |
| ---: | ---: | ---: | ---: | ---: |
| 5 GHz | 0.0891 dB | 0.0901 dB | +1.1 % | 2 % |
| 10 GHz | 0.1909 dB | 0.1930 dB | +1.1 % | 2 % |
| 20 GHz | 0.4235 dB | 0.4285 dB | +1.2 % | 2 % |

**It loses more for the same reason that it is too slow**: a wave with an εr that is 2 % too high makes 1 % more periods on the way. Finer cells bring both closer.

**With loss in the metal**, and PTFE between. The metal conducts 40 times worse than copper, like steel, so that 5 mm of it lose
enough to measure. This is with 8 cells:

| Frequency | Round, exact | Ours | Square, exact | Ours | Turned square, exact | Ours |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 GHz | 0.0203 dB | −1.5 % | 0.0462 dB | +1.5 % | 0.0344 dB | +5.2 % |
| 10 GHz | 0.0287 dB | −2.8 % | 0.0655 dB | +0.2 % | 0.0488 dB | +3.9 % |
| 20 GHz | 0.0407 dB | −2.2 % | 0.0927 dB | +1.1 % | 0.0691 dB | +5.1 % |

- **The limit is 6 %.** With 16 cells, all three were within 1 % at 20 GHz.
- **How the solver treats [slanted surfaces and corners](../derivations/3d_ec_fdtd#copper-loss) was partly fitted**, and one of
  its numbers to the round and the turned cable here. So these two are less of a test than the square one and the lines
  [below](#loss).

The [2.5D via solver](../design/solver/via_25d) takes the loss of its traces from their cross-section in 2D:

| Line, with FR-4 as above | Compared with | Ours | Difference | Limit |
| --- | --- | ---: | ---: | ---: |
| Trace between two planes, at 1, 10 and 40 GHz | Exact | – | below 0.1 % | 0.1 % |
| Microstrip, 0.35 mm wide: loss tangent of the line as a whole | 0.0178, from the usual formula | 0.0175 | −1.3 % | 3 % |

The same solver takes the [loss of the copper](../design/solver/via_25d#loss-in-the-copper) from the field, as a number of squares per metre. Times the resistance of a square, it is that of the line:

| Line, with copper of 35 µm | Compared with | Ours | Difference | Limit |
| --- | --- | ---: | ---: | ---: |
| Square cable, 5 cells across the gap | 789.6, exact | 776.6 | −1.6 % | 2 % |
| The same with 20 cells | 789.6, exact | 787.3 | −0.3 % | 0.4 % |
| Microstrip, 0.35 mm wide | 2650, from Hammerstad-Jensen | 2645 | −0.2 % | 5 % |
| Stripline, 0.35 mm wide, off-centre | 2485, from Cohn | 2390 | −3.8 % | 8 % |

The formulas have no loss of their own. These numbers are how much their impedance changes when all copper recedes.

## Loss

In dB/m. Both solvers have that of the dielectrics and that of the copper. What a hatched plane adds to the latter is [above](#hatched-planes).

**From the dielectrics.** A line with a single dielectric all around loses $\pi f \sqrt{\varepsilon_r} \tan\delta / c$, whatever its shape. At 10 GHz, a stripline and a stripline pair in FR-4 agree with it to within 0.1 %, which is also the limit. At other frequencies the [material itself](../derivations/3d_ec_fdtd) is the limit: from 1 to 40 GHz its loss tangent is within 12 % of the given one.

**The dielectrics in 3D agree with 2D.** This is the loss tangent of the whole line, by how much 3D is higher. It is the median over the frequencies of the run, with the usual cells:

| Line | 3D to 2D |
| --- | ---: |
| Microstrip | +4.9 % |
| Microstrip pair | +3.2 % |
| Coplanar microstrip, and the pair | +3.0 %, +2.3 % |
| Broadside microstrip pair, and with guards | +2.4 %, +2.8 % |
| Flexible pair | +2.1 % |
| Striplines, all six | −1.2 to +0.3 % |
| Stripline over a hatched plane, bars of 0.15 mm and gaps of 0.3 mm | +0.2 % |
| Microstrip over the same | +0.7 % |

- **Striplines are the test of the solver**, as all of their field is in the board: their loss tangent has to be that of the FR-4.
- **Open lines lose more in 3D at high frequencies.** More of the field of a microstrip goes into the board there, so its effective εr and its loss rise. 2D is for low frequencies. With 3 mm between the ports and twice the usual way to them, 3D is 0 to 1 % higher at 5 to 10 GHz, and 12 % at 60 GHz.
- **At a single frequency it is less exact**: up to 15 % from 2D for open lines, and 7 to 9 % for most striplines, but 24 % at the lowest frequency of one. There, a wave hardly fades over the short distance between the ports.

**The copper in 3D is a few percent lower than in 2D.** These are the squares of the surface that follow each other in a metre. Times the resistance of a square, that is the resistance of the line:

| Line, with 70° sides | 2D | 3D | 3D to 2D |
| --- | ---: | ---: | ---: |
| Microstrip | 2909 | 2737 | −5.9 % |
| Microstrip pair | 7100 | 6572 | −7.4 % |
| Stripline | 2570 | 2494 | −3.0 % |
| Flexible pair | 20962 | 19563 | −6.7 % |
| Limit | | | −8 to +5 % |

- **The cells are the reason.** The current is crowded at the edges of a trace, in far less than a cell. 3D [makes up for that](../derivations/3d_ec_fdtd#copper-loss) with a formula that is good to a few percent.
- **It hardly matters for a line on FR-4**, whose dielectric loses 3 to 6 times as much at 10 GHz as smooth copper does.

**From the copper in 2D**, for the slanted sides that etched traces have. There is no formula for them. Instead, the line is solved again with copper that is really 0.5 µm thinner and thicker, on very fine cells, and its inductance compared. This is how far the squares per metre are off, for copper of 35 µm:

| Traces, width at the bottom and top | Squares per metre | Cells of 8 µm | Cells of 4 µm |
| --- | ---: | ---: | ---: |
| 200 and 200 µm | 4545 | −0.2 % | −0.1 % |
| 200 and 175 µm | 4932 | −0.2 % | −0.1 % |
| 200 and 130 µm | 6042 | −0.2 % | −0.1 % |
| Broadside pair, 200 and 175 µm | 7032 | −0.2 % | −0.1 % |
| The same, 60 µm apart sideways | 7152 | −0.3 % | −0.1 % |
| Broadside pair, 200 and 200 µm, 200 µm apart sideways | 7217 | −0.4 % | −0.3 % |
| Limit | | 0.8 % | 0.5 % |

**The usual cells are fine enough.** With cells half as big, the loss of every preset changes by less than 0.3 %. The limits are 1 % for the dielectrics and 3 % for the copper. At 10 GHz the presets on FR-4 lose 27 to 38 dB/m in it, and 6 to 12 dB/m in smooth copper. The flexible pair loses 4 dB/m in its polyimide, and 24 dB/m in its narrow traces.

## Exact cross-sections in 2D

These have an exact formula too, except for the coplanar line, whose formula is only close. So the difference is ours.

| Structure | Formula | Impedance | Limit | Effective εr | Limit |
| --- | --- | ---: | ---: | ---: | ---: |
| Round wire over a plane, 106 Ω | Exact | −0.02 % | 0.05 % | 0.00 % | 0.001 % |
| Two round wires, 211 Ω | Exact | −0.02 % | 0.05 % | 0.00 % | 0.001 % |
| Coaxial cable, off-centre, 41 Ω | Exact | +0.01 % | 0.05 % | 0.00 % | 0.001 % |
| Coaxial cable with two dielectrics, 59 Ω | Exact | −0.4 % | 0.6 % | +0.9 % | 1.2 % |
| Stripline without thickness, 51 Ω | Cohn | −0.2 % | 0.3 % | 0.00 % | 0.001 % |
| Stripline pair without thickness, 93 Ω | Cohn | −0.4 % | 0.5 % | 0.00 % | 0.001 % |
| The same pair, common mode, 34 Ω | Cohn | −0.2 % | 0.5 % | 0.00 % | 0.001 % |
| Coplanar line without thickness, over a plane, 48 Ω | Wadell | −0.3 % | 0.5 % | −0.1 % | 0.3 % |

**Air has to reach 20 heights around a wire** for its impedance to be within 0.2 %. With 10 heights it is 0.8 % too high, and with 5 heights 3 %. **Cells should grow slowly away from the copper.** They grow by 1.1 times here. With the usual 1.3 times, the wires are off by 0.4 %, and the pair by 0.7 %.

## Effective εr

This is what sets how fast a signal is. In 3D, from the phase between two ports.

| Structure | Formula | Difference | Limit |
| --- | --- | --- | --- |
| Microstrip in air | Exactly 1 | 0.9 % | 2 % |
| Microstrip on a board, 33 to 82 Ω | Hammerstad-Jensen | 2.6 to 3.7 % | 5 % |
| Microstrip pair, 85 to 130 Ω | Kirschning-Jansen | 0.1 to 1.8 % | 4 % |
| Stripline | Exactly that of the board | 0.2 % | 0.5 % |

Part of what is left is real: εr rises with frequency, and the formulas are for low ones. Our 2D solver, which is also for low ones, is 0.8 to 1.1 % above the formula for the same lines.

**The first port has to be far from the launch**, 12 times the height of the trace above its plane. The launch also excites fields that aren't part of the signal. At 4 heights they made εr 5 % too high in air. The highest frequency also comes from the height, and not from the cells. So finer cells measure the same thing, only better.

## Reflection and transmission

In 3D. The reflection is 1 if everything comes back, and 0 if nothing does.

| At the end of a 50 Ω line | Expected reflection | Ours | Limit |
| --- | ---: | ---: | ---: |
| 50 Ω | 0.01 | 0.03 | Below 0.15 |
| 150 Ω | 0.51 | 0.50 | ± 0.08 |
| Short | 1.00 | 1.00 | Above 0.90 |

With a wide piece in the middle of the line, the size of S11 and S21 is off by up to 0.03 from the formula for three lines in a row, from 1 to 7 GHz. The limit is 0.07.

## What to be careful with

- **Thick copper reads low in 3D**, most of all for a narrow trace on FR-4: −7.7 % at 81 Ω, which is close to the limit. About half of it is the formula, as our 2D solver gives 78.4 Ω there. The rest is mostly the cells, of which there is only one in the copper: compared with 2D, 3D is 2 to 4 % low, and 1 to 2 % with cells of half the size. Copper without thickness is within 2 % of the formula.
- **Very fine cells also move the two ports closer together**, as that distance is still a number of cells. This makes the phase between them harder to measure. For a coplanar line with cells of 0.05 mm, εr was 3 % higher than with ports 3 mm apart. The two microstrips we tried changed by less than 0.3 %.

## What is missing

- **A measurement** of a line or a pair over a solid plane, and one that is long enough for losses.
- **A pair, a stripline or guards over [hatched planes](#hatched-planes) from another solver.** The only one that we have is of a single trace at 45° in air. The measured pair has nominal dimensions.
- **Shifted and mirrored broadside traces.** Only our 2D solver does them, and the tests only check that they are sensible. Those right above each other are only compared with [our 3D solver](#the-same-line-in-2d-and-3d).
- **A reference from someone else** for coplanar lines of thick copper, slanted sides and solder mask. Only [our own two solvers](#the-same-line-in-2d-and-3d) are compared. The formula for coplanar lines is for copper without thickness, and 35 µm lower the impedance by 5 to 12 %.

## Where

| Where | What | In CI? |
| --- | --- | --- |
| `engine/transmission_line_2d/tests/transmission_line_2d_pipeline.rs` | Lines and pairs in 2D, and their loss | Yes |
| `engine/planar_mom/tests/planar_mom.rs` | Hatched planes in 2D: exact cases, a formula, and that more cells change little | Yes |
| `engine/via_25d/tests/dielectric_loss.rs` | Loss of the dielectric along the traces beside a via, in 2D | Yes |
| `engine/via_25d/tests/copper_loss.rs` | Loss of the copper of those traces, in 2D | Yes |
| `engine/electrostatic_2d/tests/pipeline.rs` | Loss of the copper of a square cable and of slanted sides, in 2D | Yes |
| `engine/electrostatic_2d_scenarios/src/cases.rs` | The presets of the Transmission Line page, in 2D | Yes |
| `engine/electrostatic_2d_scenarios/src/exact.rs` | Exact cross-sections in 2D | Yes |
| `engine/rf_math/tests/rf_formulas.rs` | The formulas themselves | Yes |
| `engine/ec_fdtd_scenarios/src/cases/microstrip_z0.rs` | Microstrips in 3D | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/coupled_microstrip.rs` | Microstrip pairs in 3D | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/stripline.rs` | Striplines in 3D | No, needs a GPU |
| `engine/board_scenarios/src/lines.rs` | The same line in 2D and 3D | No, needs a GPU |
| `engine/board_scenarios/src/hatched.rs` | Hatched planes in 2D, against the solve of the volume | Yes |
| `engine/planar_mom/tests/planar_mom.rs` | The same with thick copper | Yes |
| `engine/board_scenarios/src/hatched_converged.rs` | That the solver for hatched planes in 2D stops late enough, for eleven lines | Yes |
| `engine/board_scenarios/src/hatched_published.rs` | Hatched planes in 2D, against CST and a measured pair | Yes |
| `data/simulated/cst_meshed_plane/cases.json` | The line in CST | Yes |
| `data/measured/okayama_flex_board/hatched_pair` | The measured pair | Yes |
| `engine/board_scenarios/src/hatched.rs` | Hatched planes in 2D and 3D | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/coax_line.rs` | Coaxial cables in 3D | No, needs a GPU |
| `engine/transmission_line_3d/tests/transmission_line_pipeline.rs` | That finer cells measure the same line, that a port on a hatched plane measures the same as one on a solid plane, and the loss of a stripline | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/terminated_line.rs` | The same line with five meshes | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/stepped_sparams.rs` | The wide piece | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/lumped_load.rs` | What is at the end of the line | No, needs a GPU |
