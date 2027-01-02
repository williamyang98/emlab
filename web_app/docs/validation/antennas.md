# Antennas

Two antennas are compared with measurements. The others are only compared with textbook formulas, which are estimates for an ideal antenna. So their limits are wide, and a pass says that a result is sensible, not that it is exact.

## Against measurements

### A straight inverted-F

The [2.4 GHz inverted-F antenna](https://www.ti.com/lit/pdf/swru120) that Texas Instruments published, with its S11 on a real board of FR4.

| Result | Measured | Ours | Difference | Limit |
| --- | --- | --- | --- | --- |
| Resonance | 2.423 GHz | 2.385 GHz | −1.6 % | 3 % |
| Below −10 dB from | 2.260 GHz | 2.231 GHz | −1.3 % | 4 % |
| Below −10 dB to | 2.639 GHz | 2.620 GHz | −0.7 % | 4 % |
| Highest S11 in the Bluetooth band | −17.4 dB | −15.4 dB | +2.0 dB | Below −10 dB |
| Largest gain | 3.3 dBi | 2.9 dBi | −0.4 dB | 1.5 dB |

**The difference is within what we don't know about the board.** The report gives the sizes of the antenna and the thickness of the board, but not the size of the board or the εr of its FR4. We measured the board in a photo, and assumed an εr of 4.4. Other values that are just as likely move the resonance by 1 %, and the cells by half a percent. What we know, what we assumed and how much it matters is in `data/measured/ti_inverted_f`.

**The gain says the least.** TI measured it with the radio chip as the source, in three planes only.

### A meandered inverted-F

A [smaller antenna of Texas Instruments](https://www.ti.com/lit/pdf/swra117) for 2.4 GHz, with a folded arm, on the board of a USB stick.

| Result | Measured | Ours | Difference | Limit |
| --- | --- | --- | --- | --- |
| Resonance | 2.494 GHz | 2.477 GHz | −0.7 % | 4 % |
| Below −10 dB from | 2.410 GHz | 2.341 GHz | −2.9 % | 5 % |
| Below −10 dB to | 2.567 GHz | 2.583 GHz | +0.6 % | 5 % |
| Highest S11 in the Bluetooth band | −9.5 dB | −13.9 dB | −4.4 dB | Below −10 dB |

**That the resonance is this close is partly luck.** The report has all sizes of the antenna, but not how thick the board is. We assumed 1 mm. With 0.8 or 1.2 mm, the resonance is at 2.57 or 2.41 GHz, which is 3 % off to either side. The USB plug acts as more ground, and ours is only a longer board in its place.

**Our band is wider than the measured one.** TI also measured the same board with a strip for test pins beside it, and that curve is closer to ours: 2.347 to 2.590 GHz around 2.477 GHz. We had picked the one without the strip before we had a result, as our board doesn't have it either. What we know and what we assumed is in `data/measured/ti_meandered_inverted_f`.

## Single antennas at 10 GHz

| Antenna | Result | Expected | Ours | Limit |
| --- | --- | --- | --- | --- |
| Patch | Resonance | 10.59 GHz (Balanis) | 10.69 GHz, +0.9 % | 8 % |
| | Directivity | | 7.7 dBi | 5 to 9.5 dBi |
| | Front to back | | 29.6 dB | Above 8 dB |
| | Efficiency | 97 % (Jackson), without its feed | 96 %, −1.7 points | 4 points |
| Slot in a plate | Resonance | 9.99 GHz (half a wave) | 9.58 GHz, −4.1 % | 8 % |
| | Resistance | 486 Ω (Booker) | 432 Ω | 250 to 750 Ω |
| | Directivity | 2.15 dBi, in an endless plate | 5.8 dBi | 1.5 to 6 dBi |
| | Same to both sides | 0 dB | 0.0 dB | 0.5 dB |

## A slot on a board

A slot in the ground of a board of FR4 for 2.44 GHz, which a trace on the other side crosses. Seen from the trace, the slot and the open stub behind it are in series. So another stub must change the reactance by what the formula of an open line says, and leave the resistance alone. Compared with a stub of 17 mm, without losses:

| Frequency | Stub | Change by formula | Ours | Limit | Resistance changes by |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.20 GHz | 10 mm | −38.1 Ω | −37.9 Ω | 20 % | 0.9 of 94 Ω |
| | 22 mm | +21.7 Ω | +22.7 Ω | 20 % | 0.2 of 94 Ω |
| 2.44 GHz | 10 mm | −38.3 Ω | −38.7 Ω | 20 % | 0.3 of 54 Ω |
| | 22 mm | +25.7 Ω | +27.7 Ω | 20 % | 0.6 of 54 Ω |
| 2.70 GHz | 10 mm | −39.7 Ω | −40.4 Ω | 20 % | 0.2 of 21 Ω |
| | 22 mm | +33.2 Ω | +37.8 Ω | 20 % | 0.1 of 21 Ω |

The formula leaves out that the field reaches past the open end, which makes the stub act longer. That fits the long stub, which is off the most.

**This checks the feed, and not where the slot resonates.** For that we only have limits: 2.45 GHz is between the 2.00 GHz of a board that fills all of one side and the 3.29 GHz of no board at all.

## Gain and efficiency

The efficiency is the power in the far field over the power that goes in at the source, and the gain is the directivity with that loss. Each of the two powers is measured on its own, one on a box around the antenna and one at the source. So without losses they have to be the same, whatever the antenna is like:

| Antenna without losses | Radiated | Limit |
| --- | ---: | ---: |
| Patch | 100.5 % | 1 point |
| Inverted-F | 99.6 % | 1 point |
| Slot on a board | 100.3 % | 1 point |
| Slot in a plate | 99.9 % | 1 point |

With losses, there is a formula for the patch of 10 GHz, by [Jackson](https://courses.egr.uh.edu/ECE/ECE6345/Class%20Notes/6345%20Notes%2016%20CAD%20for%20Gain%20and%20Efficiency.pdf):

| Loss | By formula | Ours | Limit |
| --- | ---: | ---: | ---: |
| Board with a loss tangent of 0.01 | 85.2 % | 81.0 % | 7 points |
| Board with a loss tangent of 0.02 | 74.2 % | 67.2 % | 9 points |
| Smooth copper | 98.8 % | 98.5 % | 2 points |

**Ours is always lower, as it should be.** The formula is for a patch alone, and ours has a feed, which loses some too. By the formula of a line, that is about 3 of the 7 points at a loss tangent of 0.02. The rest could be our small ground, as the formula has an endless one, but nothing here checks that.

**The power is measured at the source**, and not at the port on the feed, where S11 comes from. In the patch, that port reads 6 % more than the source gives. Its voltage and current are those of a line, and so close to the patch the field is probably not only that of the line.

**A run has to be long enough.** What still rings at its end has gone in, but not out again. The patch without losses is 2 % short after 1.6 ns, and 0.4 % after 2.4 ns.

## Arrays of patches

The direction of the beam, and how much the shape of the pattern is like that of the formula by Balanis (1 is the same).

| Array | Beam should be at | Beam is at | Limit | Same shape |
| --- | ---: | ---: | ---: | ---: |
| Row, straight ahead | 0° | 0° | 5° | 0.999 |
| Row, steered | 30° | 26° | 5° | 0.995 |
| Row, weaker at its ends | 0° | 0° | 5° | 0.999 |
| Row, too far apart (second beam) | 20° | 19° | 5° | 0.987 |
| Grid, straight ahead | 0° | 0° | 4° | 0.999 |
| Grid, steered | 30° | 27° | 4° | 0.999 |

The tests also check how far the two patterns are apart, as an RMS in dB up to 75° from straight ahead. Levels more than 20 dB below the peak count as equal: the formula goes to zero in its nulls, but the edges of a real ground plane fill them a little, and in dB one such null would count for more than the whole beam. The six arrays are 0.5 to 1.6 dB apart, with a limit of 2 dB. Most of them are over the limit when compared with another taper, or with a beam 5° away.

Steered by 45° or more, an array would fail that check, so none of the tests goes that far. The 4 × 4 grid is 3.0 dB off at 45°, where its beam is at 38°, and 2.2 dB at 60°, where it is at 47°. Probably that is because the formula knows nothing about how the patches affect each other, but nothing here checks it.

A steered beam falls short by 3 to 4°. That is expected: each patch sends most of its power straight ahead, which pulls the beam back.

## What to be careful with

- **The slot's directivity** is 5.8 dBi with a limit of 6 dBi, and far from the 2.15 dBi of the formula. The formula is for an endless plate, and ours has edges. Nothing here proves that this explains all of it.

## What is missing

- **A measured efficiency.** The loss of a board is checked against a formula for the patch, and only against itself for the others. Texas Instruments has [one for its straight inverted-F](https://www.ti.com/lit/pdf/swra328), 94 % on another board. In a trial we got 89 % there, but a band of 100 MHz instead of 280 MHz. So our model isn't that board, and this proves nothing yet. Its ground is cut open around the feed, which ours isn't.
- **A measured antenna whose board is described completely**, and a measured pattern.
- **A measured slot on a board.** We found none whose sizes are given completely.
- **A second solver.** None of our others can do antennas, so a result of another program would help too.
- **How strongly the patches of an array affect each other.** No test checks it.

## Where

| Where | What | In CI? |
| --- | --- | --- |
| `engine/ec_fdtd_scenarios/src/cases/patch_antenna.rs` | Patch | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/inverted_f_antenna.rs` | The straight and the meandered inverted-F, against their measurements | No, needs a GPU |
| `engine/antenna_3d/tests/antenna_pipeline.rs` | The steps by hand give the same as in one call, and the runs are long enough. Both inverted-Fs and the slot for Bluetooth cover their band, and the stub of the slot does what its formula says. A patch, two inverted-Fs and a slot that are 5 to 15 % off are tuned to within 0.5 % of their target. Without losses all power is radiated, and the losses of a patch cost what its formula says | Meshes only |
| `engine/antenna_3d/tests/own_antenna.rs` | A dipole in air that `antenna_3d` doesn't know: 72 Ω and 2.14 dBi, where textbooks give 73 Ω and 2.15 dBi. Settings and scenes that can't be measured are refused | No, needs a GPU |
| `engine/em_lab_py/tests/test_designs_3d.py` | The same dipole drawn in Python, tuning, and what a plastic lid does, all with coarse cells. Looking at an antenna during its run doesn't change its results | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/slot_antenna.rs` | Slot in a plate | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/planar_phased_array.rs` | Arrays | No, needs a GPU |
| `engine/phased_array_3d/tests/phased_array_pipeline.rs` | Arrays of 2 × 2 and 4 × 4, from the array design | Meshes only |
| `engine/page_antenna/tests/page.rs` | The Antenna page: what is simulated is what it shows, an antenna can be tuned, and an array can be steered while it runs | No, needs a GPU |
| `engine/rf_math/tests/rf_formulas.rs` | The formulas themselves | Yes |
