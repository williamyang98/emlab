# Lines and pairs

A straight line is the best tested structure: there are formulas for it, and both the 2D and the 3D solver can do it. None has been compared with a measurement.

## Impedance

| Structure | Solver | Formula | Difference | Limit |
| --- | --- | --- | --- | --- |
| Microstrip | 2D | Hammerstad-Jensen | 1.9 % | 6 % |
| Microstrip, thick copper, 33 to 82 Ω | 3D | Hammerstad-Jensen | −2.5 to −6.7 % | 8 % |
| Microstrip, copper without thickness, 50 and 85 Ω | 3D | Hammerstad-Jensen | 0.7 % | 6 % |
| Stripline | 2D | Cohn | −2.2 % | 6 % |
| Stripline | 3D | Cohn | −2.0 % | 8 % |
| Microstrip pair, 100 Ω | 2D | Kirschning-Jansen | −0.5 % | 7 % |
| Microstrip pair, 85 to 130 Ω | 3D | Kirschning-Jansen | −1.7 to −2.0 % | 8 % |
| Stripline pair | 2D | Cohn | −4.2 % | 7 % |
| Stripline pair | 3D | Cohn | −3.9 % | 10 % |

Pairs have their differential impedance here. The tests also check the common mode and the coupling.

**Finer cells help.** With cells of 0.4, 0.2 and 0.1 mm, a 3D line is off by −2.1 %, −0.3 % and +0.7 %. The formula itself is only good to about 1 %.

## Reflection and transmission

In 3D. The reflection is 1 if everything comes back, and 0 if nothing does.

| At the end of a 50 Ω line | Expected reflection | Ours | Limit |
| --- | ---: | ---: | ---: |
| 50 Ω | 0.01 | 0.03 | Below 0.15 |
| 150 Ω | 0.51 | 0.50 | ± 0.08 |
| Short | 1.00 | 1.00 | Above 0.90 |

With a wide piece in the middle of the line, the size of S11 and S21 is off by up to 0.02 from the formula for three lines in a row, from 1 to 7 GHz. The limit is 0.07.

## What to be careful with

- **The effective εr in 3D is too high**, by 6 to 11 %, so signals seem slower than they are. In air it has to be exactly 1, and 3D reads 1.05. So at least part of this is our error and not that of the formula. The limits are 10 % for a line and 12 % for a pair, so there is little room left. The cause isn't known.
- **Thick copper reads low in 3D**, most of all for a narrow trace on FR-4: −6.7 % at 81 Ω. Without thickness, the same solver is within 1 %.

## What is missing

- **A measurement** of a line or a pair, and one that is long enough for losses.
- **Traces between grounds in the same layer** (coplanar), and pairs on top of each other (broadside). The tests only check that they are sensible, as there is no formula in the code for them.
- **Traces with slanted sides and solder mask.** The formulas don't have them.

## Where

| Where | What | In CI? |
| --- | --- | --- |
| `engine/transmission_line_2d/tests/transmission_line_2d_pipeline.rs` | Lines and pairs in 2D | Yes |
| `engine/electrostatic_2d_scenarios/src/cases.rs` | The presets of the 2D page | Yes |
| `engine/rf_math/tests/rf_formulas.rs` | The formulas themselves | Yes |
| `engine/transmission_line_3d/tests/transmission_line_pipeline.rs` | Striplines in 3D | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/microstrip_z0.rs` | Microstrips in 3D | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/coupled_microstrip.rs` | Microstrip pairs in 3D | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/terminated_line.rs` | The same line with five meshes | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/stepped_sparams.rs` | The wide piece | No, needs a GPU |
| `engine/ec_fdtd_scenarios/src/cases/lumped_load.rs` | What is at the end of the line | No, needs a GPU |
