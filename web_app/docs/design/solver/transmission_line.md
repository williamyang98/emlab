# Lines in 2D and 3D

What `engine/transmission_line_2d` and `engine/transmission_line_3d` give for the same line, and why 3D measures it the way it
does. Both take a `LineConfig` from `engine/line_design`, which knows the shape and what is valid, and solves nothing.

How far they are from formulas and measurements is in [Lines and Pairs](../../validation/lines).

## What each solver gives

| | 2D | 3D |
| --- | --- | --- |
| **Method** | The fields on a cut across the line, for low frequencies | A pulse along some millimetres of the line |
| **Takes** | Under 0.1 s, or up to 0.3 s with hatched planes | Seconds |
| **Impedances, effective εr, delay, L and C** | One value for all frequencies | Over frequency. Single values are the middle ones |
| **Loss** of the dielectrics | Yes | Yes |
| **Loss** of the copper | Yes, except for a few shapes, and none for copper without thickness | Yes |
| **Stitching vias** along the guards | Only the ground that [links them on a hatched plane](#hatched-planes-in-3d). Guards are at ground everywhere | Yes. Without them, the guards float |
| **Broadside traces** | All | Right above each other, with one trace on each layer |
| **Hatched planes** right above and below the traces | [What they change](./planar_mom), on top of the result for solid ones | As openings in the copper |

- **The two aren't the same number.** The effective εr of a microstrip rises with frequency, so 3D reads a few percent higher.
- **2D works the loss out from the field that it has**, so another roughness solves nothing again. 3D simulates it, so there it does.
  `LineConfig::is_same_in_2d` and `LineConfig::for_3d_only` say what matters to which.
- **S-parameters are of a line as long as you want.** Neither solver simulates that. Both give the impedance, delay and loss of the
  line, and `LineLoss::s_parameters` in `engine/rf_math` makes the S-parameters from those.

## Loss in 3D

- **A line with loss is simulated up to three times**: with all of its loss, with perfect copper, and without any. The loss is by how
  much more the wave fades from one to the next.
- **One run isn't enough.** The launch also sends waves beside the line, and those change how much arrives by up to 40 % of the loss of
  a microstrip. They are the same in all runs, so comparing them takes them out.
- **The impedance and εr are those of the run without loss**, as in 2D. `PulsedRun::alongside` in `engine/ec_fdtd_3d` keeps the runs in
  step, so that a caller only has to know about one.
- **The loss of the copper is measured as squares per metre**, as in 2D: how many squares of its surface the current flows through, one
  after the other. That hardly changes with frequency, so one number is good for any.
- **A run ends before the current in the copper does.** It fades ever more slowly, and cutting it off would show as waves in the loss
  over frequency, of up to 30 %. `compute_port_spectrum_with_tail` in `engine/rf_math` adds the rest, as a straight line.

## Hatched planes in 3D

- **The ports are where there is copper below the trace.** A port measures the voltage from the plane, so over an opening the result is
  wrong: a first try gave 23 Ω, far too low. The hatch slides along the line until a bar passes below the middle of the trace at the
  first port, and the second port goes where that happens again.
- **The hatch between the ports is the same from both ends.** Waves come back from where the hatch ends, so voltage over current at one
  port isn't the impedance. Both ports together give it: `TwoPortNetworkResult::as_symmetric_section`.
- **The ends of the board are solid**, as the absorbing layers continue what is there.
- **Results stop where a period of the hatch is an eighth of a wavelength.** Above that, the plane doesn't act as a uniform one, and the
  line has no single impedance.
- **To compare with a solid plane in 3D, use the same frequencies.** Solid planes go to higher ones, where a microstrip reads up to 4 %
  more. Give both the same `f_max_hz`, and read them with `TransmissionLineResults::modes_between`. Or use 2D.
- **Openings are filled with what is on the far side of the plane**, as solder mask or adhesive flows in.
- **Vias of guards land on a strip of ground.** It runs along the plane below each row of vias, over the bars and openings. The vias are
  in its middle, and it starts below the edge of the guard that faces the trace, so the hatch below the trace stays as it is. 2D has the
  same strips (`LineConfig::plane_strips_m`). Without vias there are none.

How 2D does hatched planes is on [its own page](./planar_mom).
