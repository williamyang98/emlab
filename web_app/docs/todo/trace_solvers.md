# Solvers for Traces on Boards

What solves the features that are [found on a board](./board_features). How it works today is in
[Trace Impedance](../design/trace_impedance).

## Uneven planes

The 2D cuts take every opening in a plane to go on forever along the trace, so they are wrong over a hatch.
[`planar_mom`](../design/planar_mom) is right there, but only for a straight line over a regular hatch.

- **What:** solve overlapping crops along the trace with the real copper on them, and keep the middle of each. The kernels and
  the search for the solution of `planar_mom` can stay. New are: any copper on the cells, openings that are found by filling them,
  an FFT without a mirror, and a current that enters and leaves at the ends of a crop.
- **What it won't have:** current from one layer to another in vias, or anything over frequency. A crop has to be much smaller than
  a wavelength.
- **To check first:** a straight line over a regular hatch has to give what `planar_mom` gives. Then a bend of 45° over a solid plane, and
  one over a hatch, both against 3D.
- **Done when** a trace with a bend, over two hatches that meet at an angle, is within 5 % of 3D.

## Another solver for one feature

- **What:** choose for each feature how it is solved, such as one via in 3D and the rest in 2.5D. Today it is one or the other for
  the whole trace.
- **Done when** a via of the demo board is solved in 3D and joined with the cuts beside it.
