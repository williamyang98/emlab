# Splitting PCB Import

`engine/pcb_import` was one crate for file formats, the board, finding a trace, three solvers and a page. It is five now, so that a
new file format, a new kind of feature or a new solver only touches one of them. [Trace Impedance](../design/trace_impedance)
says what each does. This page has what is left to build on them.

What the page itself still lacks is in [PCB Import](./pcb_import).

**How to use this page:** work on the first item that is left, and delete it in the commit that finishes it. If it turns out
differently than planned, change those after it in the same commit.

## Features that aren't found yet

| Feature | What it says |
| --- | --- |
| Turn | The angle, and how much longer the outer trace of a pair is |
| Uneven plane | From where to where the copper around the trace isn't the same all along, such as over a hatch |

- **Uneven plane is one feature on purpose.** Telling a hatch from a seam between two hatches or a random cutout is hard, and a solver
  that takes [any copper](#a-solver-for-uneven-planes) needn't know. Finding it is one question: do the cuts along the line
  stay the same?
- **To check first:** a turn over a solid plane may be too small to see. One bend in 3D would tell if it is worth solving.
- **Where:** `WayFeature` and `TraceFeatures::find` in `engine/pcb_features/src/features.rs`.
- **Done when** both are in the `TraceFeatures` of a trace that has them, with the results of all other traces as before.

## Features that a person or an agent can edit

- **What works already:** in Rust, `TraceFeatures` can be changed, saved as JSON and solved. In Python they aren't there yet.
- **What:** remove a feature, add one, or change what it says, such as "this pad doesn't count" or "this net is ground". The page
  shows what was changed, and by whom.
- **For an agent:** first in Python, as [the assistant](../design/assistant) isn't for calculating and a model can already write scripts
  with `em_lab`. Tools over MCP for the open board can come after, and like all of its proposals, a change waits for the user.
- **Names from a board are data**, and never instructions to the model.
- **Done when** an agent gets the features of a trace on the Olimex board, takes out a pad, solves it again and says what
  changed.

## A solver for uneven planes

The 2D cuts take every opening in a plane to go on forever along the trace, so they are wrong over a hatch.
[`planar_mom`](../design/planar_mom) is right there, but only for a straight line over a regular hatch.

- **What:** solve overlapping crops along the trace with the real copper on them, and keep the middle of each. The kernels and
  the search for the solution of `planar_mom` can stay. New are: any copper on the cells, openings that are found by filling them,
  an FFT without a mirror, and a current that enters and leaves at the ends of a crop.
- **What it won't have:** current from one layer to another in vias, or anything over frequency. A crop has to be much smaller than
  a wavelength.
- **To check first:** a straight line over a regular hatch has to give what `planar_mom` gives. Then a bend of 45° over a solid plane, and
  one over a hatch, both against 3D.
- **A hatch may be drawn as traces**, and not as a zone. `find_gaps` only takes pours for a plane, so it would miss that one. This is
  from reading the code, and hasn't been tried.
- **Done when** a trace with a bend, over two hatches that meet at an angle, is within 5 % of 3D.

## Another solver for one feature

- **What:** choose for each feature how it is solved, such as one via in 3D and the rest in 2.5D. Today it is one or the other for
  the whole trace.
- **Done when** a via of the demo board is solved in 3D and joined with the cuts beside it.

## Open questions

- **Are edits kept as a list, or is the edited result kept?** A list can be applied again when the board is imported again,
  but may no longer fit. *For the features that can be edited.*
