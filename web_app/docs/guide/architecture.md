# Architecture

How the solvers, the Python library and the apps fit together, and how to decide where new code goes.
It holds for both Rust and Python.

This page describes roles and rules, and names real code only as an example.
[Contributing](./contributing.md#repository-layout) lists the crates and modules that exist.

The goal is that the apps are never a dead end. Whatever an app does, a script can do too, and can then
change any step of it without rewriting the rest.

## The layers

Each layer answers one question, and knows nothing about the layers above it.

| Layer | The question it answers | What it knows about | Examples |
| --- | --- | --- | --- |
| **Study** | Which design should I use? | Configs and results | The search for one size, the via optimiser, a Python script |
| **Design** | How does this kind of structure behave? | How to draw it, and what to measure | A trace, a via, a phased array |
| **Solver** | What do the fields do in this geometry? | Shapes, materials, meshes, sources and probes | 3D FDTD, 2D electrostatics |

Two groups of code sit beside the layers:

- **The toolbox** is used by any layer and depends on none: formulas, board stackups, GPU plumbing.
- **Front ends** use any layer, and no layer depends on them: the workbench's pages, the Python bindings,
  the validation scenarios, the benchmarks.

## The pipeline

Every solver turns a description into an answer in the same steps. A design adds one step at each end:

```text
 config ──► scene ──► mesh ──► solve ──► fields, samples ──► results
   └─ design ─┘└────────────── solver ──────────────┘└─── design ───┘
```

| Step | What it is |
| --- | --- |
| **Config** | A few named dimensions and settings. Plain data that can be copied, compared and checked without running anything. |
| **Scene** | Geometry in metres, with named ports, nets and probes. It has no cells. |
| **Mesh** | The scene on a grid, with a report of what the grid did to it. |
| **Solve** | The expensive part. It can run to the end, or bit by bit so that a window stays responsive. |
| **Results** | Physical quantities, such as an impedance or S-parameters, next to the raw data they came from. |

You can stop, look or take over at every arrow. Where to start depends on what you want to change:

| To change | Start from |
| --- | --- |
| A dimension | The config |
| The geometry | The scene that the config builds |
| The cells | The mesher that the config makes |
| What drives the structure, or what is recorded | The simulation, or a scene of your own |
| How a result is calculated | The raw data in the results, and the toolbox |
| How designs are chosen | A study of your own |

## The rules

1. **Dependencies point down.** Studies use designs, designs use solvers, and anything may use the
   toolbox. Two designs never depend on each other: what they share belongs in the toolbox or the solver.

2. **Every step hands over a public type.** If the next step needs something, it is in that type and the
   caller can see it. Nothing is passed on behind the caller's back.

3. **A shortcut only combines public steps.** Going from a config to results in one call is fine, as long
   as doing the steps by hand gives exactly the same answer. Test that they do.

4. **Nothing below the front ends needs a window.** Solvers, designs and studies run in a test, a script
   and a browser. Work that takes long also has a form that does not block.
   Every option and choice of an analysis is in its config, with a Rust test or Python script that sets it before a
   page does. The page then calls the same function, so that a person can see, check and adjust what it does.

5. **Front ends hold no physics.** They collect input and show results. If a page calculates something
   worth testing, move it to the design or the toolbox.

6. **Things that change together live together.** A design with one solver is one crate: its config, scene,
   results, studies and page are modules in it, and rule 1 holds between those modules too. The page is
   optional at build time, so a script does not pay for it. With several solvers, what they share is a crate
   without a solver, and each solver and the page have a crate above it.

7. **Say no early.** Check a config before meshing it. When a mesh or a run is doubtful but possible,
   report a warning next to the results.

Keeping rules 2 and 3 is what makes the library flexible. When one seems to be in the way, it usually
means that a step does two jobs and should be split.

## Where does new code go?

Take the first row that fits:

| It | Put it in |
| --- | --- |
| Draws something, or reads a click, a file or a command line | A front end |
| Compares configs, or proposes the next one | A study |
| Mentions a kind of structure, such as a trace or a patch | That design |
| Is a formula or data that is useful without a solver | The toolbox |
| Works for any geometry | The solver |

If two designs need the same thing, move it down instead of copying it. If a solver is about to learn the
word "via", what it needs is a more general feature.

## Adding to it

### A solver

A new solver may use another method, other equations or other hardware. It keeps the steps, not
necessarily the types:

- It takes a scene in metres and gives back physical quantities in SI units.
- Meshing is a step of its own, so the mesh can be inspected and replaced.
- It knows no designs. It finds ports and probes by the ids or names that the scene gave them.
- It is checked against something independent: a formula, another solver or a published result.

Reuse a scene type if it fits. Don't stretch one until it holds settings that only one solver
understands.

### A design

A design is a pair of functions around a solver:

- **Draw:** from a config to a scene, and the mesher that suits it.
- **Measure:** from a config and a solved scene to results.

Keep them apart, so that measuring also accepts a scene that the caller has changed. They are linked by
the config and by the names of the ports, nets and probes in the scene. Those names are part of the
design's public interface.

Structures that look different but are measured alike are several designs with one way to measure, in one crate.
In `antenna_3d`, a patch, an inverted-F and a slot each have a config and draw their own scene, and know nothing about each
other. Running and measuring take a scene and a few settings, such as the band, and don't know which antenna it is.
So a script can measure an antenna that the crate has never heard of.

Measuring a changed scene has a limit to document: results that use the config, such as the
length of a trace, are wrong if the scene no longer agrees with it. Nothing can detect this.

If two solvers can answer questions about the same structure, give them one config, so that they are always
asked about the same thing. `line_design` has that of a trace, for `transmission_line_2d` and
`transmission_line_3d`, and `via_design` that of a via, for `via_25d` and `via_3d`.

- **The config knows what is valid, not what a solver can do.** Each solver's crate draws its own scene from it, and
  refuses what it can't do, with a reason.
- **What only one solver uses is kept apart**, such as its cells, so that a change of it doesn't outdate the results of
  the other.
- **Results that both give have the same names**, so that they can be compared.
- **One solver may help the other to start.** The optimiser in 3D takes its first guess from `via_25d`.

### A study

A study is a loop: choose a config, run the design, read the results, choose again. Write it as an object
that proposes the next config and accepts the results, and leave running the design to the caller. The
same study then works in a test, in a script and in a window that draws between runs.

It belongs in a design's crate if it only knows that design. If it compares several, give it a crate of
its own above them. If it works for any design, it belongs in the toolbox, and each config says what can
be varied and read. The search for one size, `rf_math::ParamSearch`, is one of these.

### A front end

An app, a command or a binding for another language. It may skip layers: a script can use a solver
without a design.

Pages for the workbench have their own steps in
[Contributing](./contributing.md#adding-a-new-workbench-page), and guides for
[what they should do](./designing_a_page.md) and [how they look](./egui_style_guide.md).

## The Python library

`em_lab` has the same layers, and one module per solver, design and toolbox crate, more or less.

- **Solvers, designs and the toolbox are exposed, with every step of the pipeline.** A step that only
  Rust can reach breaks rule 2.
- **Studies are left to scripts.** Choosing configs is easier to write in Python than to configure, and
  there are good optimisers for it already. Expose one only when it holds knowledge that is hard to
  repeat, and then as a single function.
- **The bindings add no physics.** They convert types and release Python's lock, so Python gets the same
  numbers as Rust.
- **NumPy arrays in and out.** Where copying costs too much, data stays on the GPU until it is asked for.

## Before you merge

- Can it be tested without a window?
- Can a caller stop before your step, change its input and carry on?
- Does doing the steps by hand give exactly what the shortcut gives?
- Can Python reach it?
- Did a lower layer learn a word from a higher one?

## Known gaps

Where the code doesn't follow this page yet. Remove an entry when it is fixed, and add one rather than
bending a rule without saying so.

None that we know of.
