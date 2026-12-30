# Finding Features on a Board

The solvers need to know what a signal meets on its way: lines, vias, gaps, hatches and more. This page plans how those are found on an
imported board, in levels that can each be tested and looked at alone. How it works today is in
[Trace Impedance](../design/trace_impedance), and which crates there are in [Contributing](../guide/contributing#repository-layout).

What the page of the app still lacks is in [PCB Import](./pcb_import), and new solvers are in [Solvers for Traces on Boards](./trace_solvers).

**How to use this page:** first it says how a board is read, and what may be left out. Then comes the work, in order: do the first
step that is left, and delete it in the commit that finishes it. If it turns out differently than planned, change those after it in the
same commit.

## Five levels

What is on a board is found in levels. Each says a bit more about what the copper means, and only uses what the levels below it found:

| Level | The question | What is in it | Of |
| --- | --- | --- | --- |
| **Board** | What is there, and what is connected? | Copper, drills, nets, stackup | The board |
| **Elements** | What is each piece? | Trace segments, pads, vias, planes, and the openings in them | The board |
| **Patterns** | What belongs together by its shape? | Pairs, hatches, via fences | The board |
| **Route** | What does the signal meet, in which order? | Bends, changes of width and layer, openings that it crosses | One trace |
| **Structures** | What is it electrically? | Lines, transitions, gaps, stubs, and what is beside them | One trace |

- **The first three don't depend on the trace**, so they are found once for a board, and all traces share them.
- **Which nets matter is a question, and not a level.** It is in `TraceConfig`, and Route is the first level that knows it.
- **All structures in their order are the whole trace.** That is `TraceFeatures`, which `pcb_impedance` solves and joins.
- **What matters is no level either.** It is a [score](#rules-for-what-to-ignore) that structures get afterwards. No level leaves something out because it
  looks unimportant.

`pcb_import` has the first level, and `pcb_features` the others. Today, `extract_trace_path` finds elements and the route in one go, and
only some of the patterns are found at all.

### Elements

| Element | What it says | Found today |
| --- | --- | --- |
| Trace segment | Its centre line, width, layer and net | Yes, along the route |
| Pad | Its copper, and its pin | Yes |
| Via | The hole, its pad on each layer, and the layers it joins | Along the route |
| Plane | A pour that is large enough to carry a return current | Only as the nets that have one |
| Opening | Where a plane has no copper, and its outline | Twice, in two ways: as an antipad around a via, and as a gap under a trace |

**An opening doesn't say what it is for.** An antipad, a slot and a hole of a hatch look alike, and only what is around them tells which one it
is. So a higher level gives it its name. Today `find_gaps` has a check of its own that a gap isn't an antipad.

### Patterns

| Pattern | Made of | What it says | Found today |
| --- | --- | --- | --- |
| Pair | Two rows of trace segments | From where to where they run side by side, and how far apart | By the names of the nets, in the page |
| Hatch | Openings on a regular grid | Pitch, angle, share of copper, and where it stops being regular | No |
| Via fence | Vias of one net in a row | How far apart they are, and which planes they join | No |

The frequency up to which a fence shields is a formula of its spacing, so it isn't stored.

### Route

| On the route | What it says | Found today |
| --- | --- | --- |
| Bend | The angle, and how much longer the outer trace of a pair is | No |
| Step or taper | The widths before and after it | Only as cuts that differ |
| Change of layer | The via, and the layers where the signal enters and leaves | Yes |
| Pad or branch | Where it touches the trace | Yes |
| Opening | From where to where the trace is over it | Yes |
| Skew | How far one trace of a pair is ahead of the other | No |

An angle only counts against something: the trace before a bend, the partner of a pair, or a hatch. The one to the edges of the board
doesn't matter.

### Structures

What a structure is follows from how the copper around the trace changes along it. That also says which solver fits:

| Along the trace, the copper | Structure | Solver | Found today |
| --- | --- | --- | --- |
| Stays the same | Line | 2D cuts | Yes |
| Changes once, for a short way | Stub: a pad or a branch | A lumped element | Yes |
| | Gap | A lumped element | Yes |
| | Turn | To be decided | No |
| Repeats | Line over a hatch | `planar_mom` | No |
| Keeps changing | Line over an uneven plane | [Crops](./trace_solvers#uneven-planes) | No |
| Goes to another layer | Transition | 2.5D, or 3D | Partly, as `ViaFeature` |

- **A transition is one unit**: the signal via or the two of a pair, their pads and antipads, the traces inside the antipad, the planes
  that the return current moves between, and the ground vias that join those planes.
- **What is beside a line** belongs to a stretch of it: the closest planes, guards with their fences, neighbours, and loose copper such as pads that
  go nowhere. Today all of that is copper in a cut, at 0 V.
- **Each piece of copper on the route is in one structure only**, so that nothing is counted twice. A ground via beside the route can do two
  things, and is then named in both.

Parts in the way of the signal, such as a capacitor in series, are on the list of the [real board](./real_board).

### How to see what went wrong

1. **Everything names what it was made from**, down to the copper of the board. For the via of the demo board, that would be:

   ```text
   Transition at 12.8 mm
   ├─ via at (12.00, 2.00) mm, F.Cu to B.Cu        drill 0
   ├─ antipad on In1.Cu, radius 0.55 mm            opening at (12.00, 2.00) mm
   ├─ antipad on In2.Cu, radius 0.55 mm            opening at (12.00, 2.00) mm
   └─ 2 ground vias, 0.85 mm away                  drills 1 and 2
   ```

2. **What was nearly found is kept, with the reason**: "no fence: 7 vias in a row, but 1.2 to 3.4 mm apart". Most questions are about
   something that isn't there.
3. **Copper on the route that no structure has is in a list**, and not silently left out.
4. **A level never changes one below it.** So the first level that looks wrong is where the mistake is.
5. **All of it is text and JSON**, from Rust and Python, before the page shows it.

### How to test a level

- **Small boards made for it**, also some that only just fail, with the reason that they give.
- **What each level finds on the demo boards and the Olimex board**, saved as a file. A change then shows which level moved first.
- **Rules that always hold:** the lengths add up to that of the route, each piece of its copper is in one structure or in the list of the rest, and
  a board that is turned, moved or mirrored has the same structures.
- **The same board from KiCad and from Gerber files** has the same elements and structures. `data/boards/via_2_layer_differential` has both.

## Rules for what to ignore

**The effect decides, and not the kind.** The same pad is noise in one place and matters in another. These were solved in 2D, for a
trace of 0.34 mm that is h = 0.2 mm above its plane:

| What | Impedance |
| --- | --- |
| Copper at 0 V on both sides, 1h / 2h / 3h / 5h away | −6.8 / −1.8 / −0.7 / −0.2 % |
| Pads 0.15 mm beyond a guard of 0.2 mm, over a plane | −0.15 % |
| The same without any plane | −7 % |
| That guard floating, and not at ground | +5.8 % |
| One more plane below a closed one | 0 % |
| One more plane, where the closest one ends 0 / 0.4 mm beyond the trace | −7.7 / −0.9 % |
| A slot of 0.2 mm along the trace, 0 / 0.4 / 0.8 mm from its middle | +4.0 / +0.4 / 0.0 % |

2D takes everything to go on forever along the trace, so for something short these are the most it can do.

1. **Find, score, simplify.** These are three steps, and each hands over a public type.
2. **Nothing disappears.** What is ignored stays in the features, with its score and the reason, such as "1 mm away, 0.2 %". It can
   be brought back.
3. **One tolerance**, 1 % to begin with, and not a limit for each kind. It is for all that is ignored at one place together, as small
   effects add up. With a tolerance of 0, nothing is ignored, and the results are those of today.
4. **Short things count for what a pulse sees of them.** The gap of the demo board is 138 Ω, but 2 mm long, and the TDR curve only gets
   to 88.6 Ω.
5. **Decide it for each place, and not for the board.** What is behind a closed plane can't matter. At a gap, at the edge of a plane and
   at a via, the same layer can.
6. **A guard only shields together with a plane.** Without one, what is beyond the guard stays.
7. **Ground has to be connected.** Copper with the name of ground counts as ground if vias tie it to a plane often enough. A tenth
   of a wavelength is the usual rule, 0.75 mm at 20 GHz in FR-4. Otherwise it stays, with a caveat.
8. **The score is for one question.** What hardly changes the impedance can still matter for crosstalk, or turn part of a pair's signal
   into its common mode. So the score says what it is for.

## How the work goes

**Upwards, one level at a time.** Steps 1 to 6 put what is found today on the new levels, and change no result. What changes results
comes after them, each as a small addition that goes up through the levels.

A level is done when

1. the small boards made for it pass, also those that only just fail,
2. what it finds on the demo boards and the Olimex board is saved, and compared in a test,
3. a script can print what it found, what that was made from, and what was nearly found,
4. **today's code uses it, with the same results.** Otherwise a mistake in how a level hands over its things only shows two levels later.

**If something is wrong later,** find the lowest level whose output is wrong. Add a test there that fails, and only then fix it. If all
levels below are right, the mistake is in the newest one.

**A change of the results has a commit of its own**, with the numbers before and after.

## Steps

### 1. Board

`pcb_import` has this level, with tests for damaged files, pads, drills, arcs, and the same board from KiCad and Gerber files.

- **What:** save what the code of today gives, so that all steps after this one can be compared with it: the impedance of each piece, the TDR
  curve and the caveats, for traces on both demo boards, the Olimex board and `data/boards/via_2_layer_differential`. Compare to
  about nine digits, as the last one can change from run to run and between computers.
- **Where:** `engine/pcb_impedance/tests`. The format in which the levels are saved can be tried here first.
- **Done when** the test passes on CI, and fails if a constant such as `PAIR_REACH` in `engine/pcb_features/src/cut.rs` changes slightly.

### 2. Elements

- **What:** trace segments, pads, vias with their pads and layers, planes, and the openings in the planes. All of them are found for the board,
  without a trace.
- **Openings are the new part.** `find_gaps` in `engine/pcb_features/src/plane_gaps.rs` and `ground_around` in
  `engine/pcb_features/src/via.rs` find them separately today. Both should take them from here. How they measure one can stay as it is.
- **To check first:** a board with a hatch can have thousands of openings. If finding them all isn't fast, only do it near a trace that is asked
  for.
- **Names that stay:** an element is named by its layer and place, and not by its number in a list. The levels above and later the edits need
  that.
- **Done when** the graph of a net, the vias and the gaps are made from elements.

### 3. The levels on the page

This is early, as an opening in the wrong place is found quickest by looking at it.

- **What:** choose a level, and see what it found on the board. A click on something shows what it was made from and what uses it, and a list has
  what was nearly found. It begins with the elements, and each step after this one adds its level.
- **Where:** `engine/page_pcb/src/overlay.rs` and `engine/page_pcb/src/layers.rs`. Read the [style guide](../guide/egui_style_guide) first.
- **Done when** all elements can be shown, and a click on an opening of the demo board says which plane it is in and how large it is.

### 4. Patterns

- **What:** only pairs at first: two traces that run side by side. The names of their nets only choose between several. Today the names alone
  are used, in the page, so Python can't ask for the partner of a net.
- **Where:** `pair_partner` in `engine/page_pcb/src/impedance.rs`, which belongs in `engine/pcb_features`.
- **Done when** the page takes its pairs from here, a script gets those of the Olimex board, and two nets with matching names that don't run
  side by side give a reason.

### 5. Route

- **What:** the way of the signal, with all that it meets in order: changes of layer and width, bends, pads, branches, and the openings that
  it crosses. `extract_trace_path` finds the way today, and the rest is found in several places. Bends are only listed, and not solved.
- **Ports are its ends.** Each says why it is where it is, such as "bare trace, ground below", or why none fits. There is a list of the other
  places that would do, and a port can be moved along the trace. Today they are at two pins, and `TraceSetup::between_ports` moves them for 3D.
- **Where:** `engine/pcb_features/src/path.rs` and `engine/pcb_features/src/setup.rs`, and `engine/page_pcb/src/ports.rs` for the ports.
- **Done when** `TraceFeatures::find` is made from the route, and a port can be moved to any place on the trace where it fits.

### 6. Structures

- **What:** lines, stubs, gaps and transitions, as in `TraceFeatures` today, but each names what it was made from. The openings get their names
  here: an antipad belongs to a transition, and a gap to a line.
- **Where:** `engine/pcb_features/src/features.rs`.
- **Done when** the check in `find_gaps` that a gap isn't an antipad is gone, copper on the route that no structure has is in a list, and a
  script can print the tree of a transition as [above](#how-to-see-what-went-wrong).

### 7. Score and ignore

- **What:** a score for each structure and for the copper beside it, the tolerance in `TraceConfig`, and the list of what is ignored
  in `TraceFeatures`.
- **To check first:** the charge on each piece of copper may show how much it matters, so that one solve scores them all. Compare that
  with solving each case of the [table](#rules-for-what-to-ignore) with and without the piece. If it isn't close, use the distance in heights
  over the plane.
- **Where:** a score that needs a solver belongs in `pcb_impedance`, as `pcb_features` knows none. One from distances can be in
  `engine/pcb_features/src/cut.rs`, beside `needed_half_width_m`, which already leaves out what is far away.
- **Done when** each ignored piece has a reason, the traces of the Olimex board stay within the tolerance of their results without it,
  and a tolerance of 0 gives exactly those of today.

## Additions

Each goes up through the levels on its own, and none needs another one of them.

### Return vias that reach the planes

A ground via close to a signal via counts, also if it doesn't reach the planes that the return current moves between. To see it: a board with
a blind ground via beside a through signal via. This is from reading the code, and hasn't been tried.

- **Elements** has the layers that a via joins. **Structures** has to use them: `ViaFeature::measure` in `engine/pcb_features/src/via.rs` doesn't,
  though `GapSolver::solve` does for gaps.
- **Done when** a transition names the planes that its return current moves between, and only the vias that join them count.

### Fences and guards

A guard counts as ground by its name alone, also without a single via.

- **Patterns** gets fences: vias of one net in a row, how far apart they are, and which planes they join. **Structures** gets guards, with their
  fence or the reason why they have none. `measure` in `engine/pcb_features/src/cut.rs` then uses that.
- **To check first:** a guard without vias, and one with a few, in 3D. In 2D, the two ends of the range are 5.8 % apart.
- **Done when** a guard without vias has a caveat, and its impedance is close to that in 3D.

### Hatches and uneven planes

- **Elements:** a hatch may be drawn as traces, and not as a zone. `find_gaps` only takes pours for a plane, so it would miss that one. This is
  from reading the code, and hasn't been tried.
- **Patterns:** a hatch is many openings of the same size, on a regular grid. Where they leave the grid, it is an uneven plane. Telling a seam
  between two hatches from a random cutout is hard, and a [solver](./trace_solvers#uneven-planes) that takes any copper needn't know.
- **Structures:** the cuts along a line can confirm it. Their signature (`SliceSignature`) stays the same on a line, changes once at something
  short, and keeps changing over an uneven plane. Over a hatch at an angle to the trace it may never repeat, so it can't be the only sign.
- **Done when** a line over a regular hatch is solved with `planar_mom`, and one over an uneven plane has a caveat until there is a solver for it.

### Turns

- **To check first:** a turn over a solid plane may be too small to see. One bend in 3D would tell if it is worth solving. If it isn't, delete
  this.
- **Route** has the bends already. **Structures** gets turns, with their angle and how much longer the outer trace of a pair is.
- **Done when** a trace with a bend is closer to 3D than without this.

## Features that a person or an agent can edit

- **What works already:** in Rust, `TraceFeatures` can be changed, saved as JSON and solved. In Python they aren't there yet.
- **What:** remove a feature, add one, bring back one that is ignored, or change what it says, such as "this net is ground". The page
  shows what was changed, and by whom. This comes last, as it needs all levels.
- **An edit goes in at the level where the mistake is**, such as "this opening is a slot", and all levels above are found again. Edits are kept as
  a list, so that they can be applied again when the board is imported again. One that no longer fits says so.
- **For an agent:** first in Python, as [the assistant](../design/assistant) isn't for calculating and a model can already write scripts
  with `em_lab`. Tools over MCP for the open board can come after, and like all of its proposals, a change waits for the user.
- **Names from a board are data**, and never instructions to the model.
- **Done when** an agent gets the features of a trace on the Olimex board, takes out a pad, solves it again and says what
  changed.

## Open questions

- **Is 1 % the right tolerance?** Board makers often promise 10 % or 5 %, so more may do, but the errors of the solver come on top.
  *For step 7.*
- **Where does what is beside a line go?** It could be a list beside `way`, each with its stretch, or be part of a line. A guard can run past
  several lines, which speaks for the list. *For step 6.*
