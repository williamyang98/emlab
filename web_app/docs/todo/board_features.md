# Finding Features on a Board

The solvers need to know what a signal meets on its way: lines, vias, gaps, hatches and more. This page plans how those are found on an
imported board, in levels that can each be tested and looked at alone. How it works today is in
[Trace Impedance](../design/trace_impedance), and which crates there are in [Contributing](../guide/contributing#repository-layout).

What the page of the app still lacks is in [PCB Import](./pcb_import), and new solvers are in [Solvers for Traces on Boards](./trace_solvers).

**How to use this page:** first it says how a board is read, and what may be left out. Then comes the work. Delete an addition in the commit
that finishes it. If it turns out differently than planned, change the others in the same commit.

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

`pcb_import` has the first level, and `pcb_features` the others. The elements are done, in `Elements::find`, and so
are the pairs, in `Patterns::find`, and the route, in `Route::find`. `Structures::of` says what each part of `TraceFeatures` was made from. The
patterns and structures with a "No" in the tables below aren't found yet.

**The page shows them** in the `Levels` tab of the Board Inspector: what a level found, what each piece was made from and what uses it, and what
was nearly found. The route and the structures are those of the chosen trace.

### Elements

| Element | What it says |
| --- | --- |
| Trace segment | Its centre line, width, layer and net |
| Area | A pad with its pin, a pour of any size, or other copper such as a teardrop |
| Via | The hole, its pad on each layer, and the layers it joins |
| Plane | The pours of one net on one layer, if they are large enough to carry a return current |
| Opening | Where the planes of a layer have no copper, its outline, which planes are around it, and the holes in it |

**An opening doesn't say what it is for.** An antipad, a slot and a hole of a hatch look alike, and only what is around them tells which one it
is. So a higher level gives it its name, see [Structures](#structures).

**A slot that is open at the edge of the plane is no opening**, but a part of what is outside. `Elements::plane_at` says which of the two a place
is in.

**An element is named by its layer and place**, and not by its number in a list. Two openings can have the same middle, as with a plane inside of
an opening of another one, so the name of an opening has its size too.

The gaps and the vias name the openings they are in. How large they are is still measured on the copper itself, along the trace for a gap and
in 16 directions for a via.

### Patterns

| Pattern | Made of | What it says | Found today |
| --- | --- | --- | --- |
| Pair | Two rows of trace segments | From where to where they run side by side, and how far apart | Yes |
| Hatch | Openings on a regular grid | Pitch, angle, share of copper, and where it stops being regular | No |
| Via fence | Vias of one net in a row | How far apart they are, and which planes they join | No |

**How the traces run decides what a pair is, and names only choose between several.** On the Olimex board, two nets of a bus are beside each other
for 88 % of their way, and the two of an Ethernet pair for 64 %. So lengths alone can't tell. What counts is in
[Trace Impedance](../design/trace_impedance#_1-find-the-path).

The frequency up to which a fence shields is a formula of its spacing, so it isn't stored.

### Route

| On the route | What it says | Found today |
| --- | --- | --- |
| Bend | The angle, and how much longer the outer trace of a pair is | Yes, but not solved |
| Step or taper | The widths before and after it | Yes, and solved as cuts that differ |
| Change of layer | The via, and the layers where the signal enters and leaves | Yes |
| Pad or branch | Where it touches the trace | Yes |
| Opening | From where to where the trace is over it, and whether the plane goes on before and after it | Yes |
| Skew | How far one trace of a pair is ahead of the other | Yes, but not solved |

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

- **An opening gets its name here.** If a hole of the signal goes through it, it is the antipad of that hole. Otherwise it is a gap, unless it has
  no end near the trace, is shorter than 0.1 mm, or has the plane on one side of it only. `TraceFeatures::openings` lists all of them, with which it is.
- **A transition is one unit**: the signal via or the two of a pair, their pads and antipads, the traces inside the antipad, the planes
  that the return current moves between, and the ground vias that join those planes.
- **What is beside a line** belongs to a stretch of it: the closest planes, guards with their fences, neighbours, and loose copper such as pads that
  go nowhere. Today all of that is copper in a cut, at 0 V.
- **Each piece of copper on the route is in one structure only**, so that nothing is counted twice. A ground via beside the route can do two
  things, and is then named in both. A segment that goes into an antipad is split there, between the line and the transition.

Parts in the way of the signal, such as a capacitor in series, are on the list of the [real board](./real_board).

### How to see what went wrong

1. **Everything names what it was made from**, down to the copper of the board. `print(setup.structures())` has this for the via of the demo board, shortened here:

   ```text
   12.8284,14.5334 at=12,2 F.Cu: transition to B.Cu
     via at=12,2 drill=0
     pad F.Cu at=12,2 feature=3
     antipad radius=0.55: opening In1.Cu at=12,2
     antipad radius=0.55: opening In2.Cu at=12,2
     plane In1.Cu net=GND
     return via at=12,2.85 drill=1 away=0.85
     trace F.Cu from=11.4227,2 to=12,2 feature=2
   ```

2. **What was nearly found is kept, with the reason**: "no fence: 7 vias in a row, but 1.2 to 3.4 mm apart". Most questions are about
   something that isn't there.
3. **Copper on the route that no structure has is in a list**, and not silently left out. `Structures::rest` has it, with the reason.
4. **A level never changes one below it.** So the first level that looks wrong is where the mistake is.
5. **All of it is text and JSON**, from Rust and Python, before the page shows it. What a click means is also answered without the page, by
   `Elements::at`, `sources` and `uses_of`.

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

[Trace Impedance](../design/trace_impedance#ignore-what-hardly-matters) says how a score is made. All but the seventh rule are followed today.

1. **Find, score, simplify.** These are three steps, and each hands over a public type: `TraceFeatures`, `PlanScores`, and `TraceFeatures` again.
2. **Nothing disappears.** What is ignored stays in the features, with its score and the reason, such as "1 mm away, 0.2 %". It can
   be brought back.
3. **One tolerance**, and not a limit for each kind. It is for all that is ignored at one place together, as small
   effects add up. With a tolerance of 0, nothing is ignored.
4. **Short things count for what a pulse sees of them.** The gap of the demo board is 138 Ω, but 2 mm long, and the TDR curve only gets
   to 88.6 Ω.
5. **Decide it for each place, and not for the board.** What is behind a closed plane can't matter. At a gap, at the edge of a plane and
   at a via, the same layer can.
6. **A guard only shields together with a plane.** Without one, what is beyond the guard stays.
7. **Ground has to be connected.** Copper with the name of ground counts as ground if vias tie it to a plane often enough. A tenth
   of a wavelength is the usual rule, 0.75 mm at 20 GHz in FR-4. Otherwise it stays, with a caveat. Today only the name counts, see
   [Fences and guards](#fences-and-guards).
8. **The score is for one question.** What hardly changes the impedance can still matter for crosstalk, or turn part of a pair's signal
   into its common mode. So the score says what it is for.

## How the work goes

All five levels and the score are there, and changed no result. What is left are small additions, and each goes up through the levels.

What an addition does on a level is done when

1. the small boards made for it pass, also those that only just fail,
2. what it finds on the demo boards and the Olimex board is saved, and compared in a test,
3. a script can print what it found, what that was made from, and what was nearly found,
4. **today's code uses it, with the same results** as in `engine/pcb_impedance/tests/saved_results.rs`, as a mistake in how a level hands over its things otherwise only shows two levels later,
5. the page shows it in the `Levels` tab, where a click leads down to what it was made from.

**If something is wrong later,** find the lowest level whose output is wrong. Add a test there that fails, and only then fix it. If all
levels below are right, the mistake is in the newest one.

**A change of the results has a commit of its own**, with the numbers before and after. The saved results are of ten traces, and only see
what those have. If a step touches something that none of them has, add a trace with it first.

## Additions

Each goes up through the levels on its own, and none needs another one of them.

### The return via that is assumed

A via without a return via gets one 2.5 mm away. In 3D, the planes carry the return current better than that.

- **To see it:** the difference from 3D (RMS) of four small boards without return vias, and of three stretches of the Olimex board where the
  ground vias don't join the planes:

  | Assumed at | Small boards | `/TD+` | `/GPIO15\HS2_CMD` | `/GPI34\BUT1` |
  | --- | --- | --- | --- | --- |
  | 1.2 mm | 1.4 to 4.7 % | 13.0 % | 11.7 % | 14.1 % |
  | 1.6 mm | 2.0 to 3.5 % | 15.9 % | 13.6 % | 14.6 % |
  | 2.5 mm, as now | 3.0 to 5.6 % | 21.7 % | 16.8 % | 16.9 % |

- When the ground vias of these stretches still counted, they were at 14.1, 10.1 and 14.4 %. That was luck: without these vias, the 3D curve
  only changes by 1.7, 6.5 and 2.8 %.
- A trace that goes from the top into a gap of a supply plane, with ground only on the two outer layers, is like that too. This is the first via
  of `/GPI36\U1RXD`. On a small board, the ground vias hardly change the 3D curve, but it is 17.8 % off without them, and 10.2 % with them.
- A real return via at 2.5 mm may not be worse than none, so it also has to be known what those further off than the assumed one do.
- `GapSolver::solve` in `engine/pcb_impedance/src/plane_gaps.rs` still takes all ground vias that are drilled through both planes, also those
  that don't touch them.
- 3D has coarse cells away from the signal. They can join a ground via to a plane of another net that it goes through 0.2 mm away, which makes
  the via look like a return via. Compare with fine cells around the ground vias too.
- **Done when** a via without return vias is as close to 3D as one with them, and one of the three stretches is a saved 3D curve of `TraceCase`.

### Load of short branches

A branch that is no longer than the pads around it is made of a line, pads and teardrops that are solved one by one. Each shields the others,
and only some of that is counted.

- **To see it:** eight stretches of the Olimex board, in 3D with and without what hangs off the trace. The change in how much of a step comes
  back, added up over time, is the capacitance. Where the curves settle, the solver has 4 to 15 % too much.
  - `/GPIO15\HS2_CMD` around 35.6 mm has 86 fF in stubs, and 3D sees several times that. The reason isn't known: 3D may have copper of the
    net there that isn't in the branch. `/GPIO5\SPI_CS` around 43.4 mm also has too little, by a third.
  - A run has to be long enough. For `/TD+` the 3D curve still rings after 600 ps, so only its first 100 ps can be compared.
- **What isn't right yet:** the line of a branch also counts inside the pad of a via, which has it already. A teardrop at the end of a branch
  can lower the capacitance by 4 %, as the trace in it no longer counts as a line.
- **Done when** a stretch from that list is a saved 3D curve of `TraceCase`, and the reason for `/GPIO15\HS2_CMD` is known.

### Fences and guards

A guard counts as ground by its name alone, also without a single via.

- **Patterns** gets fences: vias of one net in a row, how far apart they are, and which planes they join. **Structures** gets guards, with their
  fence or the reason why they have none. `measure` in `engine/pcb_features/src/cut.rs` then uses that.
- **To check first:** a guard without vias, and one with a few, in 3D. In 2D, the two ends of the range are 5.8 % apart.
- **Done when** a guard without vias has a caveat, and its impedance is close to that in 3D.

### Hatches and uneven planes

- **Elements:** a hatch may be drawn as traces, and not as a zone. `gaps_of` only takes pours for a plane, so it would miss that one. This is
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

- **Should something be ignored by default?** The tolerance is 0, as the score costs more than it saves: each 2D cut is solved twice for it,
  and as many different cuts are left. It pays off where one solve is slow. With 1 %, the largest change on three traces of the
  Olimex board was 0.65 %. *For the first solver that takes minutes.*
- **Where does what is beside a line go?** It could be a list beside `way`, each with its stretch, or be part of a line. A guard can run past
  several lines, which speaks for the list. *For Structures.*
