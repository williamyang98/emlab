# Hatched Planes in 2D

How the 2D results of a line get a hatched plane, step by step, and how close that is to 3D. A cut through such a line has a
bar in one place and an opening in the next, so no cut shows what the line is like. `engine/planar_mom` looks at the planes
from above instead. It is a planar method of moments (MoM): only the copper has unknowns, and not the space around it.
[Where the methods fit in](#where-the-methods-fit-in) says what that does in each step.

## In short

The impedance is $Z = \sqrt{L / C}$, so we need to know how much the openings change the capacitance $C$ and the inductance $L$.
2D first solves the line as if its planes were solid. Then a second, *planar* solver looks at the line from above and takes one
period of the hatch, cut into small cells. It finds the charge on the copper, which gives $C$, and the current in it, which
gives $L$. It does this twice, with the openings and with solid planes, and the ratios of the two say what the hatch changes.
The 2D result is scaled by these ratios. A hatch lowers $C$ and raises $L$, which adds 3 to 23 % to $Z$ in the lines below.

This takes 4 to 30 ms for most lines, and 0.25 s for a pair with guards on a dielectric of 50 µm, which
[several workers share](#on-several-workers). More than half of it is for [what the thickness of the copper does](#the-thickness-of-the-copper)
and [its loss](#the-loss-of-the-copper). A browser needs about twice as long. The 3D runs below took 10 to 25 s. For 15 lines
and modes with thin copper, both say the same about what a hatch adds to the impedance, [to within 2.6 %](#compared-with-3d).

## Why a hatch raises the impedance

- **The current takes a longer way.** It can only flow in the bars, further from the trace and in a zigzag
  (picture 4 [below](#step-by-step)). So the magnetic field takes up more space, and the inductance $L$ goes up.
- **There is less copper for the electric field to end on.** Above an opening it has to reach a bar at the side or go through to
  what is behind. So there is less charge (picture 3), and the capacitance $C$ goes down.

Both raise the impedance $Z = \sqrt{L / C}$. They almost cancel in the speed of the wave, which depends on $L C$.

**The share of copper doesn't say how much.** With the same share, a fine hatch is much closer to solid than a coarse one, since
the trace is too far away to tell its bars apart.

## Step by step

<!--@include: ../../svgs/hatched_planes/steps.svg-->

*The steps for the microstrip of the [example](#an-example): 0.34 mm wide, on 0.2 mm of FR-4, over a hatch with 0.2 mm bars and
0.6 mm gaps. The planes are seen from above, with the edges of the trace dashed.
Stronger blue is more charge, and a tenth of the current flows between two lines.*

### Where the methods fit in

Steps 3 and 4 use three methods together, and each has a job of its own:

| Method | Its job | Where |
| --- | --- | --- |
| **Method of moments** (MoM) | Turns the question into equations: each copper cell has one unknown, and one condition to meet | Sets up steps 3 and 4, on the cells of step 2 |
| **Conjugate gradients** (CG) | Solves these equations in rounds, by correcting a guess | Runs the rounds of steps 3 and 4 |
| **FFT** | Works out fast what a guess leads to | Inside each round |

So the method of moments says *what* to solve, conjugate gradients *how* to get there, and the FFT makes each round quick. Step 5
runs all three again for solid planes. Steps 1 and 6 need none of them.

### Steps 1 and 2: one period, in cells {#one-period-in-cells}

- **Take one period of the hatch.** The hatch repeats along the line, so what happens in one period happens in all of them.
  The solver only needs [half of it](#why-one-period-without-a-frequency-is-enough).
- **Cut it into cells.** The traces and each hatched plane are flat sheets, seen from above. Each of their cells is copper or
  opening. Those with copper get the unknowns of the method of moments.
- **Add the ground that links fence vias.** With vias along the guards, a strip of copper runs along each hatched plane below
  them, over the bars and openings, [as in 3D](./transmission_line#hatched-planes-in-3d). The vias themselves aren't there.

### Step 3: the charge, for the capacitance {#charge-for-the-capacitance}

Put the trace at 1 V and all other copper at 0 V. Which charge on each cell makes these voltages?

**The equations: method of moments.** The unknowns are the charges $q_j$ of the copper cells. Each copper cell $i$ also has one
equation: the voltages that all charges make there have to add up to the one that it should have.

$$
\sum_j G_{ij}\, q_j = V_i
$$

$G_{ij}$ is the voltage that a charge in cell $j$ makes in cell $i$. It has the layers of the board in it, so the space around the
copper needs no cells. The [example](#an-example) has about 2,200 cells with copper on the plane and the trace, so 2,200 equations
with as many unknowns.

**The rounds: conjugate gradients.** Solving the equations directly would take all 2,200 × 2,200 numbers $G_{ij}$, and far more for
larger lines. It is quicker to start with a guess and correct it:

1. Start without any charge.
2. Work out the voltage that the charge makes at each cell, and how far it is off on the copper: 1 V on the trace at first. The
   sum over all cells is done with the [FFT](#what-the-fft-is-for).
3. Work out which charge would make up for that error if there were copper everywhere, which is quick with the FFT too. Keep only
   what is on copper.
4. Mix in some of the correction of the round before, so that this one doesn't undo what is already right. Then add as much of it
   as brings the voltages closest, and go back to 2 with the error that is left. These two choices are what conjugate gradients is
   about.

This takes 10 to 30 rounds.

$C$ is the charge on the trace at the end, divided by the length of the period.

<!--@include: ../../svgs/hatched_planes/rounds.svg-->

*The charge on the hatched plane of the [example](#an-example). Round 1 isn't shown, as it adds hardly any charge.*

- **After round 2** there is too little charge. The trace lifts the voltage of the whole plane, where it should be 0 V.
- **Rounds 3 and 4** add charge below the trace and at the edges of the openings. Far from the trace there is too much at first,
  which later rounds take away again.
- **In the last round** all copper has its voltage, and $C$ doesn't change any more.

#### What the FFT is for

**Only for speed.** It has nothing to do with the frequency of the signal.

In step 3, each round needs the voltage that all charges make together, which is the sum with $G_{ij}$. The charge of a cell raises the voltage around it, and
less so further away. How much depends only on the offset between the two cells, not on where they are on the board. So the
voltage is a blurred picture of the charge, with the same blur everywhere. That needs a uniform grid of cells, like the pixels
of an image. So this grid can't get finer near the copper, as the meshes of the other solvers do.

Adding up what each cell does to each other one would take 160,000 × 160,000 products for a sheet with the most cells. An
FFT is the usual shortcut for a blur:

1. The FFT writes the picture of the charge as a sum of waves, some long and some short.
2. A blur only makes each wave weaker or stronger. So each is multiplied by one number, which depends on its wavelength and the
   layers of the board.
3. Another FFT turns the waves back into a picture: the voltage.

<!--@include: ../../svgs/hatched_planes/fft.svg-->

*A cut across the trace of the [example](#an-example), with a solid plane, once the charge is found. "3 per mm" is a wave that
repeats three times in a millimetre.*

With a hatched plane, the waves of the charge on each layer also reach the other one. Then there is a number for each pair of layers.

This gives the same result with about a thousand times less work. Step 4 uses it too, to get the magnetic field from the current.

### Step 4: the current, for the inductance {#current-for-the-inductance}

Send 1 A along the trace and back through the planes. At high frequency, the current spreads so that no magnetic field goes
through the copper. The same methods find that spread, with the field in place of the voltage.

**The equations: method of moments.** Each copper cell has one unknown again, which says how the current flows there (see
[the current](#the-current)), and one equation: no field goes through it. Each opening has one more unknown, for the current that
flows all the way around it.

**The rounds: conjugate gradients.** The guess and its corrections are now currents:

1. Start with the current all over the plane, but not in the openings.
2. Work out the magnetic field that the current makes with the FFT, and how much of it goes through the copper.
3. Work out which current would take that field away if there were copper everywhere, with the FFT too. Keep only what is on copper.
4. Mix in some of the correction of the round before. Then add as much of it as lowers the energy of the field most, and go back to
   2 with the field that is left.

This also takes 10 to 30 rounds.

$L$ follows from the energy of the magnetic field at the end.

<!--@include: ../../svgs/hatched_planes/current.svg-->

*The current in the hatched plane of the [example](#an-example). The field in the openings isn't shown, as it may stay.*

- **After round 1** the current runs along the edges of all bars, also far from the trace. That is a large loop, so $L$ is much too
  high.
- **Rounds 3 and 5** bring it back below the trace, and the field through the copper fades.
- **In the last round** most of it winds along the openings below the trace. What is left of the field is at the edges of the
  copper, where the cells are too coarse to follow it.

So $C$ comes from below and $L$ from above: with too few rounds, both would give an impedance that is too high.

### Steps 5 and 6: solid planes, and the ratios {#solid-planes-and-the-ratios}

Do steps 3 and 4 again with solid planes, in cells of the same width. Correct all four results for the
[thickness of the copper](#the-thickness-of-the-copper), as the solver only has flat sheets. Then scale the 2D result by what the
openings changed:

$$
f_C = \frac{C_\text{hatched}}{C_\text{solid}}, \quad f_L = \frac{L_\text{hatched}}{L_\text{solid}}
\qquad\Rightarrow\qquad
Z = Z_\text{2D} \sqrt{\frac{f_L}{f_C}}, \quad \varepsilon_\text{eff} = \varepsilon_\text{eff, 2D}\, f_C f_L
$$

**Why not use the $C$ and $L$ of the planar solver directly?** 2D knows the exact shape of the trace, with its slanted sides, and
how the solder mask follows it. What the planar solver leaves out is nearly the same with and without openings, and so is the
error of its cells. So both drop out of the ratios.

#### An example

A microstrip of 0.34 mm on 0.2 mm of FR-4 with an εr of 4.4, copper of 5 µm, and a hatch at 45° with bars of 0.2 mm and gaps of
0.6 mm:

| | 2D, solid | Openings in flat sheets | Thickness of the copper | 2D, hatched |
| --- | ---: | ---: | ---: | ---: |
| $C$ | 114.3 pF/m | × 0.822 | × 1.003 | 94.2 pF/m |
| $L$ | 319.7 nH/m | × 1.232 | × 0.994 | 391.3 nH/m |
| $Z$ | 52.9 Ω | × 1.224 | × 0.996 | 64.4 Ω |
| Effective εr | 3.28 | × 1.013 | × 0.996 | 3.31 |

Copper of 5 µm is thin for this board. With 35 µm, the thickness takes 1.4 % off the impedance.

### Look at it

The 2D Workbench of the Transmission Line page has these steps for a line with a hatched plane. Click one to see what its number
comes from:

| Step | What it shows |
| --- | --- |
| **Solid planes** | The cut across the line with solid planes, which is what a line without a hatch has too |
| **Capacitance** | The charge from above, the voltage that it makes, and how far that is off |
| **Inductance** | The current from above as lines that wind around the openings, and the magnetic field through them |
| **Hatched planes** | The copper, in the cells of step 2 |

**Hatched** and **Solid** switch between the two solves whose ratio is taken, with the same colours. A pair also has **Odd** and
**Even**.

- **Nothing is solved for these views.** The solver keeps its charge and current for both modes, after the last round, and the
  views show them. So a picture is always what its number came from.
- **Only one period is drawn**, in a dashed outline, as that is what the solver has. **Repeat along the line** draws copies of it.
- **The rounds before the last one aren't kept.** The panel beside the picture says how many it took.

Python has the same pictures as arrays: [`results.hatch.pictures`](../../python/designs#hatched-planes).

### From Python

Each step can be taken by itself, and `solve` of `em_lab.transmission_line_2d` gives exactly the same:

| Step | What does it |
| --- | --- |
| The line as flat sheets, as in step 1 | `planar(config)`, or your own `PlanarLine` from `em_lab.planar_mom` |
| Steps 2 to 5 | `PlanarLine.hatch_effect()`. `cell_m` and `width_m` set the cells of step 2 |
| Step 6 | `with_hatches(results, effect)` |

So you can change the copper or the cells in between: see [an example](../../python/designs#hatched-planes).

## The details

The rest of this part is the maths behind the steps, for those who want to check or change the solver.

### Why one period without a frequency is enough

- **The hatch repeats along the line**, and so do the charge and the current. A period is bar and gap together, times
  $\sqrt 2$ at 45°.
- **Half a period has all of it.** Seen from where two bars cross, or from the middle of an opening, a hatch looks the same in
  both directions along the line. So the other half is the mirror image, and along the line the waves of the FFT are only cosines.
  The pictures show the whole period.
- **It is much finer than the wave.** Within a period, all of the line is at nearly the same moment of the wave, so the
  charge can be solved as if it stood still, and the current as if it were steady. This stops being true at about an
  eighth of a wavelength per period, where [3D also stops](./transmission_line#hatched-planes-in-3d). Above that, the line has no
  single impedance.

Planar solvers for whole boards use the method of moments too, but also have the frequency, radiation, and vias as currents that
go up. A straight line needs none of these, and without them the solver is small and fast.

### From charge to voltage

This is about the number that each wave of the [FFT](#what-the-fft-is-for) is multiplied by. It has the dielectrics and the air in
it, so those need no cells, at any thickness.

The formula is simpler the other way around, from voltage to charge. Take a voltage on one sheet that goes up and down like a
wave, and repeats every $2\pi / k$. In flat layers it makes a charge of the same shape on every sheet, only weaker or stronger.
For a layer of thickness $t$ between two sheets with the voltages $\varphi_1$ and $\varphi_2$, the charge on the first is

$$
q_1 = \varepsilon_0 \varepsilon_r k \left( \frac{\varphi_1}{\tanh k t} - \frac{\varphi_2}{\sinh k t} \right)
$$

Open air behind the last layer has $q = \varepsilon_0 k \varphi$. **A short wave hardly reaches the next sheet**, as $\sinh k t$
is large then. That is why a fine hatch is close to solid.

Several layers on top of each other are joined by asking for no charge between them. For all sheets together, this gives a small
matrix for each wavelength, at most 3 by 3 (`layers.rs`):

$$
\mathbf q = \mathbf Y(k)\, \boldsymbol\varphi, \qquad \boldsymbol\varphi = \mathbf Y(k)^{-1} \mathbf q
$$

- **A solid plane isn't a sheet here.** It ends the layers, and what is behind it doesn't matter. What is behind a hatched one
  does, so the whole board is there.
- **Up to three sheets are left**: the traces, and a hatched plane on either side.

### The charge

The unknown of the method of moments is the charge $q$ of each cell with copper:

- **On copper**, the voltage that all charge makes together has to be the one given.
- **In an opening**, there is no charge, and the voltage is whatever comes out.

A pair is solved once for each trace, which gives a 2 by 2 matrix.

### The current

A steady current doesn't pile up anywhere, so it flows along the contour lines of some hill $\psi$, as in picture 4 of the [steps](#step-by-step).
How steep the hill is says how much flows there. The unknown is the height of that hill at each cell:

- **On copper**, it can have any shape. The right one has no field through the copper, as at high frequency.
- **In an opening**, it is flat, since no current flows there. How high it is stays unknown, as some current may flow all the way
  around the opening. A strip that links vias cuts an opening in two, and each part has a height of its own.

**This is nearly the same problem as the charge.** The field through a sheet follows from the hill by the same matrix, with air
in place of every dielectric:

$$
\mathbf B = \mu_0 k^2\, \mathbf Y_\text{air}(k)^{-1} \boldsymbol\psi
$$

The solution is the one with the least energy, and for 1 A that energy is $\tfrac12 L$.

**Guards and planes share the return current in the way that takes the least energy too.** Each gets a pattern of its own, with
the current coming back on one plane. With $s$ for the traces and $g$ for the grounds, the best split leaves

$$
\mathbf L = \mathbf L_{ss} - \mathbf L_{sg} \mathbf L_{gg}^{-1} \mathbf L_{gs}
$$

This takes all grounds as connected. The guards are at ground everywhere, as in all of 2D.

### The search for the solution

The charge and the current share the code of the conjugate gradients (`solve_linear` in `solve.rs`). It never needs the numbers
$G_{ij}$ themselves, only what a guess leads to. That takes an FFT and one back, so no matrix is stored.

- **The first idea for a correction** is the answer that would be right if all cells were copper (a *preconditioner*). That is known
  at once, with another FFT and one back, and it is why 10 to 30 rounds are enough. For the current, it counts cells less that
  are only partly copper, which saves up to 40 % of the rounds. Fine cells on a thin dielectric still take up to 40.
- **The direction** is that idea with some of the one before mixed in. Then each round only improves on the ones before it, and the
  search doesn't zigzag.
- **The search stops** when the error is 0.01 % of what it was at the start. $C$ and $L$ are closer than that, as a small
  error in the charge or the current hardly changes the energy.
- **Some solves are not needed.** If both sides of the line are the same, the second trace of a pair and the second guard have the
  mirror image of what the first has.

<!--@include: ../../svgs/hatched_planes/convergence.svg-->

*The [example](#an-example), with the worst voltage of all copper after each round. A solid plane has copper everywhere, so only
the trace is left to find.*

- **All copper can be off by the same voltage** while the search goes on, as nothing holds it at 0 V without a solid plane. In
  round 5 of the example that is more than 4 V. It doesn't change $C$, which only depends on the voltage between the trace and the plane, so the
  figures and the 2D Workbench leave it out.

- **The cells** are a quarter of the narrowest bar, gap, trace or height, and larger if there would be more than 160,000 on a
  sheet (`grid.rs`).
- **The board is as wide as the field needs**: 15 heights on each side of a microstrip, and at least 3 periods. Less
  between two planes, where the field fades sooner.
- **Cells that are only partly copper count partly.** Otherwise the impedance would jump when an edge gets to the next
  cell, and a search for a size would stop there. The constants for that are at the top of `solve.rs` and `current.rs`.

### Pairs

A pair is split into its modes before the ratios are taken: $C_{11} - C_{12}$ and $L_{11} - L_{12}$ for the odd one, and the sums for
the even one. Each mode has factors of its own.

## The thickness of the copper

Real copper takes up room where flat sheets have a field. **That matters more with a hatch**, as the field goes into the
openings and around the bars. Without a correction, the change from the hatch is too large: by 1 to 3 % with copper of 35 µm on
0.2 mm, and by 4 % with copper of 15 µm on 25 µm of polyimide.

**The sheets are the faces that see each other**, so the distance between trace and plane is right. What is missing is the copper
behind them. So we move the other face of each sheet out by the thickness $t$, and look at the field that was there:

- **The electric field** can't be in the copper. Its charge moves out to the new face, so $C$ grows.
- **The magnetic field** can't be there either, at high frequency. The current moves out with the face, so $L$ falls.

For a small $t$, both changes are twice the energy of the field that was there, per metre of the line and for 1 V and 1 A:

$$
\Delta C = t \int \varepsilon E^2\, dA, \qquad \Delta L = -\mu_0\, t \int H^2\, dA
$$

The integrals are over the outer face of the copper, and the fields on it follow from the charge and the current that are
already known, with one more FFT each. Three things need care:

- **At the edges, the integrals have no end**, as both fields grow with $1 / \sqrt x$ towards an edge without thickness. Real copper
  ends them. For a rectangular edge, the result is the same as if the sheet stopped $t / (4 \pi e)$ earlier. That follows from the
  usual formula for how much wider a strip seems with a thickness.
- **How strong an edge is** says how much $C$ and $L$ change when it moves. So the solver moves the edges of each sheet by half
  a cell, in and out, and searches again. That is most of the extra time.
- **In an opening, less and less field is left the deeper it is.** It fades as $e^{-\pi z / \text{gap}}$ for the magnetic field, and
  $\sqrt 2$ times as fast for the electric one. So bars that are as thick as their openings are wide don't take out more than there is.

**A hatch and a solid plane get the same correction**, and only the ratio of the two is used. So what it does to the trace alone
drops out again, as 2D already has that.

Nothing here is fitted to a hatched line. Two constants are fitted to traces over solid planes: how far before an edge the sums over the
cells stop. The one for the electric field is what makes a thickness change $C$ as much as $L$ in air, as it has to.

**How good it is.** Compared with [thick copper in the volume](../../validation/lines#hatched-planes), the impedance is within 0.5 % for
copper of 35 µm on 0.2 mm, even with bars that are hardly wider than that. The worst that we know is a pair on a flexible board, over the
openings: 2 % too high, instead of 4 %. The traces are 15 µm thick and close to each other there, with no copper below them,
so the change isn't small any more.

## The loss of the copper

At high frequency the current flows in a thin skin, and each ampere per metre of the surface loses power there. So the loss
is the sum of its square, $\int H^2\, dA$, over both faces of all copper. 2D already gives it for solid planes, as a number of
[squares per metre](./via_25d#loss-in-the-copper). The hatch gives a factor for that number. Only the single or the odd
mode has one, as those are the lines whose loss we show.

**On the faces**, the field follows from the [current](#the-current). What goes through the sheets is known, and between them the field is the slope
of a potential. So each face takes one more FFT.

**At the edges, that sum has no end**, as for the [thickness](#the-thickness-of-the-copper). The current of a sheet without thickness
grows with $A / \sqrt{x}$ towards an edge, so its square adds up to a logarithm of the smallest $x$. Real copper has a thickness $t$,
and there the current turns the corner. For a rectangular edge, the loss is the same as if the sheet just stopped a little earlier:

$$
\Delta = \frac{t}{4\pi e^{\pi}} \approx \frac{t}{291}
$$

This follows from the formula for the loss of a wide strip. The cells stop too, about a third of a cell before the edge. So what
is missing is the logarithm between the two, times how strong the edge is:

$$
\frac{E}{\pi} \ln \frac{0.349\, h}{\Delta}, \quad E = \frac{1}{\mu_0} \frac{dL}{dn}
$$

$h$ is the size of a cell, and $dL/dn$ is how much the inductance grows when all edges of a sheet recede. The solver finds it by
moving them half a cell in and out, with the currents of each conductor as they are. Both searches start from the current that is
already known, so they take fewer rounds. The 0.349 is from a microstrip with
copper of 2 µm, compared with the 2D solver for thick copper.

**A hatch loses less than its number of squares suggests.** The impedance is higher as well, so the same power needs less
current. For a microstrip of 0.34 mm on 0.2 mm, with smooth copper of 35 µm at 10 GHz:

| Bars and gaps | Squares per metre | Copper loss |
| --- | ---: | ---: |
| Solid | 2682 | 5.96 dB/m |
| 0.1 and 0.3 mm, 45° | 3508 | 7.10 dB/m |
| 0.2 and 0.3 mm, 45° | 3128 | 6.56 dB/m |
| 0.2 and 0.6 mm, 45° | 3379 | 6.23 dB/m |

**It is a little too high.** Compared with [thick bars in the volume](../../validation/lines#hatched-planes), all of the copper loses
1 to 7 % too much. The sides of the bars also carry current, which leaves less for their edges. The loss takes the current of
flat sheets, and only the [impedance](#the-thickness-of-the-copper) is corrected for that. It is worst when the bars are hardly
wider than the copper is thick: 12 % for bars of 50 µm and copper of 35 µm.

## Compared with 3D

The [3D solver](./transmission_line#hatched-planes-in-3d) shares nothing with this but the design: it cuts the openings into the copper,
sends a pulse down the line and measures it at two ports. **What it can't tell us is who is right**, as it has an error of its
own, from its cells and ports.

Copper is 5 µm thick here, so that both have nearly the same line. The dielectrics are 0.2 mm thick with an εr of 4.4, and the
3D cells 0.03 or 0.04 mm. All numbers are relative to the same line with solid planes in the same solver.

<svg viewBox="0 0 760 486" role="img" aria-label="How many percent a hatch adds to the impedance of 15 lines and modes, in 2D and in 3D. The two are close for all of them." style="width:100%;max-width:860px;font-family:inherit;font-size:14px">
<circle cx="296" cy="18" r="4" fill="#3b82f6"/><text x="306" y="22" style="fill:var(--vp-c-text-2)">2D with the planar solver</text><circle cx="484" cy="18" r="7.5" fill="#d08700"/><text x="496" y="22" style="fill:var(--vp-c-text-2)">3D</text>
<line x1="290.0" y1="44" x2="290.0" y2="442" style="stroke:var(--vp-c-divider)"/><text x="290.0" y="460" text-anchor="middle" style="fill:var(--vp-c-text-2)">0</text><line x1="363.3" y1="44" x2="363.3" y2="442" style="stroke:var(--vp-c-divider)"/><text x="363.3" y="460" text-anchor="middle" style="fill:var(--vp-c-text-2)">5</text><line x1="436.7" y1="44" x2="436.7" y2="442" style="stroke:var(--vp-c-divider)"/><text x="436.7" y="460" text-anchor="middle" style="fill:var(--vp-c-text-2)">10</text><line x1="510.0" y1="44" x2="510.0" y2="442" style="stroke:var(--vp-c-divider)"/><text x="510.0" y="460" text-anchor="middle" style="fill:var(--vp-c-text-2)">15</text><line x1="583.3" y1="44" x2="583.3" y2="442" style="stroke:var(--vp-c-divider)"/><text x="583.3" y="460" text-anchor="middle" style="fill:var(--vp-c-text-2)">20</text><line x1="656.7" y1="44" x2="656.7" y2="442" style="stroke:var(--vp-c-divider)"/><text x="656.7" y="460" text-anchor="middle" style="fill:var(--vp-c-text-2)">25</text><line x1="730.0" y1="44" x2="730.0" y2="442" style="stroke:var(--vp-c-divider)"/><text x="730.0" y="460" text-anchor="middle" style="fill:var(--vp-c-text-2)">30</text>
<text x="0" y="60" style="fill:var(--vp-c-text-1)" font-weight="600">Single microstrip</text><g><title>45°, 0.2 / 0.6 mm: 2D +21.9 %, 3D +23.1 %</title><rect x="0" y="68" width="760" height="20" fill="transparent"/><text x="12" y="82" style="fill:var(--vp-c-text-2)">45°, 0.2 / 0.6 mm</text><line x1="611.2" y1="78" x2="629.1" y2="78" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="629.1" cy="78" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="611.2" cy="78" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>45°, the same, trace shifted: 2D +19.1 %, 3D +20.2 %</title><rect x="0" y="88" width="760" height="20" fill="transparent"/><text x="12" y="102" style="fill:var(--vp-c-text-2)">45°, the same, trace shifted</text><line x1="570.1" y1="98" x2="585.5" y2="98" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="585.5" cy="98" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="570.1" cy="98" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>45°, 0.1 / 0.3 mm: 2D +10.9 %, 3D +12.3 %</title><rect x="0" y="108" width="760" height="20" fill="transparent"/><text x="12" y="122" style="fill:var(--vp-c-text-2)">45°, 0.1 / 0.3 mm</text><line x1="449.9" y1="118" x2="470.8" y2="118" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="470.8" cy="118" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="449.9" cy="118" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>0°, 0.2 / 0.6 mm, over a bar: 2D +12.5 %, 3D +12.2 %</title><rect x="0" y="128" width="760" height="20" fill="transparent"/><text x="12" y="142" style="fill:var(--vp-c-text-2)">0°, 0.2 / 0.6 mm, over a bar</text><line x1="473.3" y1="138" x2="468.5" y2="138" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="468.5" cy="138" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="473.3" cy="138" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>45°, 0.2 / 0.6 mm, with guards: 2D +13.2 %, 3D +13.1 %</title><rect x="0" y="148" width="760" height="20" fill="transparent"/><text x="12" y="162" style="fill:var(--vp-c-text-2)">45°, 0.2 / 0.6 mm, with guards</text><line x1="483.6" y1="158" x2="482.1" y2="158" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="482.1" cy="158" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="483.6" cy="158" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<text x="0" y="192" style="fill:var(--vp-c-text-1)" font-weight="600">Microstrip pair</text><g><title>0.2 / 0.6 mm, odd: 2D +7.3 %, 3D +7.1 %</title><rect x="0" y="200" width="760" height="20" fill="transparent"/><text x="12" y="214" style="fill:var(--vp-c-text-2)">0.2 / 0.6 mm, odd</text><line x1="397.1" y1="210" x2="393.4" y2="210" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="393.4" cy="210" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="397.1" cy="210" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>0.2 / 0.6 mm, even: 2D +23.0 %, 3D +26.3 %</title><rect x="0" y="220" width="760" height="20" fill="transparent"/><text x="12" y="234" style="fill:var(--vp-c-text-2)">0.2 / 0.6 mm, even</text><line x1="627.3" y1="230" x2="675.9" y2="230" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="675.9" cy="230" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="627.3" cy="230" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>0.1 / 0.3 mm, odd: 2D +5.5 %, 3D +6.5 %</title><rect x="0" y="240" width="760" height="20" fill="transparent"/><text x="12" y="254" style="fill:var(--vp-c-text-2)">0.1 / 0.3 mm, odd</text><line x1="370.7" y1="250" x2="385.8" y2="250" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="385.8" cy="250" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="370.7" cy="250" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>0.1 / 0.3 mm, even: 2D +12.7 %, 3D +14.3 %</title><rect x="0" y="260" width="760" height="20" fill="transparent"/><text x="12" y="274" style="fill:var(--vp-c-text-2)">0.1 / 0.3 mm, even</text><line x1="476.3" y1="270" x2="499.6" y2="270" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="499.6" cy="270" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="476.3" cy="270" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>0.2 / 0.6 mm with guards, odd: 2D +4.3 %, 3D +4.8 %</title><rect x="0" y="280" width="760" height="20" fill="transparent"/><text x="12" y="294" style="fill:var(--vp-c-text-2)">0.2 / 0.6 mm with guards, odd</text><line x1="353.1" y1="290" x2="360.5" y2="290" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="360.5" cy="290" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="353.1" cy="290" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>0.2 / 0.6 mm with guards, even: 2D +15.7 %, 3D +18.8 %</title><rect x="0" y="300" width="760" height="20" fill="transparent"/><text x="12" y="314" style="fill:var(--vp-c-text-2)">0.2 / 0.6 mm with guards, even</text><line x1="520.3" y1="310" x2="565.1" y2="310" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="565.1" cy="310" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="520.3" cy="310" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<text x="0" y="344" style="fill:var(--vp-c-text-1)" font-weight="600">Stripline, 0.2 / 0.6 mm</text><g><title>One plane hatched: 2D +9.0 %, 3D +9.2 %</title><rect x="0" y="352" width="760" height="20" fill="transparent"/><text x="12" y="366" style="fill:var(--vp-c-text-2)">One plane hatched</text><line x1="422.0" y1="362" x2="424.4" y2="362" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="424.4" cy="362" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="422.0" cy="362" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>Both planes hatched: 2D +20.8 %, 3D +23.1 %</title><rect x="0" y="372" width="760" height="20" fill="transparent"/><text x="12" y="386" style="fill:var(--vp-c-text-2)">Both planes hatched</text><line x1="595.1" y1="382" x2="629.5" y2="382" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="629.5" cy="382" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="595.1" cy="382" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>Pair, one plane hatched, odd: 2D +2.7 %, 3D +2.9 %</title><rect x="0" y="392" width="760" height="20" fill="transparent"/><text x="12" y="406" style="fill:var(--vp-c-text-2)">Pair, one plane hatched, odd</text><line x1="329.6" y1="402" x2="331.9" y2="402" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="331.9" cy="402" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="329.6" cy="402" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>Pair, one plane hatched, even: 2D +9.8 %, 3D +9.8 %</title><rect x="0" y="412" width="760" height="20" fill="transparent"/><text x="12" y="426" style="fill:var(--vp-c-text-2)">Pair, one plane hatched, even</text><line x1="433.7" y1="422" x2="433.3" y2="422" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="433.3" cy="422" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="433.7" cy="422" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<text x="510" y="480" text-anchor="middle" style="fill:var(--vp-c-text-2)">What the hatch adds to the impedance (%)</text>
</svg>

*Bars / gaps. Dots on top of each other are equal.*

In percent, with the capacitance and inductance apart:

| Line | C, 2D | C, 3D | L, 2D | L, 3D | Z, 2D | Z, 3D | Z, 2D to 3D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Single microstrip** | | | | | | | |
| 45°, 0.2 / 0.6 mm | −17.6 | −18.4 | +22.4 | +23.7 | +21.9 | +23.1 | −1.0 |
| 45°, the same, trace shifted | −15.4 | −15.9 | +19.9 | +21.3 | +19.1 | +20.2 | −1.0 |
| 45°, 0.1 / 0.3 mm | −9.8 | −10.6 | +10.9 | +12.8 | +10.9 | +12.3 | −1.2 |
| 0°, 0.2 / 0.6 mm, over a bar | −10.2 | −9.9 | +13.7 | +13.4 | +12.5 | +12.2 | +0.3 |
| 45°, 0.2 / 0.6 mm, with guards | −13.5 | −13.5 | +10.8 | +10.6 | +13.2 | +13.1 | +0.1 |
| **Microstrip pair** | | | | | | | |
| 0.2 / 0.6 mm, odd | −7.2 | −7.6 | +6.8 | +5.9 | +7.3 | +7.1 | +0.2 |
| 0.2 / 0.6 mm, even | −17.5 | −19.5 | +24.8 | +28.4 | +23.0 | +26.3 | −2.6 |
| 0.1 / 0.3 mm, odd | −5.8 | −6.9 | +4.8 | +5.6 | +5.5 | +6.5 | −1.0 |
| 0.1 / 0.3 mm, even | −11.1 | −11.9 | +13.0 | +15.1 | +12.7 | +14.3 | −1.4 |
| 0.2 / 0.6 mm with guards, odd | −4.7 | −5.1 | +3.7 | +4.2 | +4.3 | +4.8 | −0.5 |
| 0.2 / 0.6 mm with guards, even | −14.1 | −15.9 | +15.1 | +18.6 | +15.7 | +18.8 | −2.6 |
| **Stripline, 0.2 / 0.6 mm** | | | | | | | |
| One plane hatched | −7.6 | −8.1 | +9.8 | +9.6 | +9.0 | +9.2 | −0.2 |
| Both planes hatched | −15.9 | −17.2 | +22.8 | +25.5 | +20.8 | +23.1 | −1.9 |
| Pair, one plane hatched, odd | −2.4 | −2.6 | +2.9 | +3.1 | +2.7 | +2.9 | −0.2 |
| Pair, one plane hatched, even | −8.0 | −8.3 | +11.0 | +10.5 | +9.8 | +9.8 | +0.0 |

The traces are 0.34 mm wide, or 0.3 mm with guards. Those of pairs are 0.25 mm wide, or 0.22 mm with guards, and 0.2 mm apart.
The striplines are 0.17 mm wide, and 0.13 mm as a pair. Guards are 0.5 mm wide and 0.15 mm away, with a via every 0.5 mm. The
shifted trace is 0.28 mm beside the crossings of the bars.

- **They agree on the reason too, not just on the impedance.** The capacitance and the inductance are each within 3 % of
  those in 3D. They come from two separate solves here, and from one wave there.
- **2D is mostly a little lower**, from 2.6 % below 3D to 0.3 % above it, and within 1.2 % for 11 of the 15.
- **Where they differ most, 3D seems to be the one that is off.** Its cells take a hatch for more than it is, and finer ones bring it closer.
  For a trace over the openings of a hatch at 0°, 3D has +31.1 % with cells of 0.04 mm and +29.9 % with 0.028 mm. 2D has
  +28.8 %, and a [third solver](../../validation/lines#hatched-planes) in the volume, without ports, has +28.6 %.
- **The even mode of the coarse hatch is furthest off**, by 2.6 % with and without guards. There too, finer cells help 3D: without
  guards, it has +27.1 % with 0.04 mm, and +26.3 % with 0.03 mm.
- **A fence doesn't close the hatch below the trace.** We used to leave out every opening that a via touched. With the
  guards of the table and the trace shifted by 0.28 mm, that closed all openings below the trace, and 3D gave the same
  impedance as with a solid plane. With the strips, the hatch adds 8.7 % in 3D and 8.5 % in 2D.
- **In 3D it matters which plane the ports measure from.** The striplines with one hatched plane are measured from the solid one.
  Measured from the hatched one, the even mode has +13.2 % instead of +9.8 %, though the line is the same.

**With thick copper, they agree as well.** With copper of 35 µm and solder mask, the line of the example has 60.3 Ω in 2D and
60.0 Ω in 3D. That is 0.5 % apart, as with a solid plane. The other hatches with thick copper, the limits of the tests, and what isn't checked at all are in
[Lines and Pairs](../../validation/lines#hatched-planes).

## What it doesn't have

- **Its own loss of the dielectrics.** The loss tangent of the line is that with solid planes. A hatch moves a little of the
  field into the air or out of it, and the loss tangent doesn't follow that. For the two hatches we tried, 3D has a loss
  tangent [less than 1 % away](../../validation/lines#loss).
- **The loss of the copper for the even mode**, or without a thickness of the copper. 3D has the latter.
- **The electric field around a hatched plane.** Only the charge and the current on the copper are worked out. The
  [cut across the line](#look-at-it) has solid planes.
- **More than a first correction for the thickness.** It is [2 % off](#the-thickness-of-the-copper) for thick traces close to each other,
  over openings on a thin dielectric.
- **Anything over frequency.** Near the limit of an eighth of a wavelength, 3D is the one to ask.

## On several workers

A line runs [as a job](../web_workers) beside those of the fields, so it doesn't hold up the page. One with 20,000 cells or more on
all sheets is cut into jobs that run at the same time:

| Stage | Jobs |
| --- | --- |
| 1 | The charge. The current of the traces. The current of the guards and planes. The line with solid planes |
| 2, once the charge or both currents are there | The [pictures](#look-at-it). What the [thickness](#the-thickness-of-the-copper) and the [loss](#the-loss-of-the-copper) need from them: the faces, and the edges, with two jobs for each sheet. A pair whose sides differ needs four |

`line_hatched/thin_pair_guards` has 80,000 cells. On native it takes 380 ms as one job, and about 250 ms cut up.

- **The result is the same, bit by bit**, as both ways call the same functions. A test compares them.
- **Smaller lines stay one job.** They would also take about half as long with workers to spare. But the page starts stage 2 in its
  next frame, up to 17 ms later, which is more than they save.
- **The page adds up both currents** and sends each job only what it needs, in 7 to 9 ms for a line of this size in the browser.
- **`hatch_effect` itself uses one thread**, also from Python.

## In the code

| File | What it has |
| --- | --- |
| `engine/planar_mom/src/line.rs` | `PlanarLine`, its checks, and `HatchEffect`: what comes out |
| `engine/planar_mom/src/layers.rs` | From charge to voltage: what flat layers do to a wave of each length |
| `engine/planar_mom/src/grid.rs` | Step 2: how many cells, and what is copper |
| `engine/planar_mom/src/solve.rs` | Step 3: the charge, and the search that it shares with the current |
| `engine/planar_mom/src/current.rs` | Step 4: the current |
| `engine/planar_mom/src/surface.rs` | The thickness and the loss of the copper, from the fields on its faces and at its edges |
| `engine/planar_mom/src/parts.rs` | The jobs, and how large a line must be to be cut up |
| `engine/planar_mom/src/pictures.rs` | The charge and the current of both modes, as the result keeps them |
| `engine/transmission_line_2d/src/hatched.rs` | Step 6: makes the `PlanarLine` of a design, and applies the effect |
| `engine/em_lab_py/src/planar_mom.rs` | `em_lab.planar_mom`: the same steps from Python |
| `engine/page_line/src/hatch_view.rs` | The steps and views in the 2D Workbench |
| `web_app/scripts/draw_hatch_figures.py` | Draws the figures of the steps and the FFT from the solver. Run it again when that changes. Those of the rounds were drawn when it still kept each one |

To make it faster, [benchmark](../../guide/benchmark#hatched-planes) the scenarios `line_hatched/thin_pair_guards` and `line_hatched/presets`.
In the browser, the FFTs use the SIMD of WebAssembly, which `.cargo/config.toml` turns on. The benchmarks don't measure that, but
the Profiler of the Transmission Line page does.
