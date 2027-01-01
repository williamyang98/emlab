# 2.5D Current and Heat

How `engine/electrothermal_25d` finds where direct current flows in copper, what it loses there, and how warm that makes everything.
It knows sheets, barrels and materials, but no boards. [Power on a Board](../analysis/board_power) makes its scene from a board, and has how to use it.

## In short

Current and heat follow the same equation. So both become the same thing, a network of resistors, and one solver finds the voltages in one
and the temperatures in the other. They are solved in turn, as warm copper resists more.

```text
ContinuousScene25d ──► DiscreteScene25d ──► SceneSolver25d ──► Solution25d
  shapes in metres       two networks       current ⇄ heat        results
```

**2.5D** means that each layer of copper is a flat sheet, with one voltage and one temperature through its thickness. Barrels and dielectrics
join the sheets. For copper of 35 µm that leaves out very little: heat gets through it a million times more easily than from its surface to the air, and
hardly any copper is narrower than three times that. Through a dielectric of 1.6 mm it is only 20 times, so
[that gets more than one value](#levels-within-a-dielectric).

## The equations

**Current.** In copper of conductivity $\sigma$, the current density is $\mathbf{J} = -\sigma \nabla V$. Over the thickness $t$ of a sheet, that is
$-\sigma t\, \nabla V$ for each metre of width. What flows into a place flows out of it, so if $i$ comes in from outside for each square metre:

$$
-\nabla \cdot (\sigma t\, \nabla V) = i
$$

**Heat.** Fourier's law has the same form, with the temperature in place of the voltage and the thermal conductivity $k$ in place of
$\sigma$. But heat also leaves everywhere on the way. With $T$ as the rise above the air, and $h$ as what the air takes for each square metre and degree:

$$
-\nabla \cdot (k t\, \nabla T) + h\, T = p
$$

**What joins them** is the power $p$ that the current loses in each square metre, and the resistance that grows with the temperature:

$$
p = \sigma t\, |\nabla V|^2, \qquad \sigma(T) = \frac{\sigma_{20}}{1 + \alpha\, (T_\text{air} + T - 20\,°\text{C})}, \qquad \alpha = 0.0039 \text{ /K}
$$

| | Current | Heat |
| --- | --- | --- |
| Found for each cell | Voltage $V$ | Rise above the air $T$ |
| A sheet conducts | $\sigma t$: 2,030 S for 35 µm of copper | $k t$: 0.013 W/K for the copper, and that of the dielectric next to it |
| A sheet covers | One net on one layer | The whole board, if there is a dielectric |
| Joins the sheets | Barrels of the same net, and series resistors | All barrels, and the dielectric everywhere |
| Comes from | Ports | The loss in copper, barrels and resistors, and heat sources |
| Goes to | The other side of the port | The air at the top and the bottom |
| Cells | 0.1 mm, as gaps are narrow | 0.2 mm, as temperature is smoother |

## From shapes to resistors

The sheet is cut into square cells, with a node in the middle of each. Between two nodes next to each other there is one conductance $G$. A strip of
length $l$ and width $w$ has $\sigma t\, w / l$. From one cell to the next, $w$ and $l$ are both the size of the cell, so a whole one has
$G = \sigma t$ whatever its size. For copper of 35 µm, that is a resistor of 0.49 mΩ.

<!--@include: ../../svgs/electrothermal_25d/cells.svg-->

*Two networks as the mesher makes them, with cells of 0.1 mm. The trace is 0.27 mm wide, and the via 0.3 mm. A resistor is drawn thicker the
better it conducts.*

- **The edge of copper rarely is between two cells.** So $G$ is $\sigma t$ times how much of the side between them copper covers, which
  is measured exactly from the shapes. A trace then has its exact resistance at any angle, even if it is narrower than a cell. Counting each cell as
  copper or not was up to 14 % off on a real board.
- **A barrel touches a sheet along its rim.** Current spreads from there evenly, so the voltage falls with the logarithm of the distance. The
  links around it follow that: $G = \sigma t\, \varphi / \ln(r / a)$, from a rim of radius $a$ to a node at the distance $r$, which sees the side of its cell
  at the angle $\varphi$. With straight strips instead, the result would depend on the size of the cells.
- **A barrel is one node on each sheet, and a pad is one for the current**, as solder and the lead of the part carry it across. All pads on one side of a port are
  one node together.
- **Between two sheets, a barrel is one resistor**, with the length and the section of its wall. Solder and a lead in it are side by side
  with the wall (`Barrel::fill`), so their $\sigma A$ add up, and for the heat their $k A$. This takes the whole rim to have one voltage. If all current comes
  from one side, it evens out within about a radius down the hole, which leaves out 0.1 mΩ at each end of a via of 0.3 mm and 0.2 mΩ at one of 1 mm.
- **Narrow gaps can close.** Within a net, a gap has to be wider than 1.42 cells, the diagonal of one. `Mesher25d::bridged_gaps` finds
  those that aren't. Two nets never touch, as each has nodes of its own.

For the heat, copper and dielectric are side by side in each link, so their $k t$ add up. Its cells are larger, so the copper is measured at three
places along each link instead of one.

### Levels within a dielectric

Heat spreads sideways in a dielectric too, but has to go down into it first. If each sheet simply had half of the dielectric next to it, heat could use all of that
at once, and a trace on a bare board was up to 36 % too cool.

So a dielectric that is thick compared with the cells has up to three levels of nodes of its own, without copper. They are closest
together next to the sheets, where the heat of a narrow trace crowds. `Split` shares the thickness out among them. Against 40
even slices, this is within 5 %, or 10 % for a trace as narrow as a cell.

## The matrix

What flows into a node from outside, $I_a$, flows on to its neighbours, or to the air through $G_{a0}$:

$$
\sum_b G_{ab}\, (V_a - V_b) + G_{a0} V_a = I_a
$$

With one such row for each node, this is $A \mathbf{v} = \mathbf{b}$. The diagonal has all that is connected to a node, $A_{aa} = G_{a0} + \sum_b G_{ab}$, and the rest is
$A_{ab} = -G_{ab}$. A node only has a handful of neighbours, so almost all of $A$ is zero. For both solvers, two things about it matter:

- **It is symmetric**, as a resistor is the same from both ends.
- **It is positive definite**, as $\mathbf{v}^T A\, \mathbf{v} = \sum G_{ab} (V_a - V_b)^2 + \sum G_{a0} V_a^2$. For the current, that is the power which
  the network loses at these voltages, and it can't be negative.

It may only be zero if all voltages are. That holds if each connected piece has a way to zero. Heat always has one, through the air.
Current has none, as only differences of voltage matter. So in each piece with a port, one node is set to 0 V and isn't an unknown. Pieces without a port are left out.

[3D & 2D Electrostatic](../../derivations/3d_electrostatic) derives the same kind of matrix from Maxwell's equations.

### Ports with a voltage

A current into a port is a number in $\mathbf{b}$. A voltage between its two sides isn't, as neither side has a known voltage itself. But the
network is linear: results can be added up. So it is solved once for all currents that are given, and once for 1 A through each
port with a voltage. A small dense system then finds how many amps of each give the right voltages, and how far each piece is above 0 V (`ports.rs`).

## Warm copper

The loss warms the copper, which then loses more. `SceneSolver25d` solves current and heat in turn until no place changes by more than 0.05 K.

**The rounds do what a board does.** Take a given current that would make the copper $T_0$ warmer than air of 20 °C, if its resistance stayed the same. Each degree
adds the part $\alpha$ to the loss, so each round changes the temperature by $\alpha T_0$ times as much as the one before. That adds up to

$$
T = T_0\, (1 + \alpha T_0 + (\alpha T_0)^2 + \dots) = \frac{T_0}{1 - \alpha T_0}
$$

as long as $\alpha T_0 < 1$. A $T_0$ of 50 K becomes 62 K. From 254 K on there is no end, on the board as in the rounds. So if
a round changes more than the one before, or something gets above 500 °C, the solver stops and the result has `is_settled: false`.

Only the matrix for the current changes from round to round. That of the heat stays, as $k$ and $h$ are taken to be constant.

## Solving it

A mesh has one pair of networks, whatever solves them. Only this last step is there twice, as a `Method`:

| Method | How | Its cost |
| --- | --- | --- |
| `Direct`, in `engine/sparse_cholesky` | Eliminates one unknown after the other | Exact, and quick for more sources. Time and memory grow faster than the network |
| `Multigrid`, in `engine/multigrid` | Corrects a guess in steps, until it is close enough | In proportion to the network, for each new list of sources |

### Direct

Elimination takes the first equation, solves it for its unknown, and puts that into the others. Written down, that is the Cholesky factorisation
$A = L L^T$ with a triangular $L$. Solving with $L$ is then quick, for any number of sources. As $A$ is positive definite, it never divides by zero, in any order.

**The problem is fill.** Once a node is gone, all its neighbours are connected to each other. So $L$ has many more entries than $A$, and how many
depends on the order. The two networks need different ones:

- **Heat: by place** (`Order::ByPlace`), which is nested dissection. A line of nodes parts the board in two, with all levels above each other going together.
  That line comes last, and each half is parted in the same way. So the halves never fill each other.
- **Current: fewest neighbours first** (`Order::MinimumDegree`). Its sheets only meet at a few barrels, so there is no reason to keep
  them together.

For a network of each kind, with the order of the other one as well:

| Entries of $L$ | By place | Fewest neighbours first |
| --- | ---: | ---: |
| 6 sheets of 250 × 250 cells, joined everywhere | **55 million** | 85 million |
| 4 such sheets, joined in 100 places | 16 million | **9 million** |

**Even the best order isn't enough for a large board.** For a flat network of $N$ unknowns, $L$ has in the order of $N \log N$ entries and takes $N^{1.5}$
operations. Several joined levels make both much larger. And each round with warmer copper needs a new $L$ for the current.

### Multigrid

Start with a guess $\mathbf{v}$. What is left of the sources, $\mathbf{r} = \mathbf{b} - A \mathbf{v}$, can be worked out, and
[the error $\mathbf{e}$ follows from it](../../derivations/3d_electrostatic#transferring-residuals-instead-of-the-approximate-solution) by $A \mathbf{e} = \mathbf{r}$. That is as
hard to solve as before, but now a rough answer is enough, as the next step corrects it again.

**Averaging removes what is rough.** Moving each node towards what its neighbours ask for evens out an error that differs between them. But one that is alike all over
a region looks right to every node in it, and it only changes from the edge inwards, by one cell in each round.

**A smaller network removes what is smooth.** An error that hardly differs between neighbours can be described with fewer nodes. In those, it has fewer cells
to cross, so the same trick works again, on smaller and smaller networks. The last has at most 1,000 unknowns and is solved directly.

<!--@include: ../../svgs/electrothermal_25d/multigrid.svg-->

*The error of a guess for a sheet with a slot, from blue (too low) to red (too high). The last picture has as many rounds of averaging as the second, but with the smaller
network in between.*

**The smaller networks come from the matrix alone.** This is what makes it *algebraic* multigrid, by smoothed aggregation (`coarsen`):

1. Put each node in a group with the neighbours that it has a strong link to.
2. Let each group have one potential. One round of averaging makes the steps between the groups smooth. This gives a matrix $P$, from the potentials of the groups to those
   of the nodes.
3. The smaller network is $P^T A P$. That is the one whose answer leaves the least error of all that $P$ can describe, measured by its power.

A slot stays open, as no link crosses it, and a barrel is a strong link like any other. Cells of twice the size would close the slot instead.

**Conjugate gradients makes it reliable.** The step above isn't perfect, for example at a narrow bridge between two planes. So each correction is only taken as a direction. Conjugate
gradients goes as far along it as lowers the error most, and chooses the directions so that one doesn't undo another. This needs
a symmetric step, which is why there are as many rounds of averaging after the smaller network as before it.

**The number of steps hardly depends on the size.** For a square sheet with 1 A between two points:

| Unknowns | Entries of $L$ for each | Steps of conjugate gradients alone | With multigrid |
| ---: | ---: | ---: | ---: |
| 10,000 | 17 | 560 | 13 |
| 90,000 | 30 | 1,640 | 13 |
| 1,000,000 | 37 | 5,400 | 14 |

Boards with many layers take 30 to 40. Each step costs the same for each unknown, and all smaller networks together only have about a third of the entries of the first.

- **It stops at an error of $10^{-8}$**, compared with the result and measured by power. What is left and the correction for it give a good estimate of that.
- **The smaller networks are in single precision**, which takes half the memory. They only say how to correct. How far off the result is comes from the matrix in
  double precision.
- **Later rounds cost less.** They start from the last result, and keep the smaller networks, as warmer copper hardly changes them.
- **All multigrid solves share one pool of threads**, [apart from that of the jobs](../web_workers#threads-within-a-job). 8 threads are about 3 times as fast as one, as they wait for the memory. However many there are, the
  result is the same to the last bit.

### Choosing between them

Without a choice, each network goes by its own size: multigrid from `MethodChoice::multigrid_from` unknowns on, which is 100,000 unless you set it. At
that size both take about as long on one thread, such as in a browser, and multigrid takes half as long on 8. For a board of 100 × 80 mm with four full
layers, 1.4 million unknowns for the heat and 2.4 million for the current:

| | Direct | Multigrid |
| --- | ---: | ---: |
| All rounds, on 8 threads | 24 s, as it only uses one | 8 s |
| On one thread, as in the browser | 24 s | 19 s |
| Largest memory | 5.5 GB | 1.8 GB |

- **Choose one** with `SceneSolver25d::with_method`, or `PowerConfig::method` for a board. Python has the same as `method`.
- **The result says what was used and why**, in `current_solved_by` and `heat_solved_by`. `DiscreteScene25d::unknowns` tells the sizes beforehand.
- **To compare them**, solve one mesh with each, and take `Solution25d::differences`. Other cells would be another approximation, so it needs the same mesh.

Having two also checks both, as they only share the matrix and how the smallest network is solved. They [find the same](../../validation/power#direct-or-multigrid). Another way to solve it would be one more `Method`.

## What we didn't do

| Alternative | Why not |
| --- | --- |
| Solve in full 3D | Copper has the same voltage and temperature through its thickness, so cells in that direction would find nothing new. What is left is how heat spreads in the dielectric, and a few levels are enough for that |
| Cells of different sizes | Pays off if little of the area needs small cells. On a board there are traces, gaps and vias all over. It may for a large plane with one via |
| Geometric multigrid, with larger and larger cells | They would close gaps and lose narrow traces, where the current can't flow the same way any more |
| Solve on the GPU | Each step would be faster, but the browser and CI need a CPU version anyway |
| Cooling that grows with the temperature | [Not yet](../../todo/board_power). A constant number makes results too warm [above a rise of 30 K](../../validation/power#against-the-charts-of-ipc-2152) |

It also leaves out anything that changes over time, and the heat that leaves at the edges of the board.

## How close it is

| Compared with | Largest difference |
| --- | --- |
| Formula of a straight trace, at any angle and width | 0.1 % |
| Formula of the corner of a trace | 0.5 % |
| Formula of a round contact, from a tenth of a cell to 4 cells in radius | 1.5 % |
| Ports: two supplies on one ground, and pins that share a current, by hand | 0.2 % |
| `em_lab.electrostatic_2d`, for the current between two round spots on a plane | 0.01 % |
| Formula of a cooling fin, for the heat along a board | 4 % |
| Formula of a stripline, for the heat from a trace to the planes around it, with cells of 0.05 mm | 7 % |
| Formula of a bare busbar that heats itself in still air | 0.1 % |

The electrostatic solver is code of its own, but current in a sheet follows the same equation as the field between two conductors. Both
have square cells here, so this finds mistakes in the code rather than errors that all such cells have. Those show when the cells get smaller:
from 0.1 to 0.025 mm the result changes by 0.02 %.

[Validation](../../validation/power) has the comparisons with measured traces and with 3D solvers.
