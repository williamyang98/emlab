# Loss in the Dielectric

**An approved plan. Nothing of it is built yet.** It gives the dielectrics of a via the loss that their loss
tangent stands for, in the [2.5D solver](../design/via_25d_solver) and in 3D, with the same material in both.

## What you will see

The Dielectrics table gets a column, and picking a material fills it in. An empty field means no loss.

| Layer | Material | Height (mm) | εr | tan δ |
| --- | --- | ---: | ---: | ---: |
| L1 Top Prepreg | FR-4 | 0.20 | 4.40 | 0.020 |
| L3 Core | RO4350B | 1.20 | 3.48 | 0.0037 |

\|S21\| then falls with frequency, and the TDR curve sinks a little along the traces. For 14 mm of 50 Ω line inside
FR-4 with a loss tangent of 0.02:

| | Loss at 1 / 5 / 10 / 20 / 40 GHz (dB) | TDR near the end |
| --- | --- | ---: |
| No loss, as now | 0 / 0 / 0 / 0 / 0 | 50.0 Ω |
| Loss tangent the same at all frequencies | 0.05 / 0.27 / 0.53 / 1.07 / 2.15 | 49.0 Ω |
| **The model below** | 0.05 / 0.25 / 0.53 / 1.19 / 1.94 | 49.0 Ω |
| A conductivity instead, right at 20 GHz | 1.03 / 1.07 / 1.07 / 1.07 / 1.06 | 40.9 Ω |

The last row is why the conductivity that the 3D solver already has won't do. It conducts at low frequencies too,
which bends the TDR curve by 9 Ω.

## The material

Loss needs a delay: the charges in the material follow the field a little late. We use two such delays (Debye terms):

$$
\begin{aligned}
\varepsilon(f) &= \varepsilon_r \left[ 1 + \tan\delta \cdot s(f) \right] \\
s(f) &= -1.657 + \frac{1.878}{1 + jf / 1.53\,\text{GHz}} + \frac{1.935}{1 + jf / 22.4\,\text{GHz}}
\end{aligned}
$$

- **The numbers are the same for every material**, as the loss tangent only scales $s$. So there is one function for
  both solvers, and a difference between them can't come from the material.
- **εr and tan δ are exact at 10 GHz**, where $s = -j$.
- **From 1 to 40 GHz the loss tangent is within 10 %** of the given one. That is less than FR-4 differs from board to
  board. Below 1 GHz it goes towards 0, where a via has hardly any loss anyway.
- **εr changes with frequency**, as it has to in any material with loss: for a loss tangent of 0.02 it is 3 % higher
  at 1 GHz and 2.4 % lower at 40 GHz.
- **A third term isn't worth it.** It would bring 10 % down further, for 12 more bytes in each cell of the 3D grid.

## In 3D

In the [circuit of an edge](../derivations/3d_ec_fdtd), each term is a resistor and a capacitor in series, next to the
$C$ and $R$ that are there. The edge gets one new constant, $K = \varepsilon_0 \varepsilon_r \tan\delta \, A / d$,
found like $C$ from the cells around it. With $w_p$ and $\tau_p$ of term $p$:

$$
b_p = \frac{\Delta t}{2\tau_p + \Delta t}, \qquad G_p = \frac{w_p K b_p}{\Delta t}, \qquad C_\infty = C - 1.657\,K
$$

$A_0$ and $A_1$ keep their formulas, with $C_\infty$ for $C$ and $\frac{1}{2R} + \sum_p G_p$ for $\frac{1}{2R}$. Each
step is then:

$$
\begin{aligned}
V_n &= A_1 V_{n-1} + A_0 \Big( \bar{I} - \sum I + 2 \sum_p G_p \left( Q_{p,n-1} + b_p V_{n-1} \right) \Big) \\
Q_{p,n} &= (1 - 2 b_p)\, Q_{p,n-1} + 2 b_p (1 - b_p)\, V_{n-1}
\end{aligned}
$$

$Q_p + b_p V$ is the voltage on the capacitor of the term. Storing $Q_p$ has a reason: it only needs the voltage of
the step before. Ports add their current to $V_n$ after this update, so an update that needs $V_n$ would miss it.

- **The rest of the step stays.** The absorbing boundary only changes the currents that go in, and stays as it is.
- **Cells that are partly copper** divide $K$ by the free part of the edge, like $C$. A capacitor that is added to an
  edge as a part has no loss, so it only goes into $C$.
- **It needs 36 more bytes per cell**, about 156 instead of 120, and 7 of the 8 storage buffers that WebGPU
  guarantees.
- **A scene without loss runs the shader of today**, with no more memory, and gives the same numbers to the last bit.
- **The time step stays**, as long as $C_\infty$ isn't less than in vacuum. A loss tangent that breaks this is
  refused. For εr 4.4 the limit is about 0.47.

`Material` gets `loss_tangent`, also in Python. It can be combined with the conductivity.

## In 2.5D

It already works one frequency at a time, so each part only gets a complex value:

| Part | With loss |
| --- | --- |
| Barrel in one dielectric | $Z$ divided by $\sqrt{1 + \tan\delta \cdot s}$, and the wave number times it. Exact |
| Trace | The same, with the loss tangent that the trace as a whole has, as part of its field is in air |
| Pad and edge of a plane | $C$ gets $C_{\text{loss}} \cdot s$ on top |
| Stub | Made of the parts above |
| Bend | None: it is an inductance |
| Leak between the planes | Left out at first. The return vias are about 1 mm away, too close for much loss. Step 4 shows if that holds |

**What a trace or pad has as a whole** comes from solving the same cut again with every εr times $(1 + \tan\delta)$.
How much the capacitance grows is the loss. That is right for any mix of dielectrics, solder mask and air, without a
formula for each. It takes as long as the cut itself, so a via takes up to twice as long, and one without loss isn't
solved again. The traces are kept as they are now.

## Steps

Each is one commit.

1. **The material.** $s(f)$ in `rf_math`, and the two updates derived and verified in `proofs/`.
2. **The 3D solver**, with tests against exact answers. Measure the memory and the speed.
3. **The 2.5D solver.** Not in the app yet.
4. **Both on the page.** The column, the values of the materials, `ViaConfig::build`, and Python. Then 2.5D against
   3D, which is the only step with long 3D runs.
5. **The presets and the docs.** The presets get their loss, and this page goes. What stays true moves to the design
   pages.

## How we will know that it is right

| Test | Compared with | Limit |
| --- | --- | --- |
| $s(f)$ | A loss tangent that is the same from 1 to 40 GHz | 11 % |
| Metal box filled with FR-4, 3D: how fast three resonances fade | Exact, from ε at their frequencies | 0.5 % |
| Coaxial cable filled with FR-4, 3D: loss at 5, 10 and 20 GHz | Exact | 3 % |
| The same cable with a port inside the material, 3D | Its curves stay finite, and the voltage at the end is that without loss | 0.5 % |
| Any scene without loss, 3D | The results of before | None |
| Line in one dielectric, 2.5D | Exact | 0.1 % |
| Microstrip, 2.5D: loss | The usual formula for the part of the field in the dielectric | 3 % |
| **Two via presets in FR-4: what the loss takes from \|S21\| at 10 and 20 GHz** | 2.5D and 3D against each other | 10 % |

The last one compares the difference between a run with loss and one without, as the two solvers already differ a
little without it. The limits are what I expect. They get tightened to just above what is measured.

## Decisions

1. **Should the FR-4 presets have loss?** I suggest yes, in step 5: 0.02 is what a real board has. The curves of the
   presets and some numbers in the docs then change a little. The cases that are compared with someone else's lossless
   results stay without loss.
2. **Vias on imported boards** have a loss tangent from the board's file, but the traces around them have no loss yet.
   I suggest that these vias stay lossless until the traces get theirs, or only a few millimetres of the path would
   have any. That is the item "Losses" of [PCB import](./pcb_import), which gets much smaller with this plan.
3. **Copper stays lossless.** For the same traces it is about 0.3 dB at 20 GHz. In 2.5D it is a formula that can
   follow. In 3D it is a project of its own.

## When to stop

If a 3D run with loss takes more than 1.5 times as long as one without, I stop after step 2 and show the numbers,
before the page depends on it.
