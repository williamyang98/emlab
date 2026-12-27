# Loss in the Dielectric

**An approved plan. It works on the Via page and in Python, but the presets don't have any loss yet.** It gives the
dielectrics of a via the loss that their loss tangent stands for, in the [2.5D solver](../design/via_25d_solver) and in
3D, with the same material in both.

## What you see

The Dielectrics table has a column for it, and picking a material fills it in. An empty field means no loss.

| Layer | Material | Height (mm) | εr | tan δ |
| --- | --- | ---: | ---: | ---: |
| L1 Top Prepreg | FR-4 | 0.20 | 4.40 | 0.020 |
| L3 Core | RO4350B | 1.20 | 3.48 | 0.0037 |

| Material | tan δ at about 10 GHz | From |
| --- | ---: | --- |
| FR-4 | 0.020 | Typical. It is about 0.015 to 0.025 |
| RO4350B | 0.0037 | [Data sheet](https://rogerscorp.com/advanced-electronics-solutions/ro4000-series-laminates/ro4350b-laminates) |
| RO4003C | 0.0027 | [Data sheet](https://www.rogerscorp.com/advanced-electronics-solutions/ro4000-series-laminates/ro4003c-laminates) |
| Megtron 6 | 0.004 | [Data sheet](https://industrial.panasonic.com/ww/products/pt/megtron/megtron6), at 12 GHz |
| Polyimide | 0.003 | [Data sheet](https://insulectro.com/wp-content/uploads/2025/04/Pyralux-AP-Laminate-Data-Sheet-2-25.pdf) of Pyralux AP |
| Solder mask | 0.020 | [Taiyo](https://www.taiyo-hd.co.jp/_cms/wp-content/uploads/2016/02/nepcon2015_8.pdf), for usual ones at 1 GHz |

\|S21\| then falls with frequency, and the TDR curve sinks a little along the traces. For 14 mm of 50 Ω line inside
FR-4 with a loss tangent of 0.02:

| | Loss at 1 / 5 / 10 / 20 / 40 GHz (dB) | TDR near the end |
| --- | --- | ---: |
| No loss, as now | 0 / 0 / 0 / 0 / 0 | 50.0 Ω |
| Loss tangent the same at all frequencies | 0.05 / 0.27 / 0.53 / 1.07 / 2.15 | 49.0 Ω |
| **The material we use** | 0.05 / 0.25 / 0.53 / 1.19 / 1.94 | 49.0 Ω |
| A conductivity instead, right at 20 GHz | 1.03 / 1.07 / 1.07 / 1.07 / 1.06 | 40.9 Ω |

The last row is why the conductivity that the 3D solver already has won't do. It conducts at low frequencies too,
which bends the TDR curve by 9 Ω.

## The material

It has two kinds of charges that follow the field a little late. The
[derivation](../derivations/3d_ec_fdtd#dielectric-loss) has the equations, and `rf_math::dielectric` has the
material, for both solvers.

- **The numbers are the same for every material**, so a difference between the solvers can't come from them.
- **εr and tan δ are exact at 10 GHz.** From 1 to 40 GHz the loss tangent is within 12 % of the given one. That is less
  than FR-4 differs from board to board. Below 1 GHz it goes towards 0, where a via has hardly any loss anyway.
- **εr changes with frequency**, as it has to in any material with loss: for a loss tangent of 0.02 it is 3 % higher at
  1 GHz and 2.4 % lower at 40 GHz.
- **A third term isn't worth it.** It would bring the 12 % down, for 12 more bytes in each cell of the 3D grid.

## In 3D

Each edge gets one new constant, $K$, and two new values to store, and the voltage update gets
[two more sums](../derivations/3d_ec_fdtd#update-equations).

- **The rest of the step stays.** The absorbing boundary only changes the currents that go in, and stays as it is.
- **Cells that are partly copper** divide $K$ by the free part of the edge, like $C$. A capacitor that is added to an
  edge as a part has no loss, so it only goes into $C$.
- **A scene without loss runs the shader of before**, with no more memory, and gives the same numbers to the last bit.
- **The time step stays**, as long as $C_\infty$ isn't less than in vacuum. A loss tangent that breaks this is
  refused. For εr 4.4 the limit is about 0.47.

What it costs, on an RTX 5060 Ti:

| Scene | Longer than without loss |
| --- | ---: |
| Via through a thin board, 0.8 million cells | 1.17 times |
| Coaxial cable, 3.2 million cells | 1.34 times |
| Loss in half of the cells, 4 million | 1.27 times |
| Loss in all of the cells, 4 million | 1.46 times |

**It needs 37 more bytes per cell**, 158 instead of 121, and 7 of the 8 storage buffers that WebGPU guarantees.

`Material` has `loss_tangent`, also in Python, where the array of the cells has one too. It can be combined with the
conductivity. `ViaConfig::build` gives each dielectric of the stackup its own.

## In 2.5D

It works one frequency at a time, so each part only gets a complex value:

| Part | With loss |
| --- | --- |
| Barrel in one dielectric | $Z$ divided by $\sqrt{1 + \tan\delta \cdot s}$, and the wave number times it. Exact |
| Trace | The same, with the loss tangent that the trace as a whole has, as part of its field is in air |
| Pad and edge of a plane | $C$ gets $C_{\text{loss}} \cdot s$ on top |
| Stub | Made of the parts above |
| Bend | None: it is an inductance |
| Leak between the planes | None. The return vias are about 1 mm away, too close for much loss. 3D [agrees](../validation/vias#loss-of-the-dielectric) |

**What a trace or pad has as a whole** is how much its capacitance grows with the εr of each dielectric around it, times
the loss tangent of that dielectric. That is right for any mix of dielectrics, solder mask and air, without a formula
for each. I had planned to solve each cut a second time for it, but the solved field already has the answer:

- **A trace** needs one number. It is the loss tangent of each material, by its share $W_i$ of the energy in the field:
  $\tan\delta = \sum W_i \tan\delta_i / \sum W_i$.
- **The side cut** needs one for each copper layer, so where on the barrel the loss is. The solver keeps the factors of
  its matrix, and with those it takes one more pass.

So **a via with loss takes 1.11 times as long**, not twice as long, and 1.03 times if its traces are new too. Without
loss the results are the same as before to the last bit.

The loss tangent comes from the `StackupLayer`, which already had one. Vias on imported boards are solved without it, see
the decisions below. The values that the circuit shows, such as the capacitance of a pad, are those without loss.

## Steps

Each is one commit.

1. ~~**The material**, and the two updates derived and verified in `proofs/`.~~ Done.
2. ~~**The 3D solver**, with tests against exact answers. Measure the memory and the speed.~~ Done.
3. ~~**The 2.5D solver.** Not in the app yet.~~ Done.
4. ~~**Both on the page.** The column, the values of the materials, `ViaConfig::build`, and Python. Then 2.5D against
   3D, which is the only step with long 3D runs.~~ Done.
5. **The presets and the docs.** The presets get their loss, and this page goes. What stays true moves to the design
   pages.

## How we will know that it is right

| Test | Compared with | Limit |
| --- | --- | --- |
| $s(f)$ | A loss tangent that is the same from 1 to 40 GHz | 12 % |
| Metal box filled with FR-4, 3D: how fast three resonances fade | Exact, from ε at their frequencies | 0.5 %. It is 0.2 % |
| Coaxial cable filled with FR-4, 3D: loss at 5, 10 and 20 GHz | Exact | 3 %. It is 1.2 % |
| Two plates with a source and a load inside the material, 3D: voltage of a constant current | That without loss | 0.5 %. It is below 0.1 % |
| Any scene without loss, 3D | The results of before | None. They are the same |
| Line in one dielectric, 2.5D | Exact | 0.1 %. It is below that at 1, 10 and 40 GHz |
| Traces and pads of two vias, 2.5D: loss | How much their capacitance grows, from solving twice more with other εr | 0.1 % |
| Microstrip, 2.5D: loss | The usual formula for the part of the field in the dielectric | 3 %. It is 1.3 % |
| **Two via presets in FR-4: what the loss takes from \|S21\| at 10 and 20 GHz** | 2.5D and 3D against each other | 6 %. It is up to 4.4 % |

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

If a 3D run with loss had taken more than 1.5 times as long as one without, I would have stopped after step 2. A via
takes 1.17 times as long, and the worst case 1.46 times. So the plan goes on.
