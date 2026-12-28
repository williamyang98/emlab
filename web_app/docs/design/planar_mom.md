# Hatched Planes in 2D

How the 2D results of a line get a hatched plane, step by step, and how close that is to 3D. A cut through such a line has a
bar in one place and an opening in the next, so no cut shows what the line is like. `engine/planar_mom` looks at the planes
from above instead. It is a planar method of moments (MoM): only the copper has unknowns, and not the space around it.

## In short

The impedance is $Z = \sqrt{L / C}$, so we need to know how much the openings change the capacitance $C$ and the inductance $L$.
2D first solves the line as if its planes were solid. Then a second, *planar* solver looks at the line from above and takes one
period of the hatch, cut into small cells. It finds the charge on the copper, which gives $C$, and the current in it, which
gives $L$. It does this twice, with the openings and with solid planes, and the ratios of the two say what the hatch changes.
The 2D result is scaled by these ratios. A hatch lowers $C$ and raises $L$, which adds 3 to 24 % to $Z$ in the lines below.

This takes 20 to 250 ms, of which about two thirds are for the [loss of the copper](#the-loss-of-the-copper). The 3D runs below
took 10 to 25 s. For 15 lines and modes with thin copper, both say the same about what a hatch adds to the impedance,
[to within 2.1 %](#compared-with-3d).

## Why a hatch raises the impedance

<svg viewBox="0 0 760 389" role="img" aria-label="The return current in a solid plane and in a hatched one, seen from above: straight lines below the trace, and lines that wind around the openings" style="width:100%;max-width:860px;font-family:inherit;font-size:14px">
<defs><clipPath id="hatch-flow"><rect width="339.4" height="315.0"/></clipPath></defs>
<g transform="translate(6 44)"><text x="0" y="-26" style="fill:var(--vp-c-text-1)">Solid plane</text><text x="0" y="-10" style="fill:var(--vp-c-text-2)">The current goes straight back below the trace</text><rect width="339.4" height="315.0" fill="#8a8f98" fill-opacity="0.22"/><path d="M0.0 281.5L339.4 281.5M0.0 233.0L339.4 233.0M0.0 210.9L339.4 210.9M0.0 197.6L339.4 197.6M0.0 188.0L339.4 188.0M0.0 180.2L339.4 180.2M0.0 173.3L339.4 173.3M0.0 166.9L339.4 166.9M0.0 160.6L339.4 160.6M0.0 154.4L339.4 154.4M0.0 148.1L339.4 148.1M0.0 141.7L339.4 141.7M0.0 134.8L339.4 134.8M0.0 127.0L339.4 127.0M0.0 117.4L339.4 117.4M0.0 104.1L339.4 104.1M0.0 82.0L339.4 82.0M0.0 33.5L339.4 33.5" fill="none" stroke="#d08700" stroke-width="1.5" stroke-linejoin="round"/><rect x="0" y="132.0" width="339.4" height="51.0" fill="none" style="stroke:var(--vp-c-text-1)" stroke-width="1.2" stroke-dasharray="6 4"/></g>
<g transform="translate(414.6 44)"><text x="0" y="-26" style="fill:var(--vp-c-text-1)">Hatched plane, 0.2 mm bars and 0.6 mm gaps</text><text x="0" y="-10" style="fill:var(--vp-c-text-2)">It has to go around the openings</text><g clip-path="url(#hatch-flow)"><rect width="339.4" height="315.0" fill="#8a8f98" fill-opacity="0.22"/><path d="M21.2 327.2L84.9 390.8L148.5 327.2L84.9 263.6ZM-63.6 242.4L0.0 306.0L63.6 242.4L0.0 178.7ZM190.9 327.2L254.6 390.8L318.2 327.2L254.6 263.6ZM106.1 242.4L169.7 306.0L233.3 242.4L169.7 178.7ZM21.2 157.5L84.9 221.1L148.5 157.5L84.9 93.9ZM-63.6 72.6L0.0 136.3L63.6 72.6L0.0 9.0ZM275.8 242.4L339.4 306.0L403.1 242.4L339.4 178.7ZM190.9 157.5L254.6 221.1L318.2 157.5L254.6 93.9ZM106.1 72.6L169.7 136.3L233.3 72.6L169.7 9.0ZM21.2 -12.2L84.9 51.4L148.5 -12.2L84.9 -75.8ZM275.8 72.6L339.4 136.3L403.1 72.6L339.4 9.0ZM190.9 -12.2L254.6 51.4L318.2 -12.2L254.6 -75.8Z" style="fill:var(--vp-c-bg)"/><path d="M-4.4 312.1L0.9 312.5L6.2 311.7L11.5 309.8L18.6 306.3L29.2 299.6L60.8 276.8L77.6 266.2L84.0 262.9L87.5 263.6L106.2 275.1L140.8 299.8L152.1 306.9L158.2 309.8L163.5 311.7L168.8 312.5L174.1 312.1L183.0 309.1L191.8 304.3L233.2 275.1L251.9 263.6L255.4 262.9L261.8 266.2L278.6 276.8L308.5 298.3L318.7 305.1L329.7 310.5L333.2 311.7L338.5 312.5M-4.4 301.3L-0.9 304.4L0.9 304.4L2.2 303.3L52.1 254.6L59.2 248.8L62.8 247.6L85.7 248.2L105.2 247.5L108.7 248.0L110.5 248.8L121.1 258.0L165.5 301.6L168.8 304.4L170.6 304.4L179.4 296.3L218.3 258.0L228.9 248.8L230.7 248.0L234.2 247.5L255.4 248.2L274.9 247.5L278.4 248.0L280.2 248.8L285.5 253.0L338.5 304.4M-4.4 182.1L-0.9 179.2L1.4 179.6L46.8 217.5L61.0 227.8L68.1 231.4L73.4 233.3L80.4 234.7L85.7 234.9L92.8 234.1L98.1 232.7L105.2 229.8L110.5 226.7L124.6 216.1L168.3 179.6L170.6 179.2L216.6 217.5L228.9 226.7L236.0 230.6L243.1 233.3L250.1 234.7L255.4 234.9L262.5 234.1L269.6 232.1L274.9 229.8L282.0 225.5L294.3 216.1L338.5 179.2M-4.4 179.6L-0.9 178.0L2.7 178.6L31.7 195.5L60.4 216.7L68.5 222.0L73.4 224.7L78.7 226.7L85.7 227.6L92.8 226.1L101.3 222.0L108.7 217.1L129.9 201.1L140.7 193.7L167.1 178.6L170.6 178.0L180.5 183.1L201.4 195.5L230.2 216.7L238.2 222.0L243.1 224.7L248.4 226.7L255.4 227.6L262.5 226.1L271.4 221.8L279.0 216.7L307.7 195.5L328.6 183.1L338.5 178.0M-4.4 176.0L0.9 175.4L6.2 176.5L16.8 180.2L27.4 184.9L41.6 193.7L73.4 218.7L80.4 222.8L85.7 223.7L89.3 222.8L96.7 218.5L125.7 195.5L139.0 186.7L149.4 181.6L160.0 177.6L167.1 175.6L172.4 175.6L186.5 180.2L200.6 186.8L213.7 195.5L243.1 218.7L250.1 222.8L255.4 223.7L259.0 222.8L266.4 218.5L295.4 195.5L308.5 186.8L324.1 179.6L333.2 176.5L338.5 175.4M-4.4 171.5L4.4 171.5L13.3 173.0L22.1 175.6L30.9 179.7L43.3 188.1L74.1 215.0L80.9 220.3L84.0 221.8L85.7 221.8L87.5 221.1L92.8 217.3L124.6 189.5L133.5 183.0L140.5 178.8L151.1 174.4L161.8 171.9L170.6 171.2L179.4 172.2L186.5 173.9L193.6 176.3L200.4 179.6L205.9 183.0L218.3 192.5L245.9 216.7L251.9 221.1L253.7 221.8L255.4 221.8L258.5 220.3L265.4 215.0L294.3 189.5L306.7 180.7L313.8 177.0L321.3 174.3L329.7 172.2L338.5 171.2M-4.4 166.1L6.2 166.2L16.8 167.6L23.9 169.6L30.9 173.3L43.3 183.0L84.0 220.9L85.7 220.9L88.8 218.5L128.2 181.4L135.2 175.7L142.3 171.2L151.1 167.9L161.8 166.4L174.1 166.1L186.5 167.6L195.3 170.4L200.6 173.3L205.9 177.1L218.3 187.8L250.6 218.5L253.7 220.9L255.4 220.9L296.1 183.0L308.5 173.3L313.8 170.4L320.8 167.9L329.7 166.5L338.5 166.0M-4.4 160.4L18.6 161.1L22.1 162.0L25.6 163.9L38.0 174.9L84.0 219.5L85.7 219.5L87.1 218.5L133.5 173.2L142.3 165.2L145.8 162.8L151.1 161.1L161.8 160.5L179.4 160.5L190.0 161.5L195.3 163.9L200.6 168.3L250.4 216.7L253.7 219.5L255.4 219.5L301.4 174.9L313.8 163.9L317.3 162.0L320.8 161.1L338.5 160.4M-4.4 154.6L18.6 153.9L22.1 153.0L25.6 151.1L38.0 140.1L84.0 95.5L85.7 95.5L87.1 96.5L133.5 141.8L142.3 149.8L145.8 152.2L151.1 153.9L161.8 154.5L179.4 154.5L190.0 153.5L195.3 151.1L200.6 146.7L250.4 98.3L253.7 95.5L255.4 95.5L301.4 140.1L313.8 151.1L317.3 153.0L320.8 153.9L338.5 154.6M-4.4 148.9L6.2 148.8L16.8 147.4L23.9 145.4L30.9 141.7L43.3 132.0L84.0 94.1L85.7 94.1L88.8 96.5L128.2 133.6L135.2 139.3L142.3 143.8L151.1 147.1L161.8 148.6L174.1 148.9L186.5 147.4L195.3 144.6L200.6 141.7L205.9 137.9L218.3 127.2L250.6 96.5L253.7 94.1L255.4 94.1L296.1 132.0L308.5 141.7L313.8 144.6L320.8 147.1L329.7 148.5L338.5 149.0M-4.4 143.5L4.4 143.5L13.3 142.0L22.1 139.4L30.9 135.3L43.3 126.9L74.1 100.0L80.9 94.7L84.0 93.2L85.7 93.2L87.5 93.9L92.8 97.7L124.6 125.5L133.5 132.0L140.5 136.2L151.1 140.6L161.8 143.1L170.6 143.8L179.4 142.8L186.5 141.1L193.6 138.7L200.4 135.4L205.9 132.0L218.3 122.5L245.9 98.3L251.9 93.9L253.7 93.2L255.4 93.2L258.5 94.7L265.4 100.0L294.3 125.5L306.7 134.3L313.8 138.0L321.3 140.7L329.7 142.8L338.5 143.8M-4.4 139.0L0.9 139.6L6.2 138.5L16.8 134.8L27.4 130.1L41.6 121.3L73.4 96.3L80.4 92.2L85.7 91.3L89.3 92.2L96.7 96.5L125.7 119.5L139.0 128.3L149.4 133.4L160.0 137.4L167.1 139.4L172.4 139.4L186.5 134.8L200.6 128.2L213.7 119.5L243.1 96.3L250.1 92.2L255.4 91.3L259.0 92.2L266.4 96.5L295.4 119.5L308.5 128.2L324.1 135.4L333.2 138.5L338.5 139.6M-4.4 135.4L-0.9 137.0L2.7 136.4L31.7 119.5L60.4 98.3L68.5 93.0L73.4 90.3L78.7 88.3L85.7 87.4L92.8 88.9L101.3 93.0L108.7 97.9L129.9 113.9L140.7 121.3L167.1 136.4L170.6 137.0L180.5 131.9L201.4 119.5L230.2 98.3L238.2 93.0L243.1 90.3L248.4 88.3L255.4 87.4L262.5 88.9L271.4 93.2L279.0 98.3L307.7 119.5L328.6 131.9L338.5 137.0M-4.4 132.9L-0.9 135.8L1.4 135.4L46.8 97.5L61.0 87.2L68.1 83.6L73.4 81.7L80.4 80.3L85.7 80.1L92.8 80.9L98.1 82.3L105.2 85.2L110.5 88.3L124.6 98.9L168.3 135.4L170.6 135.8L216.6 97.5L228.9 88.3L236.0 84.4L243.1 81.7L250.1 80.3L255.4 80.1L262.5 80.9L269.6 82.9L274.9 85.2L282.0 89.5L294.3 98.9L338.5 135.8M-4.4 13.7L-0.9 10.6L0.9 10.6L2.2 11.7L52.1 60.4L59.2 66.2L62.8 67.4L85.7 66.8L105.2 67.5L108.7 67.0L110.5 66.2L121.1 57.0L165.5 13.4L168.8 10.6L170.6 10.6L179.4 18.7L218.3 57.0L228.9 66.2L230.7 67.0L234.2 67.5L253.7 66.8L274.9 67.5L278.4 67.0L280.2 66.2L285.5 62.0L338.5 10.6M-4.4 2.9L0.9 2.5L6.2 3.3L11.5 5.2L17.6 8.1L28.9 15.2L63.5 39.9L82.2 51.4L85.7 52.1L92.1 48.8L108.9 38.2L140.5 15.4L151.1 8.7L158.2 5.2L163.5 3.3L168.8 2.5L174.1 2.9L183.0 5.9L191.8 10.7L233.2 39.9L251.9 51.4L255.4 52.1L261.8 48.8L278.6 38.2L308.5 16.7L318.7 9.9L329.7 4.5L333.2 3.3L338.5 2.5" fill="none" stroke="#d08700" stroke-width="1.5" stroke-linejoin="round"/><rect x="0" y="132.0" width="339.4" height="51.0" fill="none" style="stroke:var(--vp-c-text-1)" stroke-width="1.2" stroke-dasharray="6 4"/></g></g>
<line x1="6" y1="377" x2="30" y2="377" stroke="#d08700" stroke-width="2"/><text x="36" y="381" style="fill:var(--vp-c-text-2)">5 % of the current flows between two lines</text>
<line x1="414.6" y1="377" x2="438.6" y2="377" style="stroke:var(--vp-c-text-1)" stroke-width="1.2" stroke-dasharray="6 4"/><text x="444.6" y="381" style="fill:var(--vp-c-text-2)">The trace, 0.2 mm above</text>
</svg>

*The microstrip of the [example](#an-example): 0.34 mm wide, on 0.2 mm of FR-4.*

- **The current takes a longer way.** It can only flow in the bars, further from the trace and in a zigzag. So the
  magnetic field takes up more space, and the inductance $L$ goes up.
- **There is less copper for the electric field to end on.** Above an opening it has to reach a bar at the side or go through to
  what is behind. So the capacitance $C$ goes down.

Both raise the impedance $Z = \sqrt{L / C}$. They almost cancel in the speed of the wave, which depends on $L C$.

**The share of copper doesn't say how much.** With the same share, a fine hatch is much closer to solid than a coarse one, since
the trace is too far away to tell its bars apart.

## Step by step

<!--@include: ../svgs/hatched_planes/steps.svg-->

*The steps for the microstrip of the [example](#an-example). The planes are seen from above, with the edges of the trace dashed.
Stronger blue is more charge, and a tenth of the current flows between two lines.*

1. **Take one period of the hatch.** The hatch repeats along the line, so what happens in one period happens in all of them.
2. **Cut it into cells.** The traces and each hatched plane are flat sheets, seen from above. Each of their cells is copper or
   opening.
3. **Find the charge, for the capacitance.** Put the trace at 1 V and all other copper at 0 V. Then look for the charge on each
   cell that makes these voltages:
   - Start without any charge.
   - Work out the voltage that the charge makes at each cell, and how far it is off on the copper: 1 V on the trace at first.
   - Work out which charge would make up for that error if there were copper everywhere, which is quick. Keep only what is on
     copper.
   - Add as much of it as brings the voltages closest, and repeat with the error that is left. This takes 10 to 30 rounds.

   $C$ is the charge on the trace at the end, divided by the length of the period.
4. **Find the current, for the inductance.** Send 1 A along the trace and back through the planes. The current can only flow in
   copper, and at high frequency it spreads so that no magnetic field goes through the copper. The solver looks for that spread
   in the same way: work out the field that still goes through the copper, correct the current, repeat. $L$ follows from the energy of the magnetic field.
5. **Do steps 3 and 4 again with solid planes**, in cells of the same width.
6. **Scale the 2D result** by what the openings changed:

$$
f_C = \frac{C_\text{hatched}}{C_\text{solid}}, \quad f_L = \frac{L_\text{hatched}}{L_\text{solid}}
\qquad\Rightarrow\qquad
Z = Z_\text{2D} \sqrt{\frac{f_L}{f_C}}, \quad \varepsilon_\text{eff} = \varepsilon_\text{eff, 2D}\, f_C f_L
$$

**Why not use the $C$ and $L$ of the planar solver directly?** Its copper is flat, while 2D knows the thickness of the trace, its
slanted sides and the solder mask. What the planar solver leaves out is nearly the same with and without openings, and so is the
error of its cells. So both drop out of the ratios.

### The charge, round by round

<!--@include: ../svgs/hatched_planes/rounds.svg-->

*The charge of step 3 for the [example](#an-example), on the hatched plane. Round 1 isn't shown, as it adds hardly any charge.*

- **After round 2** there is too little charge. The trace lifts the voltage of the whole plane, where it should be 0 V.
- **Rounds 3 and 4** add charge below the trace and at the edges of the openings. Far from the
  trace there is too much at first, which later rounds take away again.
- **In the last round** all copper has its voltage, and $C$ doesn't change any more.

### Look at it

The 2D Workbench of the Transmission Line page has these steps for a line with a hatched plane. Click one to see what its number
comes from:

| Step | What it shows |
| --- | --- |
| **Solid planes** | The cut across the line with solid planes, which is what a line without a hatch has too |
| **Capacitance** | The charge from above, the voltage that it makes, and how far that is off. A slider goes through the rounds of step 3 |
| **Inductance** | The current from above as lines that wind around the openings, and the magnetic field through them |
| **Hatched planes** | The copper, in the cells of step 2 |

**Hatched** and **Solid** switch between the two solves whose ratio is taken, with the same colours. Python has the same
pictures as arrays: [`hatch_pictures`](../python/designs#hatched-planes).

### An example

A microstrip of 0.34 mm on 0.2 mm of FR-4 with an εr of 4.4, copper of 5 µm, and a hatch at 45° with bars of 0.2 mm and gaps of
0.6 mm:

| | 2D, solid | Factor | 2D, hatched |
| --- | ---: | ---: | ---: |
| $C$ | 114.3 pF/m | × 0.822 | 94.0 pF/m |
| $L$ | 319.7 nH/m | × 1.232 | 393.8 nH/m |
| $Z$ | 52.9 Ω | × 1.224 | 64.7 Ω |
| Effective εr | 3.28 | × 1.013 | 3.33 |

### What the FFT is for

**Only for speed.** It has nothing to do with the frequency of the signal.

In step 3, each round needs the voltage that all charges make together. The charge of a cell raises the voltage around it, and
less so further away. How much depends only on the offset between the two cells, not on where they are on the board. So the
voltage is a blurred picture of the charge, with the same blur everywhere. That needs a uniform grid of cells, like the pixels
of an image. So this grid can't get finer near the copper, as the meshes of the other solvers do.

Adding up what each cell does to each other one would take 160,000 × 160,000 products for a sheet with the most cells. An
FFT is the usual shortcut for a blur:

1. The FFT writes the picture of the charge as a sum of waves, some long and some short.
2. A blur only makes each wave weaker or stronger. So each is multiplied by one number, which depends on its wavelength and the
   layers of the board.
3. Another FFT turns the waves back into a picture: the voltage.

<!--@include: ../svgs/hatched_planes/fft.svg-->

*A cut across the trace of the [example](#an-example), with a solid plane, once the charge is found. "3 per mm" is a wave that
repeats three times in a millimetre.*

With a hatched plane, the waves of the charge on each layer also reach the other one. Then there is a number for each pair of layers.

This gives the same result with about a thousand times less work. Step 4 uses it too, to get the magnetic field from the current.

## The details

The rest of this part is the maths behind the steps, for those who want to check or change the solver.

### Why one period without a frequency is enough

- **The hatch repeats along the line**, and so do the charge and the current. A period is bar and gap together, times
  $\sqrt 2$ at 45°.
- **It is much finer than the wave.** Within a period, all of the line is at nearly the same moment of the wave, so the
  charge can be solved as if it stood still, and the current as if it were steady. This stops being true at about an
  eighth of a wavelength per period, where [3D also stops](./line_page#hatched-planes-in-3d). Above that, the line has no
  single impedance.

A general planar solver (method of moments) also has the frequency, radiation, and vias as currents that go up. A straight
line needs none of these, and without them it is small and fast.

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

The unknown is the charge $q$ of each cell with copper:

- **On copper**, the voltage that all charge makes together has to be the one given.
- **In an opening**, there is no charge, and the voltage is whatever comes out.

A pair is solved once for each trace, which gives a 2 by 2 matrix.

### The current

A steady current doesn't pile up anywhere, so it flows along the contour lines of some hill $\psi$, as in the drawing above.
How steep the hill is says how much flows there. The unknown is the height of that hill at each cell:

- **On copper**, it can have any shape. The right one has no field through the copper, as at high frequency.
- **In an opening**, it is flat, since no current flows there. How high it is stays unknown, as some current may flow all the way
  around the opening.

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

The charge and the current share their code (`solve.rs`). The way to correct a guess is called conjugate gradients. It only needs
to know what a guess leads to, which takes an FFT and one back, so no matrix is stored. If all cells were copper, the answer
would be known at once. Each correction starts from that, so 10 to 30 of them are enough.

<!--@include: ../svgs/hatched_planes/convergence.svg-->

*The [example](#an-example), with the worst voltage of all copper after each round. A solid plane has copper everywhere, so only
the trace is left to find.*

- **All copper can be off by the same voltage** while the search goes on, as nothing holds it at 0 V without a solid plane. In
  round 5 of the example that is 4.4 V. It doesn't change $C$, which only depends on the voltage between the trace and the plane, so the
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

## The loss of the copper

At high frequency the current flows in a thin skin, and each ampere per metre of the surface loses power there. So the loss
is the sum of its square, $\int H^2\, dA$, over both faces of all copper. 2D already gives it for solid planes, as a number of
[squares per metre](./via_25d_solver#loss-in-the-copper). The hatch gives a factor for that number. Only the single or the odd
mode has one, as those are the lines whose loss we show.

**On the faces**, the field follows from the [current](#the-current). What goes through the sheets is known, and between them the field is the slope
of a potential. So each face takes one more FFT.

**At the edges, that sum has no end.** The current of a sheet without thickness grows with $A / \sqrt{x}$ towards an edge, so its
square adds up to a logarithm of the smallest $x$. Real copper has a thickness $t$, and there the current turns the corner.
For a rectangular edge, the loss is the same as if the sheet just stopped a little earlier:

$$
\Delta = \frac{t}{4\pi e^{\pi}} \approx \frac{t}{291}
$$

This follows from the formula for the loss of a wide strip. The cells stop too, about a third of a cell before the edge. So what
is missing is the logarithm between the two, times how strong the edge is:

$$
\frac{E}{\pi} \ln \frac{0.349\, h}{\Delta}, \quad E = \frac{1}{\mu_0} \frac{dL}{dn}
$$

$h$ is the size of a cell, and $dL/dn$ is how much the inductance grows when all edges of a sheet recede. The solver finds it by
moving them half a cell in and out, with the currents of each conductor as they are. The 0.349 is from a microstrip with
copper of 2 µm, compared with the 2D solver for thick copper.

**A hatch loses less than its number of squares suggests.** The impedance is higher as well, so the same power needs less
current. For a microstrip of 0.34 mm on 0.2 mm, with smooth copper of 35 µm at 10 GHz:

| Bars and gaps | Squares per metre | Copper loss |
| --- | ---: | ---: |
| Solid | 2682 | 5.96 dB/m |
| 0.1 and 0.3 mm, 45° | 3508 | 6.99 dB/m |
| 0.2 and 0.3 mm, 45° | 3129 | 6.50 dB/m |
| 0.2 and 0.6 mm, 45° | 3380 | 6.14 dB/m |

**It is a little too high.** Compared with [thick bars in the volume](../validation/lines#hatched-planes), all of the copper loses
1 to 7 % too much. That is because the sides of the bars also carry current, which a flat sheet doesn't know. It is
worst when the bars are hardly wider than the copper is thick: 12 % for bars of 50 µm and copper of 35 µm.

## Compared with 3D

The [3D solver](./line_page#hatched-planes-in-3d) shares nothing with this but the design: it cuts the openings into the copper,
sends a pulse down the line and measures it at two ports. **What it can't tell us is who is right**, as it has an error of its
own, from its cells and ports.

Copper is 5 µm thick here, so that both have nearly the same line. The dielectrics are 0.2 mm thick with an εr of 4.4, and the
3D cells 0.03 or 0.04 mm. All numbers are relative to the same line with solid planes in the same solver.

<svg viewBox="0 0 760 486" role="img" aria-label="How many percent a hatch adds to the impedance of 15 lines and modes, in 2D and in 3D. The two are close for all of them." style="width:100%;max-width:860px;font-family:inherit;font-size:14px">
<circle cx="296" cy="18" r="4" fill="#3b82f6"/><text x="306" y="22" style="fill:var(--vp-c-text-2)">2D with the planar solver</text><circle cx="484" cy="18" r="7.5" fill="#d08700"/><text x="496" y="22" style="fill:var(--vp-c-text-2)">3D</text>
<line x1="290.0" y1="44" x2="290.0" y2="442" style="stroke:var(--vp-c-divider)"/><text x="290.0" y="460" text-anchor="middle" style="fill:var(--vp-c-text-2)">0</text><line x1="363.3" y1="44" x2="363.3" y2="442" style="stroke:var(--vp-c-divider)"/><text x="363.3" y="460" text-anchor="middle" style="fill:var(--vp-c-text-2)">5</text><line x1="436.7" y1="44" x2="436.7" y2="442" style="stroke:var(--vp-c-divider)"/><text x="436.7" y="460" text-anchor="middle" style="fill:var(--vp-c-text-2)">10</text><line x1="510.0" y1="44" x2="510.0" y2="442" style="stroke:var(--vp-c-divider)"/><text x="510.0" y="460" text-anchor="middle" style="fill:var(--vp-c-text-2)">15</text><line x1="583.3" y1="44" x2="583.3" y2="442" style="stroke:var(--vp-c-divider)"/><text x="583.3" y="460" text-anchor="middle" style="fill:var(--vp-c-text-2)">20</text><line x1="656.7" y1="44" x2="656.7" y2="442" style="stroke:var(--vp-c-divider)"/><text x="656.7" y="460" text-anchor="middle" style="fill:var(--vp-c-text-2)">25</text><line x1="730.0" y1="44" x2="730.0" y2="442" style="stroke:var(--vp-c-divider)"/><text x="730.0" y="460" text-anchor="middle" style="fill:var(--vp-c-text-2)">30</text>
<text x="0" y="60" style="fill:var(--vp-c-text-1)" font-weight="600">Single microstrip</text><g><title>45°, 0.2 / 0.6 mm: 2D +22.4 %, 3D +23.1 %</title><rect x="0" y="68" width="760" height="20" fill="transparent"/><text x="12" y="82" style="fill:var(--vp-c-text-2)">45°, 0.2 / 0.6 mm</text><line x1="618.6" y1="78" x2="629.1" y2="78" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="629.1" cy="78" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="618.6" cy="78" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>45°, the same, trace shifted: 2D +19.6 %, 3D +20.2 %</title><rect x="0" y="88" width="760" height="20" fill="transparent"/><text x="12" y="102" style="fill:var(--vp-c-text-2)">45°, the same, trace shifted</text><line x1="576.8" y1="98" x2="585.5" y2="98" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="585.5" cy="98" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="576.8" cy="98" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>45°, 0.1 / 0.3 mm: 2D +11.5 %, 3D +12.3 %</title><rect x="0" y="108" width="760" height="20" fill="transparent"/><text x="12" y="122" style="fill:var(--vp-c-text-2)">45°, 0.1 / 0.3 mm</text><line x1="459.1" y1="118" x2="470.8" y2="118" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="470.8" cy="118" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="459.1" cy="118" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>0°, 0.2 / 0.6 mm, over a bar: 2D +12.8 %, 3D +12.2 %</title><rect x="0" y="128" width="760" height="20" fill="transparent"/><text x="12" y="142" style="fill:var(--vp-c-text-2)">0°, 0.2 / 0.6 mm, over a bar</text><line x1="478.3" y1="138" x2="468.5" y2="138" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="468.5" cy="138" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="478.3" cy="138" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>45°, 0.2 / 0.6 mm, with guards: 2D +14.8 %, 3D +14.3 %</title><rect x="0" y="148" width="760" height="20" fill="transparent"/><text x="12" y="162" style="fill:var(--vp-c-text-2)">45°, 0.2 / 0.6 mm, with guards</text><line x1="507.2" y1="158" x2="499.5" y2="158" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="499.5" cy="158" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="507.2" cy="158" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<text x="0" y="192" style="fill:var(--vp-c-text-1)" font-weight="600">Microstrip pair</text><g><title>0.2 / 0.6 mm, odd: 2D +7.5 %, 3D +7.1 %</title><rect x="0" y="200" width="760" height="20" fill="transparent"/><text x="12" y="214" style="fill:var(--vp-c-text-2)">0.2 / 0.6 mm, odd</text><line x1="399.8" y1="210" x2="393.4" y2="210" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="393.4" cy="210" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="399.8" cy="210" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>0.2 / 0.6 mm, even: 2D +23.6 %, 3D +26.3 %</title><rect x="0" y="220" width="760" height="20" fill="transparent"/><text x="12" y="234" style="fill:var(--vp-c-text-2)">0.2 / 0.6 mm, even</text><line x1="636.5" y1="230" x2="675.9" y2="230" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="675.9" cy="230" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="636.5" cy="230" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>0.1 / 0.3 mm, odd: 2D +5.8 %, 3D +6.5 %</title><rect x="0" y="240" width="760" height="20" fill="transparent"/><text x="12" y="254" style="fill:var(--vp-c-text-2)">0.1 / 0.3 mm, odd</text><line x1="374.5" y1="250" x2="385.8" y2="250" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="385.8" cy="250" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="374.5" cy="250" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>0.1 / 0.3 mm, even: 2D +13.5 %, 3D +14.3 %</title><rect x="0" y="260" width="760" height="20" fill="transparent"/><text x="12" y="274" style="fill:var(--vp-c-text-2)">0.1 / 0.3 mm, even</text><line x1="487.4" y1="270" x2="499.6" y2="270" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="499.6" cy="270" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="487.4" cy="270" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>0.2 / 0.6 mm with guards, odd: 2D +4.9 %, 3D +4.1 %</title><rect x="0" y="280" width="760" height="20" fill="transparent"/><text x="12" y="294" style="fill:var(--vp-c-text-2)">0.2 / 0.6 mm with guards, odd</text><line x1="361.6" y1="290" x2="350.8" y2="290" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="350.8" cy="290" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="361.6" cy="290" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>0.2 / 0.6 mm with guards, even: 2D +17.0 %, 3D +17.5 %</title><rect x="0" y="300" width="760" height="20" fill="transparent"/><text x="12" y="314" style="fill:var(--vp-c-text-2)">0.2 / 0.6 mm with guards, even</text><line x1="539.0" y1="310" x2="547.3" y2="310" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="547.3" cy="310" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="539.0" cy="310" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<text x="0" y="344" style="fill:var(--vp-c-text-1)" font-weight="600">Stripline, 0.2 / 0.6 mm</text><g><title>One plane hatched: 2D +9.0 %, 3D +9.2 %</title><rect x="0" y="352" width="760" height="20" fill="transparent"/><text x="12" y="366" style="fill:var(--vp-c-text-2)">One plane hatched</text><line x1="421.4" y1="362" x2="424.4" y2="362" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="424.4" cy="362" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="421.4" cy="362" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>Both planes hatched: 2D +21.1 %, 3D +23.1 %</title><rect x="0" y="372" width="760" height="20" fill="transparent"/><text x="12" y="386" style="fill:var(--vp-c-text-2)">Both planes hatched</text><line x1="599.5" y1="382" x2="629.5" y2="382" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="629.5" cy="382" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="599.5" cy="382" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>Pair, one plane hatched, odd: 2D +2.7 %, 3D +2.9 %</title><rect x="0" y="392" width="760" height="20" fill="transparent"/><text x="12" y="406" style="fill:var(--vp-c-text-2)">Pair, one plane hatched, odd</text><line x1="330.1" y1="402" x2="331.9" y2="402" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="331.9" cy="402" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="330.1" cy="402" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<g><title>Pair, one plane hatched, even: 2D +9.8 %, 3D +9.8 %</title><rect x="0" y="412" width="760" height="20" fill="transparent"/><text x="12" y="426" style="fill:var(--vp-c-text-2)">Pair, one plane hatched, even</text><line x1="433.5" y1="422" x2="433.3" y2="422" style="stroke:var(--vp-c-text-3)" stroke-width="2"/><circle cx="433.3" cy="422" r="7.5" fill="#d08700" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/><circle cx="433.5" cy="422" r="4" fill="#3b82f6" style="stroke:var(--vp-c-bg)" stroke-width="1.5"/></g>
<text x="510" y="480" text-anchor="middle" style="fill:var(--vp-c-text-2)">What the hatch adds to the impedance (%)</text>
</svg>

*Bars / gaps. Dots on top of each other are equal.*

In percent, with the capacitance and inductance apart:

| Line | C, 2D | C, 3D | L, 2D | L, 3D | Z, 2D | Z, 3D | Z, 2D to 3D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Single microstrip** | | | | | | | |
| 45°, 0.2 / 0.6 mm | −17.8 | −18.4 | +23.2 | +23.7 | +22.4 | +23.1 | −0.6 |
| 45°, the same, trace shifted | −15.6 | −15.9 | +20.6 | +21.3 | +19.6 | +20.2 | −0.5 |
| 45°, 0.1 / 0.3 mm | −10.1 | −10.6 | +11.9 | +12.8 | +11.5 | +12.3 | −0.7 |
| 0°, 0.2 / 0.6 mm, over a bar | −10.4 | −9.9 | +14.1 | +13.4 | +12.8 | +12.2 | +0.6 |
| 45°, 0.2 / 0.6 mm, with guards | −14.2 | −13.9 | +13.2 | +12.5 | +14.8 | +14.3 | +0.5 |
| **Microstrip pair** | | | | | | | |
| 0.2 / 0.6 mm, odd | −7.3 | −7.6 | +7.1 | +5.9 | +7.5 | +7.1 | +0.4 |
| 0.2 / 0.6 mm, even | −17.7 | −19.5 | +25.8 | +28.4 | +23.6 | +26.3 | −2.1 |
| 0.1 / 0.3 mm, odd | −6.0 | −6.9 | +5.2 | +5.6 | +5.8 | +6.5 | −0.7 |
| 0.1 / 0.3 mm, even | −11.3 | −11.9 | +14.1 | +15.1 | +13.5 | +14.3 | −0.7 |
| 0.2 / 0.6 mm with guards, odd | −5.2 | −4.1 | +4.3 | +4.0 | +4.9 | +4.1 | +0.7 |
| 0.2 / 0.6 mm with guards, even | −14.8 | −14.5 | +16.6 | +18.2 | +17.0 | +17.5 | −0.5 |
| **Stripline, 0.2 / 0.6 mm** | | | | | | | |
| One plane hatched | −7.5 | −8.1 | +9.8 | +9.6 | +9.0 | +9.2 | −0.2 |
| Both planes hatched | −15.9 | −17.2 | +23.3 | +25.5 | +21.1 | +23.1 | −1.7 |
| Pair, one plane hatched, odd | −2.4 | −2.6 | +3.0 | +3.1 | +2.7 | +2.9 | −0.1 |
| Pair, one plane hatched, even | −7.9 | −8.3 | +11.0 | +10.5 | +9.8 | +9.8 | +0.0 |

The traces are 0.34 mm wide, or 0.3 mm with guards. Those of pairs are 0.25 mm wide, or 0.22 mm with guards, and 0.2 mm apart.
The striplines are 0.17 mm wide, and 0.13 mm as a pair. Guards are 0.5 mm wide and 0.15 mm away, with a via every 0.5 mm. The
shifted trace is 0.28 mm beside the crossings of the bars.

- **They agree on the reason too, not just on the impedance.** The capacitance and the inductance are each within 2.2 % of
  those in 3D. They come from two separate solves here, and from one wave there.
- **Neither is always higher.** 2D is from 2.1 % below 3D to 0.7 % above it, and within 0.7 % for 13 of the 15.
- **The even mode of the coarse hatch is furthest off**, by 2.1 %. Finer 3D cells bring it closer: with 0.04 mm, 3D has +26.8 %,
  and with 0.03 mm, +26.3 %. The rest seems to be the ports. We think so because a [third solver](../validation/lines#hatched-planes)
  has the capacitance of such a pair to within 0.2 % of the planar one, though over a hatch at 0°.
- **In 3D it matters which plane the ports measure from.** The striplines with one hatched plane are measured from the solid one.
  Measured from the hatched one, the even mode has +13.2 % instead of +9.8 %, though the line is the same.

**With thick copper, 2D is a bit too high.** The planar solver doesn't see the sides of the bars. With copper of 35 µm and solder
mask, the line of the example has 61.3 Ω in 2D and 60.0 Ω in 3D. That is 2.1 % apart, of which 0.5 % are there with a solid
plane too. The other hatches with thick copper, the limits of the tests, and what isn't checked at all are in
[Lines and Pairs](../validation/lines#hatched-planes).

## What it doesn't have

- **Its own loss of the dielectrics.** The loss tangent of the line is that with solid planes. A hatch moves a little of the
  field into the air or out of it, and the loss tangent doesn't follow that. For the two hatches we tried, 3D has a loss
  tangent [less than 1 % away](../validation/lines#loss).
- **The loss of the copper for the even mode**, or without a thickness of the copper. 3D has the latter.
- **The electric field around a hatched plane.** Only the charge and the current on the copper are worked out. The
  [cut across the line](#look-at-it) has solid planes.
- **The sides of thick bars.** With copper of 35 µm, the change from the hatch comes out up to 1.6 % too large.
- **Anything over frequency.** Near the limit of an eighth of a wavelength, 3D is the one to ask.

## In the code

| File | What it has |
| --- | --- |
| `engine/planar_mom/src/line.rs` | `PlanarLine`, its checks, and `HatchEffect`: what comes out |
| `engine/planar_mom/src/layers.rs` | From charge to voltage: what flat layers do to a wave of each length |
| `engine/planar_mom/src/grid.rs` | Step 2: how many cells, and what is copper |
| `engine/planar_mom/src/solve.rs` | Step 3: the charge, and the search that it shares with the current |
| `engine/planar_mom/src/current.rs` | Step 4: the current |
| `engine/planar_mom/src/loss.rs` | The loss of the copper |
| `engine/planar_mom/src/pictures.rs` | The charge after each round and the current, kept to look at |
| `engine/transmission_line_2d/src/hatched.rs` | Step 6: makes the `PlanarLine` of a design, and applies the effect |
| `engine/page_line/src/hatch_view.rs` | The steps and views in the 2D Workbench |
| `web_app/scripts/draw_hatch_figures.py` | Draws the figures of the steps, the rounds and the FFT from the solver. Run it again when that changes |

It runs [as a job](./web_workers) of its own beside those of the fields, so it doesn't hold up the page.
