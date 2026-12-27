# Tuning a Via

How the sizes of a via change what a signal sees, and how to find the ones that reach a goal: by hand, or with the
optimiser in `engine/via_design/src/optimiser.rs`. Both do the same. They look at where the TDR curve is off, and change
the sizes that show there.

The [2.5D solver](./via_25d_solver) explains how the numbers are calculated, and [the Via page](./via_page) the app.
Code that this page describes carries `@design(via_tuning)`.

## The goal

**A flat TDR at the target impedance**, along both traces and over the via. The TDR is the impedance along the path,
over the time that a pulse takes there and back. It is used as the goal because it says where the via is wrong and in
which direction. $S_{11}$ is one number for each frequency, and doesn't say which size to change.

A flat TDR mostly gives a low $S_{11}$ too, but not always:

- **Close to the target, they can disagree.** In the first example [below](#does-3d-agree), the last step halves the
  error of the TDR, and $S_{11}$ gets 3 dB worse. Both are good by then.
- **The TDR doesn't show what is lost.** A stub that resonates, or a signal that leaks out between the planes, can spoil
  $S_{11}$ and $S_{21}$ of a via with a flat TDR. The sizes don't cure that. Drill the stub away, or add return vias.

So check the S-parameters at the end. The app and the optimiser give the worst $S_{11}$ up to half of the highest
frequency, or half of the frequency where the planes start to resonate if that is lower (`s11_limit_ghz`). Nothing here
aims for S-parameters yet: see [Extending it](#extending-it).

## What each size does

<svg viewBox="0 0 780 436" role="img" aria-label="The TDR curve of a 4-layer via above its circuit, with a line from each part to where it shows, and below each part the sizes that move it" style="width:100%;max-width:860px;font-family:inherit;font-size:12px">
<rect x="203" y="22" width="294" height="138" fill="#8a8f98" fill-opacity="0.12"/>
<text x="350" y="16" text-anchor="middle" style="fill:var(--vp-c-text-1)">The via</text>
<text x="116" y="16" text-anchor="middle" style="fill:var(--vp-c-text-2)">In trace</text>
<text x="610" y="16" text-anchor="middle" style="fill:var(--vp-c-text-2)">Out trace</text>
<line x1="30" y1="99" x2="730" y2="99" stroke="var(--vp-c-text-3)" stroke-dasharray="4 4"/>
<text x="34" y="93" text-anchor="start" style="fill:var(--vp-c-text-2)">50 Ω target</text>
<path d="M30 105.1L40 105.8L50 106.7L60 107.8L70 109.1L80 110.6L90 112.3L100 114.3L110 116.5L120 119.0L130 121.6L140 124.4L150 127.2L160 130.1L170 132.8L180 135.4L190 137.8L200 139.7L210 141.2L220 142.1L230 142.4L240 141.9L250 140.6L260 138.5L270 135.6L280 131.8L290 127.2L300 121.8L310 115.7L320 109.1L330 102.1L340 94.8L350 87.5L360 80.3L370 73.5L380 67.3L390 62.0L400 57.7L410 54.5L420 52.6L430 52.1L440 52.8L450 54.8L460 57.9L470 62.0L480 66.9L490 72.3L500 78.1L510 84.0L520 89.9L530 95.7L540 101.0L550 106.0L560 110.5L570 114.4L580 117.7L590 120.5L600 122.7L610 124.4L620 125.7L630 126.4L640 126.8L650 126.8L660 126.5L670 125.9L680 125.1L690 124.2L700 123.0L710 121.8L720 120.4L730 119.0" fill="none" stroke="var(--vp-c-text-1)" stroke-width="2"/>
<text x="228" y="158.4" text-anchor="middle" style="fill:var(--vp-c-text-2)">44.9 Ω</text>
<text x="428" y="44.0" text-anchor="middle" style="fill:var(--vp-c-text-2)">55.5 Ω</text>
<line x1="20" y1="262" x2="760" y2="262" stroke="var(--vp-c-text-3)"/>
<path d="M58 238L58 212L120 119" fill="none" stroke="#3b82f6" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="120" cy="119" r="3.5" fill="#3b82f6"/>
<rect x="28" y="254" width="60" height="16" rx="3" fill="#3b82f6"/>
<text x="58" y="250" text-anchor="middle" style="fill:var(--vp-c-text-2)">50 Ω</text>
<text x="58" y="326" text-anchor="middle" style="fill:var(--vp-c-text-1)">In trace</text>
<text x="58" y="348" text-anchor="middle" style="fill:var(--vp-c-text-2)">W ↓</text>
<text x="58" y="364" text-anchor="middle" style="fill:var(--vp-c-text-2)">S ↑</text>
<path d="M160 258L160 212L293 126" fill="none" stroke="#d6409f" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="293" cy="126" r="3.5" fill="#d6409f"/>
<path d="M160 262V276M149 276H171M149 282H171M160 282V292M152 292H168" fill="none" stroke="#d6409f" stroke-width="2"/>
<text x="160" y="308" text-anchor="middle" style="fill:var(--vp-c-text-2)">53.5 fF</text>
<text x="160" y="326" text-anchor="middle" style="fill:var(--vp-c-text-1)">Pad L0</text>
<text x="160" y="348" text-anchor="middle" style="fill:var(--vp-c-text-2)">Dp ↓</text>
<text x="160" y="364" text-anchor="middle" style="fill:var(--vp-c-text-2)">Da ↑</text>
<path d="M206 262a6 6 0 0 1 12 0a6 6 0 0 1 12 0" fill="none" stroke="#d08700" stroke-width="2.5"/>
<text x="218" y="250" text-anchor="middle" style="fill:var(--vp-c-text-2)">15 pH</text>
<path d="M272 238L272 212L276 133" fill="none" stroke="#22a35a" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="276" cy="133" r="3.5" fill="#22a35a"/>
<rect x="255" y="254" width="34" height="16" rx="3" fill="#22a35a"/>
<text x="272" y="250" text-anchor="middle" style="fill:var(--vp-c-text-2)">71 Ω</text>
<path d="M330 258L330 212L333 100" fill="none" stroke="#d6409f" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="333" cy="100" r="3.5" fill="#d6409f"/>
<path d="M330 262V276M319 276H341M319 282H341M330 282V292M322 292H338" fill="none" stroke="#d6409f" stroke-width="2"/>
<text x="330" y="308" text-anchor="middle" style="fill:var(--vp-c-text-2)">39.2 fF</text>
<text x="330" y="326" text-anchor="middle" style="fill:var(--vp-c-text-1)">Plane L2</text>
<text x="330" y="348" text-anchor="middle" style="fill:var(--vp-c-text-2)">Da ↑</text>
<text x="330" y="364" text-anchor="middle" style="fill:var(--vp-c-text-2)">Dd ↓</text>
<path d="M412 238L412 212L408 55" fill="none" stroke="#22a35a" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="408" cy="55" r="3.5" fill="#22a35a"/>
<rect x="375" y="254" width="74" height="16" rx="3" fill="#22a35a"/>
<text x="412" y="250" text-anchor="middle" style="fill:var(--vp-c-text-2)">71 Ω, leak</text>
<text x="412" y="326" text-anchor="middle" style="fill:var(--vp-c-text-1)">Barrel</text>
<text x="412" y="348" text-anchor="middle" style="fill:var(--vp-c-text-2)">Rc ↑</text>
<text x="412" y="364" text-anchor="middle" style="fill:var(--vp-c-text-2)">P ↑</text>
<text x="412" y="380" text-anchor="middle" style="fill:var(--vp-c-text-2)">Dd ↓</text>
<path d="M494 258L494 212L497 76" fill="none" stroke="#d6409f" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="497" cy="76" r="3.5" fill="#d6409f"/>
<path d="M494 262V276M483 276H505M483 282H505M494 282V292M486 292H502" fill="none" stroke="#d6409f" stroke-width="2"/>
<text x="494" y="308" text-anchor="middle" style="fill:var(--vp-c-text-2)">38.1 fF</text>
<text x="494" y="326" text-anchor="middle" style="fill:var(--vp-c-text-1)">Plane L4</text>
<text x="494" y="348" text-anchor="middle" style="fill:var(--vp-c-text-2)">Da2 ↑</text>
<text x="494" y="364" text-anchor="middle" style="fill:var(--vp-c-text-2)">Dd ↓</text>
<path d="M552 238L552 212L496 76" fill="none" stroke="#22a35a" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="496" cy="76" r="3.5" fill="#22a35a"/>
<rect x="535" y="254" width="34" height="16" rx="3" fill="#22a35a"/>
<text x="552" y="250" text-anchor="middle" style="fill:var(--vp-c-text-2)">71 Ω</text>
<path d="M590 262a6 6 0 0 1 12 0a6 6 0 0 1 12 0" fill="none" stroke="#d08700" stroke-width="2.5"/>
<text x="602" y="250" text-anchor="middle" style="fill:var(--vp-c-text-2)">15 pH</text>
<path d="M654 258L654 212L553 107" fill="none" stroke="#d6409f" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="553" cy="107" r="3.5" fill="#d6409f"/>
<path d="M654 262V276M643 276H665M643 282H665M654 282V292M646 292H662" fill="none" stroke="#d6409f" stroke-width="2"/>
<text x="654" y="308" text-anchor="middle" style="fill:var(--vp-c-text-2)">51.1 fF</text>
<text x="654" y="326" text-anchor="middle" style="fill:var(--vp-c-text-1)">Pad L6</text>
<text x="654" y="348" text-anchor="middle" style="fill:var(--vp-c-text-2)">Dp ↓</text>
<text x="654" y="364" text-anchor="middle" style="fill:var(--vp-c-text-2)">Da2 ↑</text>
<path d="M724 238L724 212L660 127" fill="none" stroke="#3b82f6" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="660" cy="127" r="3.5" fill="#3b82f6"/>
<rect x="694" y="254" width="60" height="16" rx="3" fill="#3b82f6"/>
<text x="724" y="250" text-anchor="middle" style="fill:var(--vp-c-text-2)">50 Ω</text>
<text x="724" y="326" text-anchor="middle" style="fill:var(--vp-c-text-1)">Out trace</text>
<text x="724" y="348" text-anchor="middle" style="fill:var(--vp-c-text-2)">W ↓</text>
<text x="724" y="364" text-anchor="middle" style="fill:var(--vp-c-text-2)">S ↑</text>
<text x="20" y="402" text-anchor="start" style="fill:var(--vp-c-text-2)">Below each part: the sizes that move it. ↑ lifts the TDR there when the size grows, ↓ lowers it.</text>
<rect x="20" y="414" width="11" height="11" rx="2" fill="#3b82f6"/>
<text x="37" y="424" text-anchor="start" style="fill:var(--vp-c-text-2)">Trace solve</text>
<rect x="130" y="414" width="11" height="11" rx="2" fill="#d6409f"/>
<text x="147" y="424" text-anchor="start" style="fill:var(--vp-c-text-2)">Side solve</text>
<rect x="236" y="414" width="11" height="11" rx="2" fill="#22a35a"/>
<text x="253" y="424" text-anchor="start" style="fill:var(--vp-c-text-2)">Core solve</text>
<rect x="344" y="414" width="11" height="11" rx="2" fill="#d08700"/>
<text x="361" y="424" text-anchor="start" style="fill:var(--vp-c-text-2)">Bend formula</text>
</svg>

This is the preset "4-layer, through-hole", in FR-4 with a loss tangent of 0.02. Each line goes from a part of the
circuit to where the TDR changes most if that part does. `P` and `S` are only in pairs.

### Where a part shows

- **A part shows later than it is.** The edge of the test pulse is about as long as the via, so the parts blur into each
  other. The first pad shows 30 % of the way through the via, and the last one just after its end.
- **A stub shows last**, over the out trace, although it hangs off the end of the via. If it is long, it rings: the
  curve goes down and up again there, and every change of the stub does too.
- **The bends hardly matter.** 10 % more inductance is 0.05 to 0.22 Ω.

### The sizes

Each size was made 10 % larger, one at a time, on all ten presets in 2.5D. The change is that of the TDR where it is
largest. The last column says whether the optimiser tunes the size if you don't choose.

| Size | When it grows | Mostly moves | Where it shows | By default |
| --- | --- | --- | --- | --- |
| Trace width `W` | −1.6 to −4.1 Ω | The trace | Along that trace | Tuned |
| Trace gap `S` of a pair | +1.8 to +2.6 Ω | The trace | Along the traces | Not tuned: the width is |
| Pad `Dp` | −1.0 to −3.0 Ω, −6.9 Ω if it is very large | The pads | The start and end of the via | Not tuned: fabs use the smallest pad that they can |
| Pad of one layer | Its share of `Dp` | That pad | The via near that layer | Not tuned: each costs a run |
| Antipad `Da` | +0.6 to +1.9 Ω | The planes, and the pads next to them | All of the via | Tuned, if the drill passes a plane |
| Exit antipad `Da2` | +0.3 to +1.2 Ω | The planes and the pad at the exit | The end of the via | Tuned, if the two ends differ |
| Antipad of one layer | Its share of `Da` | That plane, and a pad next to it | The via near that layer | Not tuned: each costs a run |
| Return via distance `Rc` | +0.5 to +2.4 Ω | The barrel | The end of the via. The middle for pairs | Tuned |
| Pair pitch `P` | +2.4 to +3.0 Ω | The barrel | The middle of the via | Tuned |
| Drill `Dd` | −0.4 to −4.2 Ω | The barrel, and the planes | The middle of the via | Not tuned: fabs have few drills |
| Return via drill `Dr` | −0.2 to −0.8 Ω | The barrel | As `Rc` | Not tuned, as `Dd` |
| Height `H` of a dielectric | Either way | The barrel, the pads and the traces | The via there, and its traces | Not tuned: it changes the whole board |

- **`Da` is that of every plane without an antipad of its own**, and `Dp` that of every pad without a size of its own.
  `Da2` is worth a size of its own where the ends differ, as from a top trace to an inner one. An inner pad between two
  planes has 2 to 3 times the capacitance of one on top.
- **The gap only works if the width stays.** An automatic width follows the gap and undoes it.
- **Heights have no simple rule**, as automatic traces are fitted to them again.
- **Some sizes do nearly the same.** A smaller pad and a larger antipad both take capacitance away. Pick the one that
  your fab allows, and don't move them against each other.
- **Drills come last.** A thin drill has a limit on the thickness of the board. Round the result to one that the fab
  has.

The rules of the last column are in `ViaOptimiseSpec::feed_params` and `body_params`, and the names and limits of the
sizes in `engine/via_design/src/search.rs`.

## Tuning by hand

First look at where the curve is off, then change one size and look again.

| The TDR | Because | Change |
| --- | --- | --- |
| Is flat along a trace, but off the target | The trace has the wrong width | `W` or `S` of that trace. Do this first: the via is read next to it |
| Dips at the start of the via | The first pad and plane have too much capacitance | Smaller `Dp`, or a larger antipad on the first planes |
| Dips at the end of the via, or just after | The same at the exit, more so between two planes | Larger `Da2`, or smaller `Dp` |
| Is low all through the via | Capacitance everywhere, or a barrel that is too low | Larger `Da` and smaller `Dp`. Then larger `P` for a pair, or larger `Rc` |
| Has a hump in the middle or late in the via | The barrel is above the target | Smaller `Rc` or more return vias, or smaller `P` for a pair |
| Dips and then has a hump | Both: the pads are too low, and the barrel is too high | Smaller `Rc` first, then smaller `Dp`. Larger `Da` would lift the hump too |
| Dips deeply over the out trace, and swings | A long stub | Drill it away, or leave on a lower layer. The other sizes make up for very little of it |
| Is flat, but $S_{11}$ or $S_{21}$ is bad | A stub that resonates, or a signal that leaks out between the planes | Drill the stub away, or add return vias |

- **Higher isn't always better.** A larger `Rc` lifts the barrel. Where that is above the target already, both the hump
  and $S_{11}$ get worse.
- **More return vias do two things.** They lower the barrel, and keep the signal from leaking out between the planes. On
  the 4-layer preset, four instead of two take the hump from 56 to 51 Ω, and the loss at 20 GHz from 40 to 26 % of the
  energy (2.5D). Most of what is left is the loss of the FR-4.

**In the app**, the 2.5D Workbench shows the circuit of your via. Click a part to see which sizes move it, by how much,
and where it shows in the TDR.

**With a script**, `measure_effects` in `engine/via_25d/src/effects.rs` makes the table of the sizes for any via, in one
or two seconds. It also says which part of the circuit each size moves, and how much of the change is due to that part.
[In Python](../python/designs.md#tuning-a-via-by-hand) there is an example that prints this, and one that tunes a via
with it.

### Does 3D agree?

Yes on which way each size goes, and nearly always on where. This is the largest change of the TDR with each size 20 %
larger, in Ω, in 2.5D and then in 3D with cells of 0.05 mm. It was measured without loss in the FR-4. With it, the
sizes do about 7 % less in 2.5D:

| Size | 4-layer | 4-layer pair | Top to inner | With a stub |
| --- | --- | --- | --- | --- |
| `W` of the entry trace | −4.7, −4.0 | −7.7, −6.9 | −4.7, −4.4 | |
| `S` | | +3.4, +3.5 | | |
| `Dp` | −2.6, −2.6 | −5.1, −5.2 | −3.0, −3.1 | −7.1, −5.9 |
| `Da` | +1.9, +3.0 | +2.5, +3.3 | +1.7, +2.9 | +3.7, +4.2 |
| `Da2` | +1.1, +2.5 | +2.2, +3.1 | +0.5, +1.6 | |
| `Rc` | +4.3, +2.6 | +1.4, +1.2 | +4.0, +2.6 | +3.8, +3.4 |
| `P` | | +5.0, +4.9 | | |

- **Antipads do more in 3D**, up to three times as much at the exit. **`Rc` does less** for a single via, about 60 %. So
  after tuning in 2.5D, expect to need less change of the antipads and more of `Rc`.
- **The pad of one layer** does the same in both, at the same time. 20 % larger, one pad lowers the TDR by 2.0 to 2.9 Ω
  in 2.5D and by 2.2 to 3.3 Ω in 3D, on the 4-layer via and the one from top to inner.
- **The drill** was checked from 0.20 to 0.46 mm on the 4-layer via: −19.7 Ω in 2.5D and −19.2 Ω in 3D, in the middle.
  The grid in 3D is the same for each drill, so the traces read the same to within 0.01 Ω.

Following the table by hand also works in 3D. The numbers are how far the TDR is off the target over the via (RMS),
again without loss:

| Via | The TDR | Changes | Off by | $S_{11}$ up to 15 GHz |
| --- | --- | --- | --- | --- |
| 4-layer | A dip, then a hump | `Rc` 1.0 → 0.85 mm, then `Dp` 0.6 → 0.5 mm | 1.9 → 1.9 → 1.0 Ω | −23 → −29 → −23 dB |
| 4-layer pair | Low all through | `Dp` 0.6 → 0.5 mm and `Da` 1.0 → 1.2 mm, then `P` 1.0 → 1.1 mm | 10.2 → 5.0 → 2.6 Ω | −16 → −21 → −24 dB |

## The optimiser

Given a via and a target impedance, it solves a short series of designs and returns the best one. In 3D each of them
takes tens of seconds to minutes, so the aim is **few runs**: typically 5 to 10, not hundreds. It gets by with that
because a run gives the whole TDR curve, so one run can correct every size at once.

It tunes sizes only. It never changes the materials, the layers that the via connects, the number or angles of the
return vias, the fence, the pour or the lengths of the traces.

### In 2.5D and in 3D

The same optimiser runs on both solvers. `ViaOptimiseSpec::solver` says which, and that decides these things:

| | 2.5D | 3D |
| --- | --- | --- |
| **First guess** | None: it is what makes the guess for 3D | From a fit of the via body in 2.5D |
| **Finer-mesh check at the end** | None | If asked for |
| **Smallest useful change** (`RunRules`) | Smaller, as its results hardly depend on where the cells are | Larger, to stand clear of the noise from remeshing |
| **Use of a run** (`RunRules::is_slow`) | A run is quick, so steps grow again after one that helped | A run is slow, so the core's 2D model sizes the first probes, and steps stay short after one that didn't help |

The rest is shared, so the scores of both mean the same. A change of the rules for 2.5D also moves where 3D starts. On
cells of 0.1 mm, a start that differed by 2 % once ended at 1.9 Ω instead of 0.6 Ω, so run the slow tests after one.

### How it reads the curve

`ViaConfig::tdr_path` splits the path into five sections, and `ViaConfig::transitions` gives the six times at which the
curve passes from one to the next:

```text
 Z
 │  entry trace     ┊ entry  ┊ via core ┊ exit   ┊    exit trace
 │──────────────────┊─╮      ┊          ┊      ╭─┊──────────────────  target
 │                  ┊ ╰╮   ╭─┊──────────┊─╮   ╭╯ ┊
 │                  ┊  ╰───╯ ┊          ┊ ╰───╯  ┊
 │  ◄─ median ─►    ┊  pad   ┊          ┊  pad   ┊     ◄─ median ─►
 └──┬───────────────┬────────┬──────────┬────────┬───────────────┬──► round trip time
   t[0]            t[1]     t[2]       t[3]     t[4]            t[5]
                 ◄─margin┼──── via window ────┼margin─►
```

They follow the signal's copper, so every via has all five, whatever planes it crosses. The dogbone of a pair counts to
the pad. A stub has no section, as it hangs off the path.

- **The traces are long**, so each is read on its own: the median over the middle of its section.
- **The via is short**, and its parts blur into each other. So the whole **via window**, with one pulse edge (`margin`)
  either side, is fitted as a curve.
- **Near its ends, the window still sees the traces.** `TdrWindow::line_shares` estimates how much of each sample
  belongs to a trace, and that share of the trace's error is taken out before the via is fitted.

### Why everything is tuned at once

| Way | Why not, or why |
| --- | --- |
| One section after another | The blurred sections can't be read separately. Moving the antipad also shifts the best distance of the return vias, so each pass would undo part of the last one |
| One number, such as the worst $S_{11}$, with a general optimiser | It needs many more runs, as one number doesn't say which size to move |
| **The curve, all at once** | The curve has about as much information as there are sizes. The traces barely affect the via window once their share is removed, so **the same run** serves both |

So there are two loops that share their runs: a simple correction for each trace, and a curve fit for the via.

### Traces

Each run gives `measured / formula` for each trace. The trace is set to the width or gap at which the formula, corrected
by that ratio, gives the target. One correction is normally enough.

- **The exit trace is read through the via**, and a via that loses energy can shift that by 10 % or more. So when both
  traces are the same kind of line, the entry reading sets both (`ViaOptimisePoint::line_ohms`). The score still uses
  what was read at both ends, and `caveats` explains a difference.
- **Each trace keeps its best value**, also from a run that wasn't the best for the via (`best_trace`).
- **It is left alone** when it is within `FEED_DEADBAND` of the target, or when the last correction didn't halve its
  error. On a coarse mesh, chasing that wastes runs.
- **Each trace is tuned by its width or its gap**, as both set the same impedance. If a gap is tuned, both ends get one
  of their own first, so an exit gap that isn't ticked doesn't follow the entry's.
- **Heights move the traces too** (`ViaOptimiseSpec::moves_traces`). Every step fits the tuned traces to the new heights
  (`with_traces_of`), and automatic widths are solved again. A width that was set by hand stays, so its error counts in
  the fit of the height.

### Via body

The fit is a Gauss–Newton method with limits, in `optimiser/fit.rs`:

1. A **probe** per size moves only that one, and the change of the curve is its column of the Jacobian.
2. A **refinement** solves for the step in all sizes together that should flatten the window best, within their ranges
   and the trust region (`MAX_STEP` at first).
3. The curve that comes back also corrects the Jacobian (a Broyden update), so no size is probed twice.

Every size is used as a relative change, so large and small ones weigh the same. `DAMPING` keeps the fit from pushing
two sizes that do nearly the same far in opposite directions for almost no gain.

### Stages

| Stage | Design | Purpose |
| --- | --- | --- |
| **Original** | As given | What every result is compared with. It can win, unless it is outside the ranges |
| **Warm start** | Traces and body solved in 2.5D (`via_25d::start_optimiser`), or 2D traces and a model of the core if that fails | Only in 3D. Covers most of the distance for one run. Left out if it is the same as the original |
| **Probe**, one per size | The best so far, with one size moved | Measures what the size does. It steps the way that should help. A size at both of its limits has none |
| **Refine** | The best so far, with every size moved | Closes in on the target |
| **Confirm** | The best, on a finer mesh | Only in 3D, if asked for. Shows whether the result depends on the mesh. It never replaces the best |

Each run steps away from the **best** design so far, so a bad run is never built upon. `ViaOptimiser::phases` lists
every stage with where it stands, and `ViaOptimiseSpec::phases` the same before anything has run.

Every design can be built. `with_body` keeps the antipad clear of the return vias and a ring of copper round the drill,
and `valid_step` halves a step until `ViaConfig::validate` accepts it.

### The score, and when it stops

```text
 score = √( RMS error across the via window² + RMS error of the two traces² )      in ohms
```

A refinement that isn't better than the best shrinks the trust region to half of that step (in 2.5D: to half of what it
was). One that gains less than `RunRules::min_gain` counts as a stall.

| Status | When |
| --- | --- |
| `Converged` | `MAX_STALLS` stalls, or the next step would be smaller than `RunRules::min_step`: what is left is mostly noise from remeshing |
| `RunLimit` | `max_runs` is used up, and another run was planned. The original and the confirmation aren't counted |
| `Stopped` | The user cancelled it |
| `Failed` | A design couldn't be solved, or its curve couldn't be read. Earlier runs are kept |

`Converged` means that no better step is expected, **not** that the target was met. `caveats` says when the via still
misses it, when a size ended on its limit, or when $S_{11}$ got worse. `better_s11_run` points out a run that was better
by that measure.

### Tuning one size

`ViaOptimiseSpec::for_one` tunes a single size on the whole curve, so it doesn't lift a peak by deepening a dip next to
it. One size can rarely flatten a via alone: `miss_ohms` says how far off the best run is, and `at_limit` whether the
range stopped it.

`tuned_design` is the original with only the tuned sizes changed, so an automatic width stays automatic. The gap of a
pair is one size while the exit follows the entry: both are tuned, and stay one if they come out the same.

## Changing the optimiser

Update this page in the same commit.

### Who runs it

`ViaOptimiser` never solves anything itself. `next_candidate()` proposes a design, and `record(results)` takes its
results, from any solver that gives `ViaMeasurements` (the trait `OptimisedResults`). So quick tests can use a formula
instead of FDTD.

| Caller | Used by |
| --- | --- |
| `via_25d::optimise_via_25d` and `via_3d::optimise_via_fdtd` run to the end | Rust tests, and [`em_lab.via_25d.optimise`](../python/designs.md#matching-a-via) |
| `engine/em_lab_py/src/via_3d.rs` runs to the end or Ctrl-C, without the finer-mesh check | [`em_lab.via_3d.optimise`](../python/designs.md#matching-a-via) |
| `engine/page_via/src/optimiser.rs` runs a step per frame, after a warm start [in the background](./web_workers) | The Optimiser tab |
| `Optimiser25d::start_one` tunes one size in 2.5D | The 🔍 buttons in the Calculator |

### Kinds of via

The method is the same for every via. The kind decides which sizes there are, and how much the 2D models can help:

| Kind | What changes |
| --- | --- |
| **Single-ended, top to bottom** | Two microstrips of the same kind, and a core between the planes. The core has a 2D model if the return vias run all the way through it |
| **Differential** | Impedances are differential. The core has a 2D model even if the return vias stop short of it |
| **Top to inner** | A microstrip and a stripline, each with its own formula and correction. One gap can't match both. With only one plane crossed, the core has no 2D model |
| **Inner to inner** | Two striplines, often with no plane between them. The antipads are then round the parts of the barrel that are stubs |
| **Two layers** | No planes: no 2D model of the core, and no antipad |
| **Stub or backdrill** | The stub isn't tuned. The other sizes make up for a little of its capacitance, but not for its resonance |

The 2D model describes the barrel between the first and last plane **crossed on the way** (`core_planes`). With fewer
than two, the optimiser must not use it (`core_params`): for a pair it would still give a number, but for a structure
that isn't there.

### Limits

- **Only drilled vias with a straight barrel.** `ViaSpan` can't describe laser-drilled microvias.
- **It finds the nearest good design**, not the best one in the whole range. Vias are smooth enough for that in
  practice.
- **The core reading is only a hint.** In a core of about 1 mm, the measurement between two planes can be 25 % away from
  what the TDR shows. It sizes the first probe of a core size, and isn't part of the score.
- **The mesh sets a floor.** Moving a hole by a fraction of a cell changes the curve in small jumps.
- **A few runs may be spent without a gain at the end.** That is how it finds out that it is done.

### Extending it

| To add | Do this |
| --- | --- |
| A size of the via body | Add it to `ViaSearchParam` with its getter, setter and bounds, then to `body_params` with the condition under which it exists. Say in `probe_direction` if raising it lowers the impedance. If it changes a clearance, see `joint_bounds`. Add it to `mostly_affects`, and to the tables here |
| A size that sets the core's 2D cross-section | The above, and `solve_core`, which sizes its first probe in 3D. Add it to `core_params` only if the core opens up as it grows: the warm start scales those together |
| A size with a button in the Calculator | Nothing more: `tune_button` draws one for whatever `ViaOptimiseSpec::can_tune` allows |
| A way to tune the traces | `feed_params`, and how the impedance moves with it in `solve_feed` |
| A new kind of via | Nothing, if `tdr_path` describes it. Check what `body_params` offers, and add it to the slow tests |
| Another solver | `OptimisedResults` for its results, a `ViaSolver`, and its `RunRules` |
| Another goal, such as $S_{11}$ | `TdrFit` for the residual, `measure` for the score. Anything that adds samples to the residual is fitted as it is. A number added only to the score picks the best run, but doesn't steer the steps |

### Tests

| Tests | Cover |
| --- | --- |
| Unit tests in `engine/via_25d/src/effects.rs` | What each size does, on all presets. When they fail after a change to the solver, correct the tables here, and `mostly_affects` in `engine/page_via/src/optimiser.rs` |
| Unit tests in `engine/via_design/src/optimiser.rs` and `optimiser/fit.rs` | The rules on this page, on a formula instead of a solver |
| `optimiser_…` in `engine/via_25d/tests/via_25d_pipeline.rs` | The whole loop in 2.5D |
| `gpu_optimiser_…` in `engine/via_3d/tests/via_pipeline.rs` | One quick run of the whole loop on FDTD |
| `engine/via_3d/tests/via_optimiser.rs` | Every kind of via above on FDTD: slow, so only run when asked for |

The slow tests check that the design can be built, is better than the original by a set factor, and has both traces on
target. Together they take about 16 minutes. Add a name such as `inner_to_inner` for just one:

```bash
cargo test --release -p via_3d --test via_optimiser -- --ignored --nocapture --test-threads=3
```
