# Tuning a Via

Which size of a via to change when its TDR isn't flat. The [2.5D solver](./via_25d_solver) turns a via into the circuit
below, and explains each part of it. The [optimiser](./via_optimiser) tunes a via for you. This page is for doing it
yourself, in the app or with a script.

<svg viewBox="0 0 780 436" role="img" aria-label="The TDR curve of a 4-layer via above its circuit, with a line from each part to where it shows, and below each part the sizes that move it" style="width:100%;max-width:860px;font-family:inherit;font-size:12px">
<rect x="203" y="22" width="294" height="138" fill="#8a8f98" fill-opacity="0.12"/>
<text x="350" y="16" text-anchor="middle" style="fill:var(--vp-c-text-1)">The via</text>
<text x="116" y="16" text-anchor="middle" style="fill:var(--vp-c-text-2)">In trace</text>
<text x="610" y="16" text-anchor="middle" style="fill:var(--vp-c-text-2)">Out trace</text>
<line x1="30" y1="99" x2="730" y2="99" stroke="var(--vp-c-text-3)" stroke-dasharray="4 4"/>
<text x="34" y="93" text-anchor="start" style="fill:var(--vp-c-text-2)">50 Ω target</text>
<path d="M30 100.8L40 101.4L50 102.2L60 103.1L70 104.3L80 105.7L90 107.3L100 109.3L110 111.4L120 113.9L130 116.5L140 119.4L150 122.4L160 125.5L170 128.6L180 131.6L190 134.4L200 136.8L210 138.8L220 140.3L230 141.1L240 141.1L250 140.3L260 138.7L270 136.0L280 132.5L290 127.9L300 122.4L310 116.1L320 109.0L330 101.3L340 93.1L350 84.7L360 76.2L370 68.0L380 60.3L390 53.3L400 47.4L410 42.7L420 39.5L430 37.8L440 37.7L450 39.2L460 42.2L470 46.5L480 51.8L490 58.1L500 64.9L510 72.0L520 79.3L530 86.3L540 93.1L550 99.3L560 104.9L570 109.9L580 114.2L590 117.8L600 120.6L610 122.8L620 124.3L630 125.2L640 125.7L650 125.7L660 125.2L670 124.5L680 123.4L690 122.2L700 120.7L710 119.1L720 117.4L730 115.6" fill="none" stroke="var(--vp-c-text-1)" stroke-width="2"/>
<text x="236" y="157.16" text-anchor="middle" style="fill:var(--vp-c-text-2)">45.0 Ω</text>
<text x="436" y="29.545" text-anchor="middle" style="fill:var(--vp-c-text-2)">57.2 Ω</text>
<line x1="20" y1="262" x2="760" y2="262" stroke="var(--vp-c-text-3)"/>
<path d="M58 238L58 212L120 114" fill="none" stroke="#3b82f6" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="120" cy="114" r="3.5" fill="#3b82f6"/>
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
<path d="M272 238L272 212L276 134" fill="none" stroke="#22a35a" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="276" cy="134" r="3.5" fill="#22a35a"/>
<rect x="255" y="254" width="34" height="16" rx="3" fill="#22a35a"/>
<text x="272" y="250" text-anchor="middle" style="fill:var(--vp-c-text-2)">71 Ω</text>
<path d="M330 258L330 212L333 99" fill="none" stroke="#d6409f" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="333" cy="99" r="3.5" fill="#d6409f"/>
<path d="M330 262V276M319 276H341M319 282H341M330 282V292M322 292H338" fill="none" stroke="#d6409f" stroke-width="2"/>
<text x="330" y="308" text-anchor="middle" style="fill:var(--vp-c-text-2)">39.2 fF</text>
<text x="330" y="326" text-anchor="middle" style="fill:var(--vp-c-text-1)">Plane L2</text>
<text x="330" y="348" text-anchor="middle" style="fill:var(--vp-c-text-2)">Da ↑</text>
<text x="330" y="364" text-anchor="middle" style="fill:var(--vp-c-text-2)">Dd ↓</text>
<path d="M412 238L412 212L408 44" fill="none" stroke="#22a35a" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="408" cy="44" r="3.5" fill="#22a35a"/>
<rect x="375" y="254" width="74" height="16" rx="3" fill="#22a35a"/>
<text x="412" y="250" text-anchor="middle" style="fill:var(--vp-c-text-2)">71 Ω, leak</text>
<text x="412" y="326" text-anchor="middle" style="fill:var(--vp-c-text-1)">Barrel</text>
<text x="412" y="348" text-anchor="middle" style="fill:var(--vp-c-text-2)">Rc ↑</text>
<text x="412" y="364" text-anchor="middle" style="fill:var(--vp-c-text-2)">P ↑</text>
<text x="412" y="380" text-anchor="middle" style="fill:var(--vp-c-text-2)">Dd ↓</text>
<path d="M494 258L494 212L497 63" fill="none" stroke="#d6409f" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="497" cy="63" r="3.5" fill="#d6409f"/>
<path d="M494 262V276M483 276H505M483 282H505M494 282V292M486 292H502" fill="none" stroke="#d6409f" stroke-width="2"/>
<text x="494" y="308" text-anchor="middle" style="fill:var(--vp-c-text-2)">38.1 fF</text>
<text x="494" y="326" text-anchor="middle" style="fill:var(--vp-c-text-1)">Plane L4</text>
<text x="494" y="348" text-anchor="middle" style="fill:var(--vp-c-text-2)">Da2 ↑</text>
<text x="494" y="364" text-anchor="middle" style="fill:var(--vp-c-text-2)">Dd ↓</text>
<path d="M552 238L552 212L496 62" fill="none" stroke="#22a35a" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="496" cy="62" r="3.5" fill="#22a35a"/>
<rect x="535" y="254" width="34" height="16" rx="3" fill="#22a35a"/>
<text x="552" y="250" text-anchor="middle" style="fill:var(--vp-c-text-2)">71 Ω</text>
<path d="M590 262a6 6 0 0 1 12 0a6 6 0 0 1 12 0" fill="none" stroke="#d08700" stroke-width="2.5"/>
<text x="602" y="250" text-anchor="middle" style="fill:var(--vp-c-text-2)">15 pH</text>
<path d="M654 258L654 212L553 101" fill="none" stroke="#d6409f" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="553" cy="101" r="3.5" fill="#d6409f"/>
<path d="M654 262V276M643 276H665M643 282H665M654 282V292M646 292H662" fill="none" stroke="#d6409f" stroke-width="2"/>
<text x="654" y="308" text-anchor="middle" style="fill:var(--vp-c-text-2)">51.1 fF</text>
<text x="654" y="326" text-anchor="middle" style="fill:var(--vp-c-text-1)">Pad L6</text>
<text x="654" y="348" text-anchor="middle" style="fill:var(--vp-c-text-2)">Dp ↓</text>
<text x="654" y="364" text-anchor="middle" style="fill:var(--vp-c-text-2)">Da2 ↑</text>
<path d="M724 238L724 212L660 125" fill="none" stroke="#3b82f6" stroke-opacity="0.75" stroke-dasharray="3 3"/><circle cx="660" cy="125" r="3.5" fill="#3b82f6"/>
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

This is the preset "4-layer, through-hole". Each line goes from a part of the circuit to where the TDR changes most if
that part does. `P` and `S` are only in pairs.

## Where a part shows

- **A part shows later than it is.** The edge of the test pulse is about as long as the via, so the parts blur into each
  other. The first pad shows 30 % of the way through the via, and the last one just after its end.
- **A stub shows last**, over the out trace, although it hangs off the end of the via. If it is long, it rings: the
  curve goes down and up again there, and every change of the stub does too.
- **The bends hardly matter.** 10 % more inductance is 0.06 to 0.24 Ω.

## What each size does

Each size was made 10 % larger, one at a time, on all ten presets in 2.5D. The change is that of the TDR where it is
largest.

| Size | When it grows | Mostly moves | Where it shows |
| --- | --- | --- | --- |
| Trace width `W` | −1.6 to −4.0 Ω | The trace | Along that trace |
| Trace gap `S` of a pair | +1.8 to +2.6 Ω | The trace | Along the traces |
| Pad `Dp` | −1.0 to −3.3 Ω, −7.4 Ω if it is very large | The pads | The start and end of the via |
| Antipad `Da` | +0.7 to +2.1 Ω | The planes, and the pads next to them | All of the via |
| Exit antipad `Da2` | +0.3 to +1.3 Ω | The planes and the pad at the exit | The end of the via |
| Antipad of one layer | Its share of `Da` | That plane, and a pad next to it | The via near that layer |
| Return via distance `Rc` | +0.5 to +2.6 Ω | The barrel | The end of the via. The middle for pairs |
| Pair pitch `P` | +2.6 to +3.2 Ω | The barrel | The middle of the via |
| Drill `Dd` | −0.4 to −4.5 Ω | The barrel, and the planes | The middle of the via |
| Return via drill `Dr` | −0.2 to −0.9 Ω | The barrel | As `Rc` |
| Height `H` of a dielectric | Either way | The barrel, the pads and the traces | The via there, and its traces |

- **`Da` is that of every plane without an antipad of its own.**
- **The gap only works if the width stays.** An automatic width follows the gap and undoes it.
- **Heights have no simple rule**, as automatic traces are fitted to them again.

## What to do about it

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
| Is flat, but $S_{11}$ or $S_{21}$ is bad | A stub that resonates, or a signal that leaks out between the planes | Drill the stub away, or add return vias. The sizes of the signal via don't help |

- **Higher isn't always better.** A larger `Rc` lifts the barrel. Where that is above the target already, both the hump
  and $S_{11}$ get worse.
- **More return vias do two things.** They lower the barrel, and keep the signal from leaking out between the planes. On
  the 4-layer preset, four instead of two take the hump from 57 to 52 Ω, and the loss at 20 GHz from 22 to 4 % of the
  energy (2.5D).
- **Some sizes do nearly the same.** A smaller pad and a larger antipad both take capacitance away. Pick the one that
  your fab allows, and don't move them against each other.
- **Drills come last.** Fabs have few of them, and a thin one has a limit on the thickness of the board.

## Does 3D agree?

Yes on which way each size goes, and nearly always on where. This is the largest change of the TDR with each size 20 %
larger, in Ω, in 2.5D and then in 3D with cells of 0.05 mm:

| Size | 4-layer | 4-layer pair | Top to inner | With a stub |
| --- | --- | --- | --- | --- |
| `W` of the entry trace | −4.7, −5.0 | −7.7, −7.7 | −4.7, −5.3 | |
| `S` | | +3.4, +5.1 | | |
| `Dp` | −2.6, −2.6 | −5.1, −5.3 | −3.0, −3.0 | −7.1, −5.9 |
| `Da` | +1.9, +3.0 | +2.5, +3.3 | +1.7, +2.9 | +3.7, +4.0 |
| `Da2` | +1.1, +2.5 | +2.2, +3.1 | +0.5, +1.6 | |
| `Rc` | +4.3, +2.6 | +1.4, +1.2 | +4.0, +2.5 | +3.8, +3.4 |
| `P` | | +5.0, +4.9 | | |

- **Antipads do more in 3D**, up to three times as much at the exit. **`Rc` does less** for a single via, about 60 %. So
  after tuning in 2.5D, expect to need less change of the antipads and more of `Rc`.
- **The drill** was checked from 0.20 to 0.46 mm on the 4-layer via: −19.1 Ω in 2.5D and −18.5 Ω in 3D, in the middle.
  Smaller changes of the drill can also move the [traces in 3D](../todo/vias), which is only the mesh.

Following the table of the last section also works in 3D. The numbers are how far the TDR is off the target over the via
(RMS):

| Via | The TDR | Changes | Off by | $S_{11}$ up to 15 GHz |
| --- | --- | --- | --- | --- |
| 4-layer | A dip, then a hump | `Rc` 1.0 → 0.85 mm, then `Dp` 0.6 → 0.5 mm | 1.7 → 1.6 → 0.8 Ω | −27 → −33 → −30 dB |
| 4-layer pair | Low all through | `Dp` 0.6 → 0.5 mm and `Da` 1.0 → 1.2 mm, then `P` 1.0 → 1.1 mm | 10.1 → 4.9 → 2.6 Ω | −16 → −21 → −25 dB |

## In the app

The 2.5D Workbench of the Via page shows the circuit of your via. Click a part to see which sizes move it, by how much,
and where it shows in the TDR. The Optimiser lists all sizes, with where each shows.

## With a script

`measure_effects` in `engine/via_25d/src/effects.rs` makes the first table for any via, in about a second. It solves the
via again with one size changed at a time, and compares the circuits and the TDR curves. Then it puts each changed part
into the original circuit alone, which shows how much of the change is due to that part.

[In Python](../python/designs.md#tuning-a-via-by-hand) there is an example that prints this, and one that tunes a via
with it.

The tests of `effects.rs` check on all presets which way each size goes, which part it moves, and where that shows. When
they fail after a change to the solver, correct this page, and the column "Mostly affects" of the Optimiser tab
(`mostly_affects` in `engine/page_via/src/optimiser.rs`).
