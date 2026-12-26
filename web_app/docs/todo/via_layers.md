# Vias, Layer by Layer

A plan, not built yet. The [Via page](../design/via_page) gets one table for the copper layers and one for the
dielectrics. Antipads and pads are set for each layer, and all round sizes are diameters, as on a drill list.

**Why.** Today a via has at most two antipad sizes, one for each half of the board, and unused pads are on for all
signal layers or for all planes. Real boards have both layer by layer. The settings of one layer are also spread over
three panels, and half of the round sizes are radii.

## The page

<svg class="mock" viewBox="0 0 720 512" role="img" aria-label="Mock-up of the middle column: a table of the copper layers with the via drawn down its left side, a table of the dielectrics, and the sizes of the via">
<rect class="panel" x="0" y="0" width="720" height="512"/>
<rect class="tb" x="0" y="0" width="720" height="24"/>
<text class="h" x="10" y="16.5">Copper Layers</text>
<text class="s" x="134" y="42">Layer</text>
<text class="s" x="206" y="42">Copper (µm)</text>
<text class="s" x="268" y="42">Pour</text>
<text class="s" x="310" y="42">Trace</text>
<text class="s" x="366" y="42">Width (mm)</text>
<text class="s" x="456" y="42">Pad</text>
<text class="s" x="498" y="42">Antipad Ø</text>
<text class="s" x="580" y="42">Gap (mm)</text>
<rect class="well" x="0" y="24" width="122" height="240"/>
<rect class="gap" x="0" y="73" width="122" height="25"/>
<rect class="sel" x="0" y="107" width="122" height="25"/>
<rect class="gap" x="0" y="141" width="122" height="25"/>
<rect class="gap" x="0" y="175" width="122" height="25"/>
<rect class="gap" x="0" y="209" width="122" height="25"/>
<line class="ln" x1="122" y1="52" x2="720" y2="52"/>
<rect class="gnd" x="90.6" y="64" width="31.4" height="9"/>
<rect class="sig" x="0" y="64" width="62" height="9"/>
<rect class="sig" x="46.4" y="64" width="31.2" height="9"/>
<text class="h" x="134" y="73.5">L0</text>
<text class="m" x="160" y="73.5">signal</text>
<rect class="field" x="206" y="59" width="46" height="20" rx="4"/>
<text class="t" x="229" y="73" text-anchor="middle">35</text>
<rect class="acc" x="272" y="62.5" width="13" height="13" rx="3"/>
<path class="tick" d="M275 69.3 l2.6 2.8 l4.6 -5.4"/>
<rect class="field" x="310" y="59" width="46" height="20" rx="4"/>
<text class="t" x="333" y="73" text-anchor="middle">In ▾</text>
<rect class="field" x="366" y="59" width="44" height="20" rx="4"/>
<text class="m" x="388" y="73" text-anchor="middle">0.32</text>
<rect class="acc" x="416" y="62.5" width="13" height="13" rx="3"/>
<path class="tick" d="M419 69.3 l2.6 2.8 l4.6 -5.4"/>
<text class="s" x="432" y="73.5">A</text>
<rect class="dim" x="460" y="62.5" width="13" height="13" rx="3"/>
<path class="tick" d="M463 69.3 l2.6 2.8 l4.6 -5.4"/>
<rect class="field" x="498" y="59" width="66" height="20" rx="4"/>
<text class="t" x="531" y="73" text-anchor="middle">1.10</text>
<rect class="field" x="580" y="59" width="66" height="20" rx="4"/>
<text class="t" x="613" y="73" text-anchor="middle">0.25</text>
<line class="ln" x1="122" y1="86" x2="720" y2="86"/>
<rect class="gnd" x="0" y="98" width="36" height="9"/>
<rect class="gnd" x="88" y="98" width="34" height="9"/>
<text class="h" x="134" y="107.5">L2</text>
<text class="m" x="160" y="107.5">ground</text>
<rect class="field" x="206" y="93" width="46" height="20" rx="4"/>
<text class="t" x="229" y="107" text-anchor="middle">35</text>
<rect class="field" x="460" y="96.5" width="13" height="13" rx="3"/>
<rect class="field" x="498" y="93" width="66" height="20" rx="4"/>
<text class="m" x="531" y="107" text-anchor="middle">1.00</text>
<rect class="field" x="580" y="93" width="66" height="20" rx="4"/>
<text class="m" x="613" y="107" text-anchor="middle">0.35</text>
<line class="ln" x1="122" y1="120" x2="720" y2="120"/>
<rect class="sig" x="62" y="132" width="60" height="9"/>
<rect class="sig" x="46.4" y="132" width="31.2" height="9"/>
<text class="h" x="134" y="141.5">L4</text>
<text class="m" x="160" y="141.5">signal</text>
<rect class="field" x="206" y="127" width="46" height="20" rx="4"/>
<text class="t" x="229" y="141" text-anchor="middle">18</text>
<rect class="field" x="272" y="130.5" width="13" height="13" rx="3"/>
<rect class="field" x="310" y="127" width="46" height="20" rx="4"/>
<text class="t" x="333" y="141" text-anchor="middle">Out ▾</text>
<rect class="field" x="366" y="127" width="44" height="20" rx="4"/>
<text class="m" x="388" y="141" text-anchor="middle">0.21</text>
<rect class="acc" x="416" y="130.5" width="13" height="13" rx="3"/>
<path class="tick" d="M419 137.3 l2.6 2.8 l4.6 -5.4"/>
<text class="s" x="432" y="141.5">A</text>
<rect class="dim" x="460" y="130.5" width="13" height="13" rx="3"/>
<path class="tick" d="M463 137.3 l2.6 2.8 l4.6 -5.4"/>
<text class="m" x="531" y="141.5" text-anchor="middle">–</text>
<text class="m" x="613" y="141.5" text-anchor="middle">–</text>
<line class="ln" x1="122" y1="154" x2="720" y2="154"/>
<rect class="gnd" x="0" y="166" width="33.4" height="9"/>
<rect class="gnd" x="90.6" y="166" width="31.4" height="9"/>
<text class="h" x="134" y="175.5">L6</text>
<text class="m" x="160" y="175.5">signal</text>
<rect class="field" x="206" y="161" width="46" height="20" rx="4"/>
<text class="t" x="229" y="175" text-anchor="middle">18</text>
<rect class="acc" x="272" y="164.5" width="13" height="13" rx="3"/>
<path class="tick" d="M275 171.3 l2.6 2.8 l4.6 -5.4"/>
<rect class="field" x="310" y="161" width="46" height="20" rx="4"/>
<text class="t" x="333" y="175" text-anchor="middle">– ▾</text>
<text class="m" x="462" y="175.5">–</text>
<rect class="field" x="498" y="161" width="66" height="20" rx="4"/>
<text class="t" x="531" y="175" text-anchor="middle">1.10</text>
<text class="m" x="613" y="175.5" text-anchor="middle">–</text>
<rect class="selrow" x="123" y="188" width="597" height="34"/>
<line class="ln" x1="122" y1="188" x2="720" y2="188"/>
<rect class="gnd" x="0" y="200" width="28.2" height="9"/>
<rect class="gnd" x="95.8" y="200" width="26.2" height="9"/>
<text class="h" x="134" y="209.5">L8</text>
<text class="m" x="160" y="209.5">ground</text>
<rect class="field" x="206" y="195" width="46" height="20" rx="4"/>
<text class="t" x="229" y="209" text-anchor="middle">35</text>
<text class="m" x="462" y="209.5">–</text>
<rect class="field" x="498" y="195" width="66" height="20" rx="4"/>
<text class="t" x="531" y="209" text-anchor="middle">1.30</text>
<text class="m" x="613" y="209.5" text-anchor="middle">–</text>
<text class="on" x="672" y="209.5">⟲</text>
<text class="on" x="694" y="209.5">⌕</text>
<line class="ln" x1="122" y1="222" x2="720" y2="222"/>
<text class="h" x="134" y="243.5">L10</text>
<text class="m" x="160" y="243.5">signal</text>
<rect class="field" x="206" y="229" width="46" height="20" rx="4"/>
<text class="t" x="229" y="243" text-anchor="middle">35</text>
<rect class="field" x="272" y="232.5" width="13" height="13" rx="3"/>
<rect class="field" x="310" y="229" width="46" height="20" rx="4"/>
<text class="t" x="333" y="243" text-anchor="middle">– ▾</text>
<text class="m" x="462" y="243.5">–</text>
<text class="m" x="531" y="243.5" text-anchor="middle">–</text>
<text class="m" x="613" y="243.5" text-anchor="middle">–</text>
<rect class="sig" x="54.2" y="64" width="15.6" height="86"/>
<rect class="cut" x="49" y="150" width="26" height="93"/>
<circle class="grip" cx="62" cy="59" r="3.5"/>
<circle class="grip" cx="62" cy="248" r="3.5"/>
<line class="ln" x1="122" y1="24" x2="122" y2="264"/>
<rect class="tb" x="0" y="264" width="720" height="24"/>
<text class="h" x="10" y="280.5">Dielectrics</text>
<text class="s" x="10" y="306">Layer</text>
<text class="s" x="84" y="306">Material</text>
<text class="s" x="300" y="306">Height (mm)</text>
<text class="s" x="420" y="306">εr</text>
<line class="ln" x1="0" y1="314" x2="720" y2="314"/>
<text class="h" x="10" y="332.5">L1</text>
<rect class="field" x="84" y="318" width="190" height="20" rx="4"/>
<text class="t" x="179" y="332" text-anchor="middle">Prepreg 2116</text>
<rect class="field" x="300" y="318" width="80" height="20" rx="4"/>
<text class="t" x="340" y="332" text-anchor="middle">0.12</text>
<rect class="field" x="420" y="318" width="80" height="20" rx="4"/>
<text class="t" x="460" y="332" text-anchor="middle">4.20</text>
<rect class="selrow" x="0" y="342" width="720" height="28"/>
<line class="ln" x1="0" y1="342" x2="720" y2="342"/>
<text class="h" x="10" y="360.5">L3</text>
<rect class="field" x="84" y="346" width="190" height="20" rx="4"/>
<text class="t" x="179" y="360" text-anchor="middle">FR-4 core</text>
<rect class="field" x="300" y="346" width="80" height="20" rx="4"/>
<text class="t" x="340" y="360" text-anchor="middle">0.36</text>
<rect class="field" x="420" y="346" width="80" height="20" rx="4"/>
<text class="t" x="460" y="360" text-anchor="middle">4.40</text>
<line class="ln" x1="0" y1="370" x2="720" y2="370"/>
<text class="h" x="10" y="388.5">L5</text>
<rect class="field" x="84" y="374" width="190" height="20" rx="4"/>
<text class="t" x="179" y="388" text-anchor="middle">Prepreg 7628</text>
<rect class="field" x="300" y="374" width="80" height="20" rx="4"/>
<text class="t" x="340" y="388" text-anchor="middle">0.20</text>
<rect class="field" x="420" y="374" width="80" height="20" rx="4"/>
<text class="t" x="460" y="388" text-anchor="middle">4.40</text>
<text class="m" x="10" y="413">…</text>
<rect class="tb" x="0" y="424" width="720" height="24"/>
<text class="h" x="10" y="440.5">Via</text>
<text class="t" x="10" y="466">Drill Ø</text>
<rect class="field" x="61.9" y="452" width="54" height="20" rx="4"/>
<text class="t" x="88.9" y="466" text-anchor="middle">0.30</text>
<text class="t" x="133.9" y="466">Pad Ø</text>
<rect class="field" x="174.4" y="452" width="54" height="20" rx="4"/>
<text class="t" x="201.4" y="466" text-anchor="middle">0.60</text>
<text class="t" x="246.4" y="466">Antipad Ø, all layers</text>
<rect class="field" x="378.1" y="452" width="54" height="20" rx="4"/>
<text class="t" x="405.1" y="466" text-anchor="middle">1.00</text>
<rect class="acc" x="456.1" y="455.5" width="13" height="13" rx="3"/>
<path class="tick" d="M459.1 462.3 l2.6 2.8 l4.6 -5.4"/>
<text class="t" x="475.1" y="466">Backdrill Ø</text>
<rect class="field" x="542.1" y="452" width="54" height="20" rx="4"/>
<text class="t" x="569.1" y="466" text-anchor="middle">0.50</text>
<text class="m" x="10" y="496">Return vias, traces, pour gap and fence follow, as today</text>
<rect class="frame" x="0.5" y="0.5" width="719" height="511"/>
</svg>

*An example, not a preset. L4 is the exit, and the barrel below it is backdrilled. A is an automatic width.*

- **Copper layers and dielectrics are apart.** They share only their thickness, so each table can get columns of its
  own later. Dielectrics are numbered as in the list of layers: L1, L3 and so on.
- **The via is drawn beside the copper rows.** Drag its ends to choose where the drill starts and stops. The same
  choice is in fields below, for the keyboard and for tests. Selecting a dielectric highlights it in the drawing.
- **Antipad and gap are the same thing.** The model keeps the diameter. The gap is from the copper of the via on that
  layer, which is the pad, or the barrel if there is no pad. Edit either.
- **Grey values follow "all layers".** A value of its own is in full colour, and ⟲ gives it up again.
- **Pad** is fixed to on where a trace joins or the barrel ends. Elsewhere it is the non-functional pad.
- **The list of layers on the left stays**, for adding, moving and removing layers and for their type. Other pages use
  the same list. Selecting a layer in one place selects it in the other.
- **The search button ⌕ shows in the selected row**, not in all of them.

## The model

`ViaConfig` in `engine/via_design/src/config.rs`, which both solvers, the optimiser, the importer and Python use:

| Today | New |
| --- | --- |
| `barrel_radius_m` | `drill_diameter_m` |
| `antipad_radius_m` | `antipad_diameter_m`, for every layer without a value of its own |
| `exit_antipad_radius_m` | Gone: the layers near the exit have values of their own |
| `non_functional_pads`, `plane_pads` | `unused_pads`, for every layer without a choice of its own |
| `pour.pad_gap_m` | Gone: the opening in a poured layer is its antipad |
| – | `layers`: for a layer, its own antipad, pad or both |
| `Backdrill::diameter_oversize_m` | `diameter_m`, which has to be larger than the drill |
| `GroundViaSpec::radius_m` | `diameter_m` |
| `ReturnViaRing::radius_m` | `distance_m`, from the middle of the signal via to that of the return via |

```python
via = via.replace(drill_diameter_m=0.3e-3, antipad_diameter_m=1.0e-3)
via = via.with_layer(8, antipad_diameter_m=1.3e-3, pad=True)
via = via.with_layer(8, antipad_diameter_m=None)  # As all the others again
```

- **Layers have the number that the page shows**, also in `entry_layer`, `exit_layer` and the spans of drills. Those
  count only copper today, so the layer shown as L6 is `exit_layer=3`.
- **What is set for a layer moves with it** when layers are added, moved or removed above it. The list of layers has
  to report what it did for that, as today it only says that something changed.
- **Old names are not kept.** Python names the new one in its error.

## Steps

The app works after each step, and each is a commit.

1. **Diameters.** New names and values in Rust, Python and the panels of today. The search's smallest step is an
   absolute length, so it doubles for diameters. Done when nothing but names and shown sizes differs.
2. **Layer numbers.** `entry_layer`, `exit_layer` and the drill spans use the number shown on the page, and follow
   edits of the stackup. Done when results are unchanged, and a test adds, moves and removes layers above the via.
3. **Antipads and pads per layer** in the model, the geometry of both solvers, the 3D preview and Python. The presets
   keep their openings, which are 1.10 mm in most poured layers and 1.00 mm in planes. The panels of today set them
   for all layers until step 6. Done when the presets are unchanged, and tests change one antipad and one pad and see
   only that layer change.
4. **Imported boards** use the antipad and pads of each layer. Today the importer takes the first and the last
   antipad, and one unused pad turns on those of all layers of that kind. Results of boards may change here: the
   commit lists by how much, against the measurements that we have.
5. **Optimiser and Parameter Search.** They get the antipad of one layer beside that of all layers and that of the
   exit side. Only what is ticked today is ticked at first, as each parameter costs a run. Done when the default runs
   are unchanged, and a test tunes one layer alone.
6. **The two tables** replace the fields for layers, copper, dielectrics, trace widths, pads and antipads. Done when
   everything that the old fields could do works here, tests drive the tables without a window, and they look right in
   both themes and in a window 1280 px wide.
7. **Check in 3D**, update the docs and screenshots, and turn this page into part of the design page.

## Checks

**Steps 1 to 6 run no 3D simulation.** Each has these instead:

- **2.5D results and the 2.5D optimiser** for all ten presets, against those from before step 1. The optimiser also
  runs as the start of the one for 3D.
- **The 3D mesh** of all ten presets, which is built without solving. The same mesh and ports give the same 3D
  results, so this shows a mistake in the step that makes it. It is a comparison during the work, not a new test to
  keep.
- The tests of what changed, lint, docs, and the Python tests that use vias.

**Step 7 runs 3D once**: the nine slow tests of the optimiser (about 14 minutes), the short 3D tests of vias, and one
new case with a different antipad and pad on each layer, in 2.5D and in 3D. If something differs, the meshes of each
step say where to look.

## Decided

- **The diameter is kept, not the gap.** With the gap, removing a pad would also shrink the antipad, so you couldn't
  see the effect of the pad alone.
- **One pad diameter for all layers.** A size for each layer can be added to `layers` later.

## Not part of this

- **Loss tangent and copper conductivity.** The stackup has both, but neither via solver uses them. They get a column
  when one does.
- **Antipads that aren't round**, such as one slot round both vias of a pair.
- **A table like this for transmission lines.**

<style scoped>
.mock { width: 100%; max-width: 720px; margin: 16px 0; font-family: inherit; font-size: 11.5px;
  --panel: #f4f5f8; --bar: #e4e8ef; --well: #eceff4; --edge: #c9ced8; --out: #808898; --text: #2a2f3a;
  --strong: #0c0f16; --muted: #646c7a; --accent: #1e64c8; --on: #fff; --pick: #d5e2f6; --sig: #c8553d; --gnd: #2f8f6b; }
.dark .mock { --panel: #1b1e25; --bar: #272c36; --well: #14161b; --edge: #3a404c; --out: #7d8698;
  --text: #ced4df; --strong: #f2f5fa; --muted: #949dae; --accent: #6aa5ff; --on: #0b1424; --pick: #26395a; --sig: #e07a60;
  --gnd: #4bb58c; }
.mock text { fill: var(--text); } .mock .h { fill: var(--strong); font-weight: 600; } .mock .s { font-size: 10px; }
.mock .m { fill: var(--muted); } .mock .on { fill: var(--accent); font-weight: 600; }
.mock .panel { fill: var(--panel); } .mock .tb { fill: var(--bar); } .mock .well, .mock .gap { fill: var(--well); }
.mock .sel, .mock .selrow { fill: var(--pick); } .mock .sig { fill: var(--sig); } .mock .gnd { fill: var(--gnd); }
.mock .field { fill: var(--panel); stroke: var(--out); stroke-width: 0.8; } .mock .frame { fill: none; stroke: var(--edge); }
.mock .acc { fill: var(--accent); } .mock .dim { fill: var(--out); } .mock .tick { fill: none; stroke: var(--on); stroke-width: 1.6; }
.mock .ln { stroke: var(--edge); } .mock .grip { fill: var(--panel); stroke: var(--accent); stroke-width: 1.6; }
.mock .cut { fill: var(--panel); stroke: var(--muted); stroke-dasharray: 4 3; }
</style>
