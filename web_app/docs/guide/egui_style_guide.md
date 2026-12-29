# egui Style Guide

Visual, layout, and interaction standards for `egui` pages, shared UI crates (`visualiser_ui`,
`electrostatic_2d_ui`, `pcb_stackup`), and custom 2D/3D viewports in the workbench.

Use these rules for any new page or widget. In short:

1. **A page is columns of panels.** Each panel has a tinted title bar and 1 px edges, whether it is beside
   or below another ([Layout](#layout-splits-panels-and-groups)).
2. **Colours, sizes and text styles come from `visualiser_ui::ui`**, never from a page
   ([Theme](#_1-theme-colours-light-dark-system)).
3. **Reuse the shared form and run controls** instead of writing them again ([Forms](#forms),
   [Runs](#_5-explicit-run-dirty-state-feedback)).
4. **What can be selected, and what a dock holds, is the same on every page**
   ([Workbench](#_6-workbench-viewport-docks)).
5. **Look at the result in both themes** before finishing ([Inspection](#_9-visual-inspection-iterating-on-ui)).

Where a rule is missing, follow the reference implementation, and add the rule here if other pages will
need it:

| Area | Reference |
| --- | --- |
| Theme, palettes, chrome, sliders | `engine/visualiser_ui/src/ui/theme.rs`, `chrome.rs` |
| Buttons, fields and checkboxes | `engine/visualiser_ui/src/ui/material.rs` |
| Splits, panels and title bars | `engine/visualiser_ui/src/ui/panels.rs` |
| View bar and docks | `engine/visualiser_ui/src/ui/view_bar.rs`, `dock.rs` |
| Tables of layers and traces, and the cells of panels | `engine/visualiser_ui/src/ui/layer_table.rs`, `cells.rs` |
| 3D drawing of a design, which turns to the size being edited | `engine/design_preview/src/view/mod.rs` |
| Small drawings with letters | `engine/visualiser_ui/src/ui/sketch.rs` |
| Settings rows with hover help | `engine/visualiser_ui/src/ui/settings.rs` |
| Mesher settings | `engine/visualiser_ui/src/ui/mesher_form.rs` (3D), `engine/electrostatic_2d_ui/src/mesher_form.rs` (2D) |
| Searching a scene or board | `engine/visualiser_ui/src/ui/search.rs` |
| Picking a preset by its drawing | `engine/visualiser_ui/src/ui/preset_picker.rs` |
| 3D Workbench & Layers dock | `engine/visualiser_ui/src/scene_viewport.rs` |
| 2D Workbench shell, viewport & form widgets | `engine/electrostatic_2d_ui/src/lib.rs`, `viewport.rs`, `widgets.rs` |
| Stackup column and parameter panels of a via | `engine/via_design/src/ui/designer.rs` |
| One design with two solvers | `engine/page_line/src/lib.rs`, `calculator.rs`; following edits, 3D runs and the status are in `engine/design_runs/src/` |
| Table with a column per solver | `engine/visualiser_ui/src/ui/comparison.rs` |

---

## 1. Theme & Colours (Light / Dark / System)

Every panel, widget, diagram, and viewport must follow Light, Dark, and System theme switches
automatically.

- **Never hardcode RGB values** for backgrounds, borders, text, gridlines, or status states.
- Select colours by semantic role from `visualiser_ui::ui`:
  - `Palette::of_ui(ui)` for UI chrome (`panel`, `title_bar`, `window`, `well`, `stripe`, `border`,
    `border_strong`, `outline`, `text`, `text_strong`, `text_muted`, `accent`, `on_accent`,
    `selection`).
  - `ViewportPalette::of_ui(ui)` for 2D/3D canvases (`canvas()`, `plate`, `plate_border`, `guide`,
    `text`, `text_muted`, `colorbar_frame`, `axis_x` / `axis_y` / `axis_z`).
  - `Tone::{Pass, Fail, Warn, Active, Neutral}.in_ui(ui)` for status text, badges, and dirty-state
    outlines.
  - `ui::legible(ui, color)` when showing bright material/net swatches or text on light panels.
- **Use `visualiser_ui::ui::slider(...)` (`AccentSlider`)** instead of raw `egui::Slider` so the
  filled track uses `pal.accent` and stays visible on selected rows.

### Controls

The theme draws egui's own widgets in the style of Material Design 3, so that what you press looks
different from what you fill in. Use the plain egui widget unless the table names another one:

| For | Use | Looks like |
| --- | --- | --- |
| The main action of a panel | `ui.add(ui::filled_button(...))` | Accent fill |
| Any other action | `ui.button(...)` | Tonal fill |
| Start, stop and other actions with a status | `ui::tone_button(ui, tone, ...)` | Fill tinted by the tone |
| An action that its icon explains | `ui.add(ui::icon_button(icon)).on_hover_text(...)` | Just the icon, filled on hover |
| A value, or a choice from a list | `egui::DragValue`, `TextEdit`, `ComboBox` | Outlined field |
| On or off | `ui::checkbox(ui, &mut on, ...)` | Box filled with the accent |
| Progress | `ui.add(ui::progress_bar(fraction))` | Bar with the corners of a button |
| A fact, or a status | `ui::chip(ui, ...)`, `ui::tone_chip(ui, tone, ...)` | Filled label |
| Something failed, away from where the user looks | `ui::Toast::new(tone, title, text).show(ctx, id)` | Message at the bottom right |
| Toggles and actions that belong together | `ui::toolbar_group(ui, ...)` | Outlined strip |
| A row of a list that can be selected | `ui::list_row(ui, is_selected)` | Rounded row |

- **A toast says what failed, the file or thing it was about, and why.** An error stays until it is closed; the
  others close by themselves. Use the same `id` for the same action, so that a second try replaces the first
  message, and `ui::Toast::close` when it succeeds. Also keep the message in the panel that it belongs to.
- **One filled button per panel**, so that it stands out.
- **Don't set radii, fills or strokes on a control.** Change `material.rs` instead, which changes every
  page. A stroke set in `ui.visuals_mut().widgets` still wins, for `ui::with_dirty_outline`.
- **Buttons and fields are `theme::CONTROL_HEIGHT` (24 px) high**, also where `add_sized` sets a size.
- **Plots use the palette for their grid**: `.grid_color(ui::Palette::of_ui(ui).plot_axis)`.
- **Every plot can copy its data**, as a table, as text or as JSON. `ui::cartesian_plot` and the polar plots have the button
  already. Where a page draws its own curves, call `ui::copy_data_button` right after `Plot::show`, in the same `ui`, with a
  `PlotExport` of all that the plot shows: curves, helper lines, shaded areas and sections.
- **A copied plot says what it is of**: the solver, the sizes, and whether it is still the design. Add that as the `context`,
  in `ui::cartesian_plot_with` or the `PlotExport`.
- **Every large view that is drawn by hand has a name and says what it shows**, for those who can't see it: screen readers,
  tests and the [assistant](../design/assistant). Call `ui::describe_view` with a name that never changes, and what is in the
  view now: its size, layers and selection. `copy_data_button` does it for a plot. In the test of a page,
  `kittest::views_without_name` finds those that were forgotten.
- The palette button at the right of the view bar, or `Ctrl+Shift+G`, opens the style gallery, with
  every colour and control in both themes. A host draws its window with `StyleGallery::window_ui`.

---

## 2. Typography

The workbench theme (`visualiser_ui::ui::theme::style`) installs Inter (`Body` 13 px, `Heading`
17 px) and Material Symbols. Keep form UI strictly on the built-in styles so labels, inputs, and
readouts stay visually uniform.

| Role | Use | Avoid |
| --- | --- | --- |
| Panel title | `ui::panel(ui, "Title", ...)` or `ui::title_bar` | Hardcoded `.size(...)` |
| Group label / readout key | `ui.strong(...)` | `.strong().small()` |
| Input / readout value / table cell | `ui.label(...)` | `ui.monospace(...)` or `.small()` |
| Short symbol tag / muted hint | `ui.weak(...)` | `.monospace().small().weak()` or `ui.small(...)` |
| Custom painted diagram / HUD text | `FontId::proportional(...)` | `FontId::monospace(...)` |

- **Avoid `.small()` and `ui.small(...)` in forms and tables**: `TextStyle::Small` (10 px) looks
  disproportionately tiny next to 13 px `DragValue` and `ComboBox` controls.
- **Avoid `monospace` in regular UI**: `TextStyle::Monospace` switches both font family (JetBrains
  Mono) and size (12 px), clashing with numeric inputs that already render in Inter 13 px. Reserve
  monospace strictly for actual code, logs, or raw telemetry.
- **Never size a title yourself**: `ui::section_header` draws them all, so that they can be
  adjusted in one place (`visualiser_ui/src/ui/chrome.rs`).

---

## 3. Icons

- Use Material Symbols from `visualiser_ui::ui::icons::ICON_*`, paired with labels via
  `ui::icon_text(icon, label)`.
- **Never use raw Unicode symbol characters** (such as `"▾"`, `"⚙"`, `"🔍"`, `"▶"`): Inter does not
  include many geometric/symbol glyphs and renders missing-glyph boxes (`▯`). Prefer:
  - `ICON_ARROW_DROP_DOWN` for preset/menu dropdowns
  - `ICON_EXPAND_LESS` / `ICON_EXPAND_MORE` for folding a panel (`ui::foldable_panel`)
  - `ICON_SEARCH` for inline goal-seek triggers
  - `ICON_VISIBILITY` / `ICON_VISIBILITY_OFF` for diagram label/mode toggles
  - `ICON_PLAY_ARROW` / `ICON_CANCEL` for primary run/cancel actions
  - `ICON_FIT_SCREEN`, `ICON_ARROW_UPWARD`, `ICON_ARROW_DOWNWARD` for camera and layer controls

---

## 4. Page Chrome & Layout

### Navigation

There are two rows, and no third:

1. **The app row** (`AppHeader` in `engine/workbench_app/src/header.rs`) switches between pages, and has the light
   or dark theme. On the website its tabs are links such as `/app/#/via`, so that the browser's back button and new
   tabs work, and it also links to the home page and the docs. In a narrow window the docs become icons first, and
   then the tabs.
2. **The view bar** (`ui::ViewBar`) has all navigation within a page:
   `[<Page Tabs> | Workbench | Profiler]`, then the page's tools. At the right are the PCB colours, if the page
   draws the layers of a board, and the style gallery.

- **A page's tabs go straight into the view bar** (e.g. `Calculator`, `Optimiser (N)`, `Measurements`),
  not in a strip below a tab with the name of the page, which the app row already shows.
  - In 3D (`VisualiserUi`), a view whose tabs are all in `Dock::Center` gets this by itself. A view with side
    docks stays one tab, with an icon.
  - A page of several parts with shells of their own, such as `Tests`, still has one bar. Each shell shows the tabs
    of the other parts beside its own (`ui::OtherParts`), so that every tab stays where it is. In a
    narrow bar they are only icons.
  - In 2D (`Workbench2dUi`), return them from `Page2d::tabs`. A page with a shell of its own passes them to
    `ui::ViewBar`.
- **A strip below the view bar only switches a part of what is shown**, such as the plots in `Measurements`.
  It runs from edge to edge, and what is below touches it (`electrostatic_2d_ui::sub_tab_bar`).
- **When the bar is too narrow, shared tabs and tools become icons**, and the page's own tabs keep their
  titles. The bar tells its tools with `is_narrow`, and the steps per frame and progress go if they have no room. An icon alone needs a name for screen readers and a hover
  text that starts with it.
- **A control without a label of its own gets a name**, for screen readers, tests and the
  [assistant](../design/assistant). With a label beside it, use `.labelled_by(label.id)`. Otherwise use
  `.accessible_name("Remove L1")`, which says what it acts on, as each row has the same button.

### Layout: Splits, Panels and Groups

A page has three levels. Each has its own kind of cue, so that none needs a thicker line than another:

| Level | Looks like | Example |
| --- | --- | --- |
| **Panel** | Tinted title bar from edge to edge, 1 px edges | Stackup, Parameters, Mesher |
| **Group** in a panel | Bold label (`ui.strong`) and the space around it | Cells, Domain |
| **Split in a group** | 1 px line inside the padding (`ui.separator()`) | Above "Profile runs" |

```text
| Split::left  | main_area   | Split::right |
|--------------|-------------|--------------|
| [title bar]  | [title bar] | [title bar]  |
| body         | body        | body         |
|              |-------------|              |
|              | [title bar] |              |
|              | body        |              |
```

The pieces are in `engine/visualiser_ui/src/ui/panels.rs`:

| For | Use |
| --- | --- |
| A resizable column | `ui::Split::left(id)`, `ui::Split::right(id)` |
| The outer columns of a designer page | `ui::Split::designer_left(id)`, `ui::Split::designer_right(id)` |
| What the columns leave | `ui::main_area` |
| Panels below each other, which scroll together | `ui::panel_stack` |
| A panel | `ui::panel(ui, "Title", ...)` |
| A panel with actions or a status in its title bar | `ui::title_bar`, then `ui::panel_body` |
| A panel that can be folded away | `ui::foldable_panel`, or `ui::folded_panel` to start folded |
| A panel that stays in view below a list, such as what is selected | `ui::pinned_panel`, before the list |
| A tab with one thing and no panels, such as a plot | `ui::padded` |
| A tab strip within a page | `ui::page_tabs`, or `ui::page_tabs_sides` with a status at the right |
| Numbers or symbols in a diagram | `ui::numbers_button` in its title bar |

**Panels**
- **Every panel has a title bar**, at the top of a column as well as in a stack. The exceptions are a
  viewport or plot that fills its area, and the first panel below a tab strip, where the selected tab is the
  title: use `ui::panel_body` alone there.
- **A title bar holds the title, then at the right a status chip, icon buttons and the fold button.** Put the
  main action, such as `Calculate`, at the end of the body.
- **Groups have space between them, not a line**: `ui.add_space(12.0)`, then the `ui.strong` label.
- **Don't nest panels**, or draw a frame around a group. If a group needs actions or folding, make it a
  panel in the stack.
- **Fold with `ui::foldable_panel`, not `egui::CollapsingHeader`**, which looks like neither a panel nor a
  group. A click anywhere on the title bar folds it.
- **Titles are one or two words in title case** that name the contents: "Impedance", not "Results of the
  impedance calculation".

**Columns**
- **Columns touch**: no gap, no rounded corners. Don't work out widths by hand, or use an
  `egui_extras::StripBuilder` for them.
- **Show the splits from the outside in, then the `main_area`**, which holds what gains most from a larger
  window. Give each split the `min_size` at which it is still legible, and `leave` the sum of what comes
  after it needs, so that nothing is pushed off a narrow window.
- **Stack panels, don't split them.** A form or readout has a natural height, so a split would only give
  each part a scrollbar. Use `ui::Split::bottom` where the contents need a height of their own: a table
  below a plot, or graphs below a board.
- **One scrollbar per column.** Put a `panel_stack` in it, and no `ScrollArea` in its panels. The exception
  is a readout with actions that must stay in view below it: scroll the readout alone.
- **The padding is in the bodies, never around the panels**, so that title bars reach both edges. A tab in
  a dock gets padding, unless it says with `TabSpec::with_panels` that it has panels.
- **A viewport fills the `main_area`** to its edges, without padding. The tools of a board or canvas go in a
  title bar above it, and what is under the pointer in a strip of fixed height below it.
- **What chooses the scene in a viewport goes right above it**, not across the whole page, so that the columns
  beside it start at the top: `ui::page_tabs` for a few named scenes, or a title bar with a slider for many.
  For the 2D viewport, pass it to `Viewport2d::ui_with_header`.
- **No gap between panels in a column.** Empty space belongs at its bottom, so don't pin a plot to the bottom edge
  below a short readout.
- **Results come in the order they matter**: the numbers, their plot, then facts that are rarely needed. The plot
  takes the height that the numbers leave, so that it is in view without scrolling, and in a high window it leaves some
  for the facts (`via_design::ui::tdr_view::tdr_panel`). The facts are an open `ui::panel`: scrolling to them is
  simpler than unfolding them.
- **Label the lowest and highest point of a line** with a dot and its value where a table has the same numbers, as
  `tdr_view.rs` does. The values stay off the lines.
- **Results along a path get a timeline**: a title bar with the place, its value and buttons to step, and a bar below
  it that can be clicked and dragged. It goes above the plot over the same path, and lines up with its axis. It is
  docked, because a floating bar would cover the viewport (`timeline.rs` in `engine/pcb_import/src/page`).
- **The details of what is selected go in one panel**, whose height doesn't change with every step. Below a list it
  is a `ui::pinned_panel`, so that it stays in view while the list scrolls. Don't list what a timeline shows already.
- **Plots go below what they are about**, in a `ui::Split::bottom` under the viewport with `ui::page_tabs_sides` on
  top, so that a click in a plot shows its place in the viewport. Don't also put small copies in a column. A legend in a
  low plot covers it: put it in a column at the right of the plot, or in a row above it where the plot is narrow, with a
  sample of each line.
- **An action that applies several panels** goes in a `ui::pinned_panel` below them, so that it is in view
  whichever was changed.

**Which columns a page has**

| Layout | Columns | For |
| --- | --- | --- |
| Designer | What it is made of (left), its parameters (main), results and `Calculate` (right) | Calculators of lines and vias |
| Canvas | Layers (left), viewport (main), inspector (right) | Workbenches and board views |
| Board analysis | Layers (left), board (main), what to calculate and results (right), timeline and plots (below the board) | Impedance along an imported trace |
| Report | One `panel_stack` | Searches and metrics |

**Why title bars.** Three other looks were tried, and should not come back:

- *Cards* (rounded boxes with gaps) spend space on frames and gaps, and don't resize.
- *A thick divider* between stacked panels outweighs the 1 px edges between columns, although it separates
  less. It also shows where a panel ends, but not what the panel is.
- *Only 1 px lines* look the same between panels as within a group.

### Forms

- Keep the primary parameter workspace uncluttered:
  - Put sizes that every layer or trace has in a table with a row for each (`ui::layer_table`): the unit is in the title of
    the column, a value that follows another is grey, and a click on a row selects its layer. Copper layers and
    dielectrics have a table each.
  - Give the tables of a page the same columns with `layer_table::Grid::shared`. They follow those of `ui::SettingGrid`, so
    that fields line up across tables and forms.
  - Put a button or tick that belongs to a field to its right (`Cells::beside`, `Grid::beside`), not between the label and
    the field. Leave its row in place when the tick takes the field away (`cells::no_number`).
  - Put other inputs in the columns of `ui::cells::Cells`, with their unit in the field. All lengths share one selector
    of the unit (`layer_table::size_unit_picker`), except the thickness of copper, which is in µm.
  - Say what a letter such as `W` measures in a drawing, and mark it there while its field is in use (`ui::Spotlight`,
    `ui::sketch`). A drawing with letters isn't to scale.
  - Put mesher settings in their own "Mesher" panel below the parameters, open by default. Don't
    write the form again: use `ui::mesher_3d_form` in a `ui::foldable_panel` for 3D and
    `electrostatic_2d_ui::mesher_2d_panel` for 2D, and give them the config's fields and the margins
    that only this design has.
  - Put settings in `ui::SettingGrid`, which gives all forms of a column the same columns and field width, so that the
    fields of one panel line up with those of the next. `ui::setting_row` is for a single setting.
  - Give every setting help on hover that says what it is and what changing it does
    (`ui::setting_row`, `ui::LengthSetting`).

---

## 5. Explicit Run & Dirty-State Feedback

- **Prefer explicit run/calculate over auto-solving on every edit.** Keep editable draft state
  separate from the last solved configuration (auto-solving only on initial page load or when
  loading a preset).
- **What takes less than 0.2 s, also in a browser, may follow every edit** instead, without a button.
  Measure it in a release build first. Solve in the background, so that a drag stays smooth, and keep
  the last results until the new ones are there. Use `design_runs::Following` for it.
- **Pause or Cancel, never "Stop".** `Pause` holds a run that `Start` picks up again: it is in the
  toolbar (`ui::playback_bar`), which looks the same in every view. `Cancel` ends a run or search
  for good (`ui::cancel_button`): it takes the place of the button that started it meanwhile.
- **Make stale/dirty state obvious**:
  - Highlight modified inputs with a `Tone::Warn` border (`ui::with_dirty_outline`),
    and make `Calculate` a `ui::filled_button` while there is something to calculate.
  - Display a clear status indicator (`ui::tone_chip`) in the title bar of the results when the draft
    diverges from the last solve, falling back to live analytical/closed-form previews when available.
- **Finding one size for a target**:
  - Put an `ICON_SEARCH` button beside each size that can reach the target. There is no search tab.
  - Where solves are quick, as in 2D on the Transmission Line page, the button changes the size at once
    (`engine/page_line/src/size_search.rs`), and a curve over one size (`size_curve.rs`) shows the rest.
  - Where the page has an optimiser of several parameters, as the [Via page](../design/via_page#the-optimiser) has, the
    buttons run that on one parameter.

---

## 6. Workbench Viewport & Docks

- **Each dock answers one question**, on every page:

  | Dock | Question | Tabs |
  | --- | --- | --- |
  | Left | How is it drawn? | `Layers`: layer stack, controls of the selected layer, camera |
  | Right | What is in it? | `Search` and `Mesh` in 3D, `Inspector` in 2D: objects, nets, mesh, probes |
  | Bottom | What came out? | Plots and metrics |

- **Canvas**: Clear with `vp.canvas()`, frame with a 1 px `pal.border_strong` border
  (`StrokeKind::Inside`), and place floating HUD legends/colorbars on translucent `vp.plate` /
  `vp.plate_border` plates.
- **Left Dock (`Layers`)**:
  - Use a Photoshop-style reorderable layer stack stored bottom-to-top in render order and listed
    top-to-bottom in the UI.
  - Render each layer row in a `ui::list_row` with a visibility checkbox, selectable layer name, `↓`/`↑` reorder buttons, and a
    compact `α` `ui::slider`.
  - Below it, show one panel with the controls of the selected layer only (`<Layer> Controls`), then a
    `Camera` panel (`Fit` button, zoom/FOV, interaction hint).
  - Choose sensible defaults so declared geometry, mesh/gridlines (themed via `vp.guide`), and the
    primary field can be read together cleanly (for example, offering a `Transparent zero` / X-ray
    fade on scalar overlays so underlying geometry stays visible).
- **Right Dock**: One panel each for the live cursor probe, the net/object table and the mesh statistics.
  What is selected gets a `ui::pinned_panel` at the bottom, with buttons to focus on it and to clear the
  selection in its title bar. If a diagram above the canvas is what selects it, the panel is at the top instead,
  beside that diagram, and has a fixed least height (`Viewport2d::ui_with_panels`, which
  `engine/page_via/src/workbench_25d.rs` uses).
- **Selecting works the same in every viewport**: a click selects what is on top, clicking it again goes one
  level deeper (net, then the role on that net, then the shape), and `Esc` or a click on empty space clears
  the selection. What is hidden can't be clicked. The exact order in 3D is in
  [PCB & 3D Visualisation](../design/pcb_visualisation).
- **Text over a viewport belongs to the `Labels` layer.** Never draw floating `egui::Painter` labels outside
  it: every label must follow `SceneLayer::Overlay` visibility and `OverlayVisibility::labels`.
- **Show what the user declared, not what the solver made of it.** Overlays and panels list ports, probes,
  nets, layers, roles and shapes, never raw PEC strips or lumped RLC boxes.

---

## 7. Custom Painted Diagrams & Schematics

When drawing schematic cross-sections or diagrams with `egui::Painter`:

- Draw on `pal.well` with a 1 px `pal.border` frame and use `pal.text` / `pal.text_muted` for
  dimension lines and callout labels so diagrams adapt to both Light and Dark themes.
- **Clamp minimum visual thickness** for very thin layers/features so adjacent labels never
  overlap.
- **Avoid unpainted background voids** inside embedded or dielectric-filled regions.
- **Dimension callouts**: connect callouts to geometry edges with dashed witness lines, draw
  arrowheads, and paint a `pal.well` mask behind the label so dimension lines never strike through
  text.
- Provide a symbolic vs numeric display toggle (`ICON_VISIBILITY` / `ICON_VISIBILITY_OFF`) that
  formats numeric callouts in the user's selected display units.

### PCB Material Palette & Stackup Editor
For PCB-specific pages (transmission lines, vias, multi-layer stackups), share both the material
palette and the stackup model/editor from `pcb_stackup`:
- Pull all physical material fills and layer-row accent colours from
  `pcb_stackup::ui::PcbMaterialPalette::of_ui(ui)` instead of redefining per-page RGBs:
  - `copper_signal` / `copper_plane` / `copper_unused` + `copper_stroke` distinguish active signal
    copper from ground planes and stitching vias.
  - `core`, `prepreg`, `antipad_fill`, `barrel_fill`, `soldermask`, and `soldermask_copper` keep
    dielectrics, antipad resin clearances, via fills, and solder mask visually distinct across every
    diagram.
- Render stackup layer lists with `pcb_stackup::ui::compact_stackup_list_ui` (which builds on
  `stackup_layer_row`, giving every row the same rounded row chrome and 6×16 px coloured material
  accent bar) backed by `pcb_stackup::PcbStackup`:
  - **Two physical layer types**: `Copper`, whose `CopperContent` bitflags say whether it carries
    signal, ground or both (a signal layer poured with ground, "Sig + GND"), and `Dielectric` (`Dielectric`
    with automatic alternating `core` / `prepreg` colour striping, or surface-only `SolderMask` on
    top/bottom).
  - **Non-adjacent copper invariant**: copper layers can never be placed directly adjacent — a
    dielectric layer must separate them (adjacent dielectric layers are allowed). Use the pure
    mutation helpers on `PcbStackup` (`set_copper_content`, `insert_copper_safely`, `remove_layer`,
    `move_up_tracking`, `move_down_tracking`, `reconcile_active_signal`) so edits automatically
    preserve validity and keep active signal indices synchronized.

---

## 8. Responsiveness & WASM Portability

- Never block the UI thread on native or `wasm32` (`PIT-005`). Run heavy work on the CPU as a
  job of the [job pool](../design/web_workers), which uses threads or Web Workers, and step a 3D FDTD on the
  GPU without blocking.
- Keep a `gpu_common::profiler::session` open during a calculation, so the `Profiler` tab records it. Jobs of the
  [pool](../design/web_workers#profiling-the-jobs) show up in it by themselves.
- Check UI changes on both native and `wasm32-unknown-unknown` targets with `cargo clippy`.

---

## 9. Visual Inspection & Iterating on UI

When creating, modifying, or removing `egui` widgets, panels, diagrams, or full pages, visually
inspect the result in both **Dark** and **Light** themes before finishing.

- **Interactive desktop review:** Run `cargo run --release -p workbench_app` (and open the
  `StyleGallery` window when changing shared theme or widget primitives).
- **Headless PNG inspection (ideal for agents and quick widget iteration):** Enable
  `visualiser_ui = { path = "../visualiser_ui", features = ["tests"] }` in `[dev-dependencies]` and
  use `visualiser_ui::kittest::render_themes_to_png` (from `engine/visualiser_ui/src/kittest.rs`) in
  a temporary `gpu_`-prefixed test to render either a small `egui` block or an entire page in both
  Dark and Light themes directly to `<workspace>/target/ui_previews/` — no OS window required:

  ```rust
  #[test]
  fn gpu_preview_my_widget() {
      let (dark, light) = visualiser_ui::kittest::render_themes_to_png(
          "my_widget",
          [900.0, 600.0],
          |ui| {
              my_widget.show(ui);
          },
      )
      .unwrap();
      eprintln!("rendered {} and {}", dark.display(), light.display());
  }
  ```

  - For widgets or pages that register custom `egui_wgpu::Callback` renderers (such as
    `design_preview::view::install`), use `render_themes_to_png_with_setup` (or `render_to_png` /
    `render_to_png_with_setup` for a single theme and custom path).
  - Previews land in `<workspace>/target/ui_previews/` (git-ignored, independent of the crate's test
    working directory); remove any temporary preview test before committing.
  - See [Testing](./testing) and [PIT-013](../pitfalls/PIT-013) for the shared `gpu_setup()` and
    `shared_render_state()` helpers used in permanent tests.
