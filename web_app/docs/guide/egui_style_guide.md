# egui Style Guide

Visual, layout, and interaction standards for `egui` pages, shared UI crates (`visualiser_ui`,
`electrostatic_2d_ui`, `pcb_stackup`), and custom 2D/3D viewports in the workbench.

Use these rules for any new page or widget, and compare against the existing reference
implementations when in doubt:

| Area | Reference |
| --- | --- |
| Theme, palettes, chrome, sliders | `engine/visualiser_ui/src/ui/theme.rs`, `chrome.rs` |
| Buttons, fields and checkboxes | `engine/visualiser_ui/src/ui/material.rs` |
| Settings rows with hover help, foldable cards | `engine/visualiser_ui/src/ui/settings.rs` |
| Mesher settings | `engine/visualiser_ui/src/ui/mesher_form.rs` (3D), `engine/electrostatic_2d_ui/src/mesher_form.rs` (2D) |
| Picking a preset by its drawing | `engine/visualiser_ui/src/ui/preset_picker.rs` |
| 3D Workbench & Layers dock | `engine/visualiser_ui/src/scene_viewport.rs` |
| 2D Workbench shell, viewport & form widgets | `engine/electrostatic_2d_ui/src/lib.rs`, `viewport.rs`, `widgets.rs` |
| `Parameter Search` tab | `engine/search_ui/src/panel.rs` |
| Multi-column Designer + Search pages | `engine/transmission_line_3d/src/page.rs`, `engine/transmission_line_2d/src/page.rs`, `engine/single_ended_via_side_2d/src/page.rs`, `engine/via_3d/src/page.rs` |

---

## 1. Theme & Colours (Light / Dark / System)

Every panel, widget, diagram, and viewport must follow Light, Dark, and System theme switches
automatically.

- **Never hardcode RGB values** for backgrounds, borders, text, gridlines, or status states.
- Select colours by semantic role from `visualiser_ui::ui`:
  - `Palette::of_ui(ui)` for UI chrome (`panel`, `window`, `well`, `stripe`, `border`,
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
| The main action of a card | `ui.add(ui::filled_button(...))` | Accent fill |
| Any other action | `ui.button(...)` | Tonal fill |
| Start, stop and other actions with a status | `ui::tone_button(ui, tone, ...)` | Fill tinted by the tone |
| An action that its icon explains | `ui.add(ui::icon_button(icon)).on_hover_text(...)` | Just the icon, filled on hover |
| A value, or a choice from a list | `egui::DragValue`, `TextEdit`, `ComboBox` | Outlined field |
| On or off | `ui::checkbox(ui, &mut on, ...)` | Box filled with the accent |
| Progress | `ui.add(ui::progress_bar(fraction))` | Bar with the corners of a button |
| A fact, or a status | `ui::chip(ui, ...)`, `ui::tone_chip(ui, tone, ...)` | Filled label |
| Toggles and actions that belong together | `ui::toolbar_group(ui, ...)` | Outlined strip |
| A row of a list that can be selected | `ui::list_row(ui, is_selected)` | Rounded row |

- **One filled button per card**, so that it stands out.
- **Don't set radii, fills or strokes on a control.** Change `material.rs` instead, which changes every
  page. A stroke set in `ui.visuals_mut().widgets` still wins, for `ui::with_dirty_outline`.
- **Buttons and fields are `theme::CONTROL_HEIGHT` (24 px) high**, also where `add_sized` sets a size.
- **Plots use the palette for their grid**: `.grid_color(ui::Palette::of_ui(ui).plot_axis)`.
- The palette button at the right of the view bar, or `Ctrl+Shift+G`, opens the style gallery, with
  every colour and control in both themes. A host draws its window with `StyleGallery::window_ui`.

---

## 2. Typography

The workbench theme (`visualiser_ui::ui::theme::style`) installs Inter (`Body` 13 px, `Heading`
17 px) and Material Symbols. Keep form UI strictly on the built-in styles so labels, inputs, and
readouts stay visually uniform.

| Role | Use | Avoid |
| --- | --- | --- |
| Card / section title | `ui::section_header(ui, "Title")` (or `ui::card(ui, Some("Title"), ...)`) | Hardcoded `.size(...)` |
| Group label / readout key | `ui.strong(...)` | `.strong().small()` |
| Input / readout value / table cell | `ui.label(...)` | `ui.monospace(...)` or `.small()` |
| Short symbol tag / muted hint | `ui.weak(...)` | `.monospace().small().weak()` or `ui.small(...)` |
| Custom painted diagram / HUD text | `FontId::proportional(...)` | `FontId::monospace(...)` |

- **Avoid `.small()` and `ui.small(...)` in forms and tables**: `TextStyle::Small` (10 px) looks
  disproportionately tiny next to 13 px `DragValue` and `ComboBox` controls.
- **Avoid `monospace` in regular UI**: `TextStyle::Monospace` switches both font family (JetBrains
  Mono) and size (12 px), clashing with numeric inputs that already render in Inter 13 px. Reserve
  monospace strictly for actual code, logs, or raw telemetry.
- **Always use `ui::section_header(ui, ...)` for card headers** so heading typography can be
  adjusted globally in one place (`visualiser_ui/src/ui/chrome.rs`).

---

## 3. Icons

- Use Material Symbols from `visualiser_ui::ui::icons::ICON_*`, paired with labels via
  `ui::icon_text(icon, label)`.
- **Never use raw Unicode symbol characters** (such as `"▾"`, `"⚙"`, `"🔍"`, `"▶"`): Inter does not
  include many geometric/symbol glyphs and renders missing-glyph boxes (`▯`). Prefer:
  - `ICON_ARROW_DROP_DOWN` for preset/menu dropdowns
  - `ICON_EXPAND_LESS` / `ICON_EXPAND_MORE` for folding a card (`ui::foldable_card`)
  - `ICON_SEARCH` for inline goal-seek triggers
  - `ICON_VISIBILITY` / `ICON_VISIBILITY_OFF` for diagram label/mode toggles
  - `ICON_PLAY_ARROW` / `ICON_STOP` for primary run/stop actions
  - `ICON_FIT_SCREEN`, `ICON_ARROW_UPWARD`, `ICON_ARROW_DOWNWARD` for camera and layer controls

---

## 4. Page Chrome & Multi-Column Layout

### Top-Level & Sub-Tab Navigation
- Host every solver page inside the standard shell (`VisualiserUi` for 3D, `Workbench2dUi` for 2D)
  so the top view bar is always `[<Page View> | Workbench | Profiler]`.
- When a page has multiple sub-views (e.g. `Calculator`, `Parameter Search (N)`, `Measurements`),
  place them in a secondary tab strip (`WorkbenchPage::tabs()` in 3D, `electrostatic_2d_ui::sub_tab_bar`
  in 2D).

### Multi-Column Designer Workspaces
- Use `egui_extras::StripBuilder` with `.clip(true)` rather than
  nested `egui::Panel`s for equal-weight card columns, so narrow viewports clip cleanly instead of
  pushing the rightmost column off-screen.
- **Don't add space between cards.** `ui::card` and the strip leave `theme::CARD_GAP` (8 px) by
  themselves, below a card and between columns. A spacer cell gets that gap on both of its sides.
- Wrap each column in `ui::card` with a `ui::section_header` title (and optional right-aligned
  header icon button via `egui::Sides`).
- Keep the primary parameter workspace uncluttered:
  - Group related inputs in a compact 2-column grid with explicit unit selectors (`pcb_stackup::LengthUnit`,
    `CopperUnit`, etc.) where physical units apply.
  - Put mesher settings in their own "Mesher" card below the Parameters card, open by default. Don't
    write the form again: use `ui::mesher_3d_form` in a `ui::foldable_card` for 3D and
    `electrostatic_2d_ui::mesher_2d_card` for 2D, and give them the config's fields and the margins
    that only this design has.
  - Give every setting help on hover that says what it is and what changing it does
    (`ui::setting_row`, `ui::LengthSetting`).
  - Reuse shared input rows (`electrostatic_2d_ui::{param_length_row, param_dielectric_er_row}`)
    for `egui::Sides`-aligned symbol + input + optional flush-right action button (`ICON_SEARCH`,
    preset menu).

---

## 5. Explicit Run & Dirty-State Feedback

- **Prefer explicit run/calculate over auto-solving on every edit.** Keep editable draft state
  separate from the last solved configuration (auto-solving only on initial page load or when
  loading a preset).
- **Pause or Cancel, never "Stop".** `Pause` holds a run that `Start` picks up again: it is in the
  toolbar (`ui::playback_bar`), which looks the same in every view. `Cancel` ends a run or search
  for good (`ui::cancel_button`): it takes the place of `Calculate` or `Run Search` meanwhile.
- **Make stale/dirty state obvious**:
  - Highlight modified inputs with a `Tone::Warn` border (`electrostatic_2d_ui::with_dirty_outline`),
    and make `Calculate` a `ui::filled_button` while there is something to calculate.
  - Display a clear status indicator (`ui::tone_chip`) in the results card when the draft diverges from the last
    solve, falling back to live analytical/closed-form previews when available.
- **Parametric / Goal-Seek Searches**:
  - Pair inline `ICON_SEARCH` buttons on searchable parameters with a dedicated `Parameter Search`
    sub-tab. Use `search_ui::SearchPanel` for it, which has the search form, a convergence plot, and a
    table of evaluated points with `Inspect` (view that iteration's fields/plots) and `Apply` (copy
    config into draft).

---

## 6. Workbench Viewport & Layers Dock

- **Canvas**: Clear with `vp.canvas()`, frame with a 1 px `pal.border_strong` border
  (`StrokeKind::Inside`), and place floating HUD legends/colorbars on translucent `vp.plate` /
  `vp.plate_border` plates.
- **Left Dock (`Layers, top to bottom`)**:
  - Use a Photoshop-style reorderable layer stack stored bottom-to-top in render order and listed
    top-to-bottom in the UI.
  - Render each layer row in a `ui::list_row` with a visibility checkbox, selectable layer name, `↓`/`↑` reorder buttons, and a
    compact `α` `ui::slider`.
  - Show controls only for the currently selected layer (`<Layer> Controls`) below a separator,
    followed by a `Camera` section (`Fit` button, zoom/FOV, interaction hint).
  - Choose sensible defaults so declared geometry, mesh/gridlines (themed via `vp.guide`), and the
    primary field can be read together cleanly (for example, offering a `Transparent zero` / X-ray
    fade on scalar overlays so underlying geometry stays visible).
- **Right Dock (`Inspector`)**: Group live cursor probes, net/object tables, and mesh statistics
  inside `ui::card` sections.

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
  `stackup_layer_row`, giving every row the same rounded card chrome and 6×16 px coloured material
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

- Never block the UI thread on native or `wasm32` (`PIT-005`). Run heavy solves off-thread or in
  non-blocking steps (e.g. `electrostatic_2d::BackgroundSolve` on native threads / browser
  Dedicated Web Workers, or non-blocking GPU stepping for 3D FDTD).
- Replay off-thread solve timings into `SharedProfiler` (e.g. `record_worker_profile`) so the
  `Profiler` tab works consistently across all solvers.
- Check UI changes on both native and `wasm32-unknown-unknown` targets with `cargo clippy`.

---

## 9. Visual Inspection & Iterating on UI

When creating, modifying, or removing `egui` widgets, cards, diagrams, or full pages, visually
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
    `via_3d::preview3d::install`), use `render_themes_to_png_with_setup` (or `render_to_png` /
    `render_to_png_with_setup` for a single theme and custom path).
  - Previews land in `<workspace>/target/ui_previews/` (git-ignored, independent of the crate's test
    working directory); remove any temporary preview test before committing.
  - See [Testing](./testing) and [PIT-013](../pitfalls/PIT-013) for the shared `gpu_setup()` and
    `shared_render_state()` helpers used in permanent tests.
