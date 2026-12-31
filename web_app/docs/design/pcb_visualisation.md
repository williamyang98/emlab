# PCB & 3D Scene Visualisation

Architecture of the 3D PCB and EM scene visualisation stack across `ec_fdtd_3d`, `pcb_3d`, `page_pcb`, `via_design`, and `visualiser_ui`.

## Three 3D Viewers

The first two share camera, triad, and MSAA helpers in `visualiser_ui::viewport_3d` (`OrbitCamera3d`, `draw_axis_triad`, `MsaaBlitPipeline`, `MsaaOffscreenTarget`). Each has a data model of its own:

| Viewer | Input | Role |
| --- | --- | --- |
| `page_pcb::preview3d::BoardPreview3d` | Raw `PcbBoard` (KiCad or Gerber/Excellon) | Fast full-board CAD inspection in 2 draw calls (opaque + translucent), 4× MSAA, native `CopperFeature` / `DrillHole` ray picking for the Entity Inspector, and projected 2D pad labels |
| `visualiser_ui::SceneComposer` (`SceneViewport`) | `ContinuousScene` + `DiscreteScene` + `MeshReport` | Cropped 3D FDTD simulation workbench: analytical CSG (`CsgGeomLayer`), meshed Yee grid (`YeeGridLayer`), 3D fields, radiation lobes, cutaways, and depth-tested gizmos (`GizmoLayer`) |
| `design_preview::view::DesignPreview3d` | `design_preview::Preview` of a via or a line | The design being edited on the Via and Transmission Line pages, before anything runs: stretched thin layers, dimensions, and a camera that turns to the size being edited |

`design_preview` has the model of a drawing (`src/model.rs`, without a UI) and the widget (`src/view/`, with the feature `ui`).
A kind of design implements `DesignKind`, which names its parts, sizes and notes: `ViaKind` in `via_design` and `LineKind` in
`transmission_line_3d`. Holes are tested for each pixel in `preview.wgsl` instead of being cut into the mesh, so an edit costs
little.

---

## Semantic Metadata & Live Colour Modes

Physical materials (`MaterialId`) remain minimal and deduplicated (one PEC, $N$ dielectrics). Visual semantics live separately in `ShapeMeta` on `ContinuousScene`, indexed by `ShapeId`:

- `label`: human-readable name (e.g. `"J1:2 Pad"`, `"Via (GND)"`)
- `net`: electrical net (e.g. `"/D+"`, `"/D-"`, `"GND"`)
- `layer`: PCB layer name (e.g. `"F.Cu"`, `"B.Cu"`, `"In1.Cu"`)
- `role`: `ShapeRole::{Trace, Pad, Pour, Via, Dielectric, Other}`
- `color`: default display colour (KiCad-style copper layer palette + gold vias)

Populated by `pcb_3d::build_fdtd_scene` and `via_design::ViaConfig::build_scene`, this lets `GeometryInspector` switch colour modes instantaneously with **zero re-meshing**:

- **Material** — classic EM copper + dielectric view.
- **PCB Layer** — per-layer copper colours and gold vias (auto-selected when `ShapeMeta` is present).
- **Netlist** — distinct colour per net, with click-to-highlight and dimming of non-selected nets.

### GPU Colour Plumbing
- **Analytical Geometry (`CsgGeomLayer` / `shader_csg_raster.wgsl`)**: `GpuCsgOp::color_override` carries the active per-op RGBA (alpha `0` falls back to `MaterialVisual`).
- **Meshed Yee Grid (`YeeGridLayer` / `shader_yee_dda.wgsl`)**: `cell_colors` packs RGBA8 per volumetric cell in `[0..N]` and per zero-thickness PEC sheet face in `[N..2*N]` (activated by `cell_colors_mode.y != 0`), staying within WebGPU's 8-storage-buffer limit (`PIT-001`).
- **Inspector clutter suppression**: Greedy-merged `PecSheet` / `LumpedElement::Pec` strips remain an internal solver compression in `DiscreteScene::bake_simulation`, hidden by default in `GeometryInspector` (`show_lowered_gizmos: false`) so only user-declared features (`Port`, `Load`, `Source`, `Probe`, `FarField`) and net/layer highlights appear.

---

## Visual Axis Scaling (`X× / Y× / Z×`)

Thin PCBs ($22\text{ mm} \times 11\text{ mm} \times 1.6\text{ mm}$ with $35\ \mu\text{m}$ copper) are hard to inspect at 1:1. `Camera3D::axis_scale` (`[f32; 3]`, default `[1.0, 1.0, 1.0]`) applies a pure rendering transform through `PhysicalView` without mutating geometry, meshing, or physics:

- Vertex shaders (`shader_csg_raster.wgsl`) scale world positions by `axis_scale` before camera projection; raymarchers (`shader_yee_dda.wgsl`) and CPU ray picking (`PhysicalView::ray`) unscale rays by `1.0 / axis_scale`.
- Verified for exact agreement between `PhysicalView::project`, `PhysicalView::view_proj`, and `PhysicalView::ray` by `ray_project_and_view_proj_agree_with_nonuniform_axis_scale`.

---

## 4× MSAA in `SceneComposer`

`SceneComposer` defaults to `sample_count: 4` (`viewport_3d::MSAA_SAMPLES`) for resolvable colour formats (`Rgba8Unorm`, `Bgra8Unorm`, sRGB variants, `Rgba16Float`), falling back to `1` otherwise:

- Allocates a 4× MSAA colour attachment and a matching 4× shared `Depth32Float` buffer so `CsgGeomLayer`, `YeeGridLayer`, and `GizmoLayer` continue to depth-test against each other.
- Every layer pipeline (`ShaderCsgRaster`, `ShaderYeeDda`, `ShaderGizmoLines`, `ShaderVolumeRender`, `ShaderSlice3D`, `ShaderRadiationLobe`, and headless `OverlayLayer`) accepts `sample_count` so standalone/headless targets can still render at `1×`.
- Ends `SceneComposer::encode_render` with a zero-draw hardware MSAA resolve pass (`LoadOp::Load` + `StoreOp::Discard` + `resolve_target: Some(target_view)`).

---

## Preventing Z-Fighting with View-Space Depth Bias

PCB scenes have many **coplanar** surfaces: pads on traces, traces on pours, via barrels flush with copper layers, and copper flush with dielectric slabs. Both `shader_csg_raster.wgsl` and `page_pcb::preview3d::board3d.wgsl` resolve coplanar Z-fighting in the vertex shader without modifying physical vertex positions.

### Why Naive Offsets Fail
1. **World-space Z offsets** (e.g. shifting pads up by `eps` in Z) only separate horizontal (XY) faces — vertical coplanar sidewalls still fight, and thin features visibly bloat when viewed edge-on.
2. **Direct NDC-Z bias** (`clip_z -= eps * clip_w`) is amplified by the perspective depth derivative:
   $$\frac{\mathrm{d}z_{\text{ndc}}}{\mathrm{d}v_z} = \frac{f}{f - n}\frac{n}{v_z^2} \approx \frac{n}{v_z^2}$$
   Because $n \ll v_z$, subtracting even `5e-4` in NDC Z shifts view-space depth by $\Delta v_z \approx (v_z / n) \cdot 5\times 10^{-4} \cdot v_z$ — often **1–2 mm**, pulling vias *behind* a copper pour forward like an x-ray.

### The View-Space Depth Bias Formula
Instead of shifting $z_{\text{ndc}}$ directly, we assign each primitive a normalised priority $p \in [0, 1]$ and evaluate its depth as if it were at most a tiny fraction $\delta_{\max}$ closer along the view ray, **without changing $w_{\text{clip}} = v_z$** (so screen-space $(x, y)$ silhouettes never move):

$$v_{z,\text{depth}} = \max\!\bigl(v_z (1 - \delta_{\max}\, p),\; n\bigr)$$

$$z_{\text{clip}} = \frac{f}{f - n}\!\left(v_z - n\,\frac{v_z}{v_{z,\text{depth}}}\right)$$

After the GPU's perspective divide by $w_{\text{clip}} = v_z$:

$$z_{\text{ndc}} = \frac{z_{\text{clip}}}{v_z} = \frac{f}{f - n}\!\left(1 - \frac{n}{v_{z,\text{depth}}}\right)$$

This has four useful properties:
- **Bounded physical pull**: A surface is never pulled closer than $\delta_{\max}\, v_z$. With $\delta_{\max} = 4\times 10^{-4}$–$8\times 10^{-4}$, at $v_z = 30\text{ mm}$ the maximum shift is $12$–$24\ \mu\text{m}$ — smaller than a $35\ \mu\text{m}$ copper layer and $\sim 100\times$ smaller than a $1.6\text{ mm}$ board, so occluded vias never x-ray through pours.
- **Orientation-independent**: Works along the view ray, separating both horizontal faces and vertical sidewalls identically.
- **Zero silhouette distortion**: Because $x_{\text{clip}}$, $y_{\text{clip}}$, and $w_{\text{clip}} = v_z$ are untouched, projected pixel positions are exact.
- **Frustum-safe**: Guarded by `vz > near`, so vertices behind or crossing the near plane are clipped normally.

### Tight Near Plane + Translucent Hardware Bias
Because $\Delta z_{\text{ndc}} \approx (n / v_z)\,\delta_{\max}\, p$, the available `Depth32Float` resolution ($\text{ULP} \approx 6\times 10^{-8}$ near $z_{\text{ndc}} = 1$) scales directly with $n / v_z$:

- `Camera3D::physical_view` sets `near = (dist * 0.02).clamp(far * 1e-4, far * 2e-3)` ($20\times$ tighter than a naive `1e-4 * far` near plane), yielding $\sim 80$ ULPs of depth separation across the op list in `CsgGeomLayer`.
- `OrbitCamera3d::depth_range` uses `near = (dist * 0.05).max(1e-4)`, yielding $\sim 330$ ULPs in `BoardPreview3d`.
- Both renderers pair this with hardware `wgpu::DepthBiasState { constant: 2, slope_scale: 1.0, clamp: 0.0 }` on the **translucent** pass so translucent dielectrics step cleanly behind coplanar opaque copper at all viewing angles.

### Priority Assignment
Both viewers derive depth priority from the shared `pcb_stackup::PcbRole::depth_priority` hierarchy (`Dielectric` $<$ `Pour` $<$ `Other` $<$ `Trace` $<$ `Pad` $<$ `Via`), with optional per-shape override (`ShapeMeta::depth_priority`):

- **`CsgGeomLayer` (`shader_csg_raster.wgsl`)**: `PcbRole::depth_priority` plus a small painter's-order tie-breaker ($\delta_{\max} = 8\times 10^{-4}$).
- **`BoardPreview3d` (`preview3d/mesh.rs` + `board3d.wgsl`)**: `PcbRole::depth_priority` with a per-feature tie-breaker ($\delta_{\max} = 4\times 10^{-4}$), and $p = 0$ for translucent dielectric slabs.

---

## 3D Workbench UX, Docks & Progressive Selection

To keep the 3D workbench consistent with `BoardPreview3d` and prevent UI clutter as new PCB/EM workflows are added, `visualiser_ui` follows a fixed dock layout and selection contract. What applies to every page (which dock holds what, how selecting works, labels, and showing only what the user declared) is in the [egui Style Guide](../guide/egui_style_guide). This section is how the 3D workbench does it.

### Dock & Layer Layout
- **Left Dock — `Layers` (`TabId::LAYERS`)**:
  - 3D scene layer stack (`Labels`, `Inspector Gizmos`, `3D Radiation Lobe`, `2D X-Ray Slice`, `3D Volume`, `Meshed Yee Grid`, `Analytical Geometry`), camera controls, `Scale X/Y/Z`, and global PCB palette theme picker (`KiCad` / `Altium` / `Copper`).
  - **`Labels` layer (`SceneLayer::Overlay`)**: single home for all projected text labels (`port1_p`, `pour_L0`, selection callouts), source/probe/NTFF markers, and CPML bounds. Toggling `Labels` (or its `Text labels` checkbox) hides *all* floating text labels, including `GeometryInspector::draw_labels`. When a `ContinuousScene` is attached, `OverlayLayer` suppresses its raw lowered `sources` / `probes` / `ntff_boxes` boxes and labels (unless explicitly highlighted) so declared features are never drawn twice.
  - Default PEC-sheet, lumped-element, and declaration-group wireframes are **off**; they render only when explicitly highlighted.
- **Right Dock — `Search` (`TabId::SEARCH`) & `Mesh` (`TabId::MESH`)**:
  - **`Search`** (primary): sticky search bar supporting free-text and structured tokens (`net:`, `layer:`, `role:`, `type:`), quick-filter chips (`All`, `Ports & Probes`, `Lumped`, `Nets`, `Layers`, `Roles`), per-layer/per-role visibility checkboxes and opacity sliders (applied live to both `CsgGeomLayer` and `YeeGridLayer`), and a bottom **Selected entity / net** panel (including port lowered composition `Source · Z0 Resistor · V probe · I probe`). **Ports & Probes** are always searchable whether or not a `ContinuousScene` is attached, and standalone lumped R/L/C elements (`SceneId::Load`) are their own class (separate from single-net shapes).
  - **`Mesh`** (secondary): grid summary, display & cutaway (`Clip X/Y/Z`, `Colour by`), grading rulers, mesh-line table, equivalent circuit R/C/L, inspected cell, and painter's list.

### The Board Viewer of PCB Import
The Board Inspector and the Impedance tab share one board view and the tabs beside it (`board_tabs_ui`).

- **`Search`** (`search.rs`) finds nets, components, vias and holes, ports, and single pieces of copper. It has the search box and query of the 3D workbench (`ui::search_box`, `ui::SearchQuery`). A list of everything on the board is made once, when the board is loaded.
- **Only one thing is highlighted** (`Highlight`): one or more nets, or a component. The rest of the board is see-through (`FADED` in `highlight.rs`), so that no layer covers it, and labels of other pads are hidden, in 2D and 3D. In 2D it is drawn over all layers, except for its pours, which stay below what is cut out of them.
- **On the Impedance tab the chosen net or pair is highlighted**, unless something else is picked in the search. `Highlight Chosen Trace` in the Layers tab turns that off.
- **`Levels`** (`levels.rs`, `elements.rs`, `patterns.rs`, `route.rs`, `structures.rs`) shows what `pcb_features` found on the board, to check that by eye. The [plan](../todo/board_features) says what
  the levels are. It is only on the Board Inspector.
  - The elements are drawn from what was found, and not from the copper in the file, so that a mistake shows. The board under them is faded (`Highlight::Faded`).
  - A click selects the smallest thing first, and another one at the same place goes on to what is behind it. `Elements::at` has the order, so it is tested without the page.
  - The panel on the right leads from an opening to its plane, on to the pours, and to the copper in the file. It also has the parts of the calculated traces that use it.
  - The elements are found by a job when the tab first shows them. That takes 0.2 s on the Olimex board.
  - The patterns are the pairs, with each stretch where the two run side by side. They are found when the board is loaded, as the Impedance tab chooses the partner of a net from them. That takes 0.03 s.
  - The route is that of the trace on the Impedance tab, and a click on another trace follows that one. It always goes from pin to pin, so that a port can be put back.
  - It is green where a port of the 3D simulation fits. `Port 1 Here` and `Port 2 Here` move a port to the place that was clicked. The profile and the simulation then start or end there (`Ports::range_m`). Another pin or net puts both ports back.
  - Distances on the page are from the start of the trace, with the height of its vias, as in the plots. `Ports` stores them without vias, as `TraceConfig::range_m`.
  - The structures are those between the ports, with the settings of the Impedance tab. Each has a colour for its kind, and leads down to its elements. A click on the board finds the elements there first, and then the structure that has them, or that share of a segment.
  - What no structure has is grey on the board, and has the reason in the list `In No Structure`.
  - What the impedance was solved without is in the list `Ignored`, if `Ignore below` on the Impedance tab isn't 0. A click marks where it is. The list is empty if the results are outdated.
  - Each level keeps what is selected on it, so that one can go down from a pair to a segment and back.
- A via or piece of copper that is picked also has a frame, because its whole net is highlighted.

### 3D Viewport Selection Priority & Drill-Down
Clicking in the 3D viewport (`GeometryInspector::pick_at` + `apply_viewport_click`) follows two deterministic rules:

1. **Hit resolution (ray picking)**:
   - Hidden shapes (`hidden_layers`, `hidden_roles`, opacity $\le 0.01$, `show_dielectrics` / `show_conductors`, `solo_op`) are never pickable.
   - **Ports & Probes (`Stage::Feature`) win** over overlapping geometry when `show_feature_gizmos` is enabled.
   - Among coplanar or near-coplanar `AddOp` hits (within `2 * tol` of the nearest hit), ties break by `ShapeRole` priority: `Via > Pad > Trace > Pour > Other > Dielectric`.
2. **Progressive drill-down (Option A)**:
   - **Port / Probe hit** → selects that feature directly (clicking it again defocuses).
   - **Netted shape hit** (1st click on a net) → **Level 1: Net** (`highlighted_net = Some(net)`).
   - **Click again on the same highlighted net** → **Level 2: Net + Role** (`highlighted_net` + `highlighted_role`, e.g. all `Via`s or `Pad`s on that net).
   - **Click again on the same Net + Role** → **Level 3: Specific Shape** (`selected = Some(shape_id)`).
   - **Click the already-selected shape, click empty space, or press `Esc`** → **Level 0: Defocus** (clears selection and highlights).
   - **Un-netted shape hit** (e.g. dielectric slab or non-PCB scenario) → toggles shape selection directly.

### Design Invariants & Anti-Patterns to Avoid
- **Always apply visibility, opacity, and highlight filters to both `CsgGeomLayer` and `YeeGridLayer`**: in `YeeGridLayer`, hide zero-thickness PEC sheet faces with `PEC_SHEET_HIDDEN` (`0x0000_0001u`, non-zero raw u32 with alpha `0`) so `shader_yee_dda.wgsl` skips them instead of falling back to `params.pec_color`.
- **Never bind packed `NdGpuArray` buffers with `bind_gpu_buffer(..., &arr.data)`**: always use `arr.bind_entry(binding)` so non-zero buffer offsets (`Voltage Y/Z`, `Current Y/Z`) are preserved.

---

## Deferred Note: Greedy PEC Packing in `DiscreteScene`

`DiscreteScene::bake_simulation` keeps greedy-merged `PecSheet` / `LumpedElement::Pec` boxes as an internal GPU-baking compression. Only replace them with a packed edge-PEC bitmask if profiling on large 4–8 layer cropped PCBs shows `solid_pec_edges` or `kernel_apply_edge_overrides` as a measurable bottleneck.
